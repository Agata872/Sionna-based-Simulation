"""M4 各臂（plan §7.1；任务书 tasks/brief_M4_01.md）。同一候选库、同一 Q、同一完整帧账单 K。

记号：激活对 (i, j)（PRG 0/1 的库下标，库按整数掩码升序），n = 2·(|a_0| + |a_1|) 天线-PRB；f 为切分内的统一配置下标。
  SE_sel = (v_0 + v_1)/B（选码样本），Q = 两 PRG 功率可行 ∧ SE_sel ≥ T·(1 + δ_s) − TOL ∧ 激活在域内。
  n0、a0：理想前传（lib4.setup）。预算 n ≤ n0 + ⌊B·Δ⌋（Δ = ∞ 不限）。
并列规则（预先固定）：
  S0     a0 固定；min (K, −SE_sel, f)
  S0tie  理想达标且 n = n0 的全部激活 × f：min (K, −SE_sel, i, j, f)
  N      每个 f：n_f = min{n : Q}，同 n 内 min (K, −SE_sel, i, j)；再跨 f：min (K, n_f, −SE_sel, f)
  S_Δ    先在 f^H 下：min (K(·, f^H), n, −SE_sel(f^H), i, j) 选激活，再固定激活：min (K, −SE_sel, f)
  J_Δ    min (K, n, −SE_sel, i, j, f)；J0 为 n ≤ n0
  外层选切分：min (K, n, 切分序)
无可行解的臂记失败（None），另给高精度回退 (a_fb, f^H)：S0/S0tie/J0 用 a0；S_Δ/J_Δ 用预算内 f^H 下功率可行、SE_sel 最大的激活
（并列取 n、i、j 最小），N 不限预算。回退单列，不计入主达标。
"""

import math
import time

import numpy as np

B = 4
TOL = 1e-9
DELTAS = (0.5, 1.0, 2.0, math.inf)


def dname(x):
    return 'inf' if math.isinf(x) else ('%g' % x)


ARMS = ['S0', 'S0tie', 'N'] + [f'S{dname(x)}' for x in DELTAS] + ['J0'] + [f'J{dname(x)}' for x in DELTAS]


def budget(n0, delta):
    return math.inf if math.isinf(delta) else n0 + math.floor(B * delta + 1e-12)


def lexmin(keys):
    """keys：主键在前的一维数组列表（同长）→ 字典序最小者的位置。"""
    return int(np.lexsort(tuple(reversed(keys)))[0])


def q_matrix(su, tab, delta):
    """delta：标量（共同裕度）或长度 F 的数组（按配置的裕度，M4-E1b）；两种写法对每个 f 的门限公式相同。"""
    v0, v1 = tab['v'][0], tab['v'][1]
    se = (v0[:, None, :] + v1[None, :, :]) / B
    d = np.asarray(delta, float)
    Q = (tab['ok'][0][:, None, :] & tab['ok'][1][None, :, :] & (se >= su['T'] * (1 + d) - TOL)
         & su['allowed'][:, :, None])
    return se, Q


def delta_of(delta, f):
    return float(delta[f]) if np.ndim(delta) else float(delta)


def _sol(su, Kb, se, i, j, f, **kw):
    lib = su['lib']
    return dict(i=int(i), j=int(j), f=int(f), keys=[int(lib[0]['keys'][i]), int(lib[1]['keys'][j])],
                n=int(su['n'][i, j]), bill=int(Kb[i, j, f]), se_sel=float(se[i, j, f]), **kw)


def arms_split(su, tab, Kb, delta, hi, deltas=DELTAS):
    """一个切分的全部臂。返回 dict(arm → 解或 None)、回退 dict、诊断。"""
    out, fb, diag = {}, {}, {}
    if su['coverage'] != 'ok':
        for a in ARMS:
            out[a] = None
        diag['reason'] = su['coverage']
        return out, fb, diag
    se, Q = q_matrix(su, tab, delta)
    n = su['n']
    L0, L1, F = Q.shape
    n0 = su['n0']
    i0, j0 = su['a0']
    I3, J3, F3 = np.meshgrid(np.arange(L0), np.arange(L1), np.arange(F), indexing='ij')
    N3 = np.broadcast_to(n[:, :, None], Q.shape)

    def best3(mask, keys_fn):
        if not mask.any():
            return None
        ii, jj, ff = I3[mask], J3[mask], F3[mask]
        k = lexmin(keys_fn(ii, jj, ff))
        return ii[k], jj[k], ff[k]

    # S0
    fs = np.flatnonzero(Q[i0, j0])
    if len(fs):
        k = lexmin([Kb[i0, j0, fs], -se[i0, j0, fs], fs])
        out['S0'] = _sol(su, Kb, se, i0, j0, fs[k])
    else:
        out['S0'] = None
    # S0tie
    tie = su['ideal_feasible'] & (n == n0)
    r = best3(tie[:, :, None] & Q, lambda ii, jj, ff: [Kb[ii, jj, ff], -se[ii, jj, ff], ii, jj, ff])
    out['S0tie'] = None if r is None else _sol(su, Kb, se, *r)
    # J
    for name, dl in [('J0', 0.0)] + [(f'J{dname(x)}', x) for x in deltas]:
        nb = n0 if name == 'J0' else budget(n0, dl)
        r = best3(Q & (N3 <= nb), lambda ii, jj, ff: [Kb[ii, jj, ff], N3[ii, jj, ff], -se[ii, jj, ff], ii, jj, ff])
        out[name] = None if r is None else _sol(su, Kb, se, *r, budget=None if math.isinf(nb) else int(nb))
    if out['J0'] is not None:
        diag['J0_below_n0'] = bool(out['J0']['n'] < n0)
    # S_Δ
    for dl in deltas:
        name = f'S{dname(dl)}'
        nb = budget(n0, dl)
        mh = Q[:, :, hi] & (n <= nb)
        if not mh.any():
            out[name] = None
            diag[name + '_reason'] = 'no_high_precision_feasible'
            continue
        ii, jj = np.nonzero(mh)
        k = lexmin([Kb[ii, jj, hi], n[ii, jj], -se[ii, jj, hi], ii, jj])
        ia, ja = ii[k], jj[k]
        fs = np.flatnonzero(Q[ia, ja])
        k2 = lexmin([Kb[ia, ja, fs], -se[ia, ja, fs], fs])
        out[name] = _sol(su, Kb, se, ia, ja, fs[k2], budget=None if math.isinf(nb) else int(nb), act_bill_high=int(Kb[ia, ja, hi]))
    # N（原嵌套）
    per_f = []
    nf_all = {}
    for f in range(F):
        qf = Q[:, :, f]
        if not qf.any():
            continue
        nf = int(n[qf].min())
        nf_all[f] = nf
        ii, jj = np.nonzero(qf & (n == nf))
        k = lexmin([Kb[ii, jj, f], -se[ii, jj, f], ii, jj])
        per_f.append((int(Kb[ii[k], jj[k], f]), nf, -float(se[ii[k], jj[k], f]), f, int(ii[k]), int(jj[k])))
    if per_f:
        best = min(per_f)
        out['N'] = _sol(su, Kb, se, best[4], best[5], best[3], n_f=best[1])
        diag['N_nf_below_n0'] = int(sum(1 for v in nf_all.values() if v < n0))
        diag['N_n_configs_feasible'] = len(nf_all)
    else:
        out['N'] = None
    # 高精度回退
    okh = tab['ok'][0][:, hi][:, None] & tab['ok'][1][:, hi][None, :] & su['allowed']
    seh = se[:, :, hi]

    def fallback(nb):
        m = okh & (n <= nb)
        if not m.any():
            return None
        ii, jj = np.nonzero(m)
        k = lexmin([-seh[ii, jj], n[ii, jj], ii, jj])
        return _sol(su, Kb, se, ii[k], jj[k], hi, fallback=True)
    a0_fb = _sol(su, Kb, se, i0, j0, hi, fallback=True) if okh[i0, j0] else None
    for a in ARMS:
        if out.get(a) is not None:
            continue
        if a in ('S0', 'S0tie', 'J0'):
            fb[a] = a0_fb
        elif a == 'N':
            fb[a] = fallback(math.inf)
        else:
            dl = math.inf if a.endswith('inf') else float(a[1:])
            fb[a] = fallback(budget(n0, dl))
    return out, fb, diag


def outer(per_split):
    """外层选切分：per_split = {split: 解或 None} → (切分, 解) 或 None。"""
    c = [(s['bill'], s['n'], k, sp, s) for k, (sp, s) in enumerate(per_split.items()) if s is not None]
    if not c:
        return None
    b = min(c, key=lambda x: x[:3])
    return b[3], b[4]


# ---------------------------------------------------------------- 在线求解（按账单升序、按需打分）

def _q_lazy(lz, su, delta, i, j, f):
    c0, ok0, _, v0 = lz.get(0, i, f)
    if not ok0:
        return False, None
    c1, ok1, _, v1 = lz.get(1, j, f)
    se = (v0 + v1) / B
    return bool(ok1 and se >= su['T'] * (1 + delta_of(delta, f)) - TOL), se


def online_J(su, lz, Kb, delta, nb):
    """J_Δ 的在线精确求解：激活-配置组合按 (K, n) 分组升序，组内全部按需打分，首个含可行解的组内取 (−SE, i, j, f) 最小。"""
    n = su['n']
    m = su['allowed'] & (n <= nb)
    ii, jj = np.nonzero(m)
    F = Kb.shape[2]
    I = np.repeat(ii, F)
    J = np.repeat(jj, F)
    Fi = np.tile(np.arange(F), len(ii))
    kb = Kb[I, J, Fi]
    nn = n[I, J]
    order = np.lexsort((Fi, J, I, nn, kb))
    p = 0
    while p < len(order):
        q = p
        while q < len(order) and kb[order[q]] == kb[order[p]] and nn[order[q]] == nn[order[p]]:
            q += 1
        feas = []
        for t in order[p:q]:
            ok, se = _q_lazy(lz, su, delta, I[t], J[t], Fi[t])
            if ok:
                feas.append((-se, I[t], J[t], Fi[t]))
        if feas:
            _, i, j, f = min(feas)
            return dict(i=int(i), j=int(j), f=int(f), n=int(n[i, j]), bill=int(Kb[i, j, f]), se_sel=-min(feas)[0])
        p = q
    return None


def online_S(su, lz, Kb, delta, nb, hi):
    """S_Δ 的在线求解：f^H 下激活按 (K, n) 分组升序按需打分，取首个可行组内 (−SE, i, j) 最小；再在该激活上按 K 升序选配置。"""
    n = su['n']
    ii, jj = np.nonzero(su['allowed'] & (n <= nb))
    kb = Kb[ii, jj, hi]
    nn = n[ii, jj]
    order = np.lexsort((jj, ii, nn, kb))
    p, act = 0, None
    while p < len(order) and act is None:
        q = p
        while q < len(order) and kb[order[q]] == kb[order[p]] and nn[order[q]] == nn[order[p]]:
            q += 1
        feas = []
        for t in order[p:q]:
            ok, se = _q_lazy(lz, su, delta, ii[t], jj[t], hi)
            if ok:
                feas.append((-se, ii[t], jj[t]))
        if feas:
            _, ia, ja = min(feas)
            act = (int(ia), int(ja))
        p = q
    if act is None:
        return None
    ia, ja = act
    F = Kb.shape[2]
    fs = np.arange(F)
    order = np.lexsort((fs, Kb[ia, ja, fs]))
    p = 0
    while p < F:
        q = p
        while q < F and Kb[ia, ja, order[q]] == Kb[ia, ja, order[p]]:
            q += 1
        feas = []
        for t in order[p:q]:
            ok, se = _q_lazy(lz, su, delta, ia, ja, fs[t])
            if ok:
                feas.append((-se, fs[t]))
        if feas:
            _, f = min(feas)
            return dict(i=ia, j=ja, f=int(f), n=int(n[ia, ja]), bill=int(Kb[ia, ja, f]), se_sel=-min(feas)[0])
        p = q
    return None


def check_relations(out, su):
    """包含关系与单调性（估计侧、同一 Q）：J_Δ 账单随 Δ 不增、可行性不减；J0 ≤ S0tie ≤ S0；J_Δ ≤ S_Δ；J_∞ ≤ N。"""
    bad = []

    def b(a):
        return None if out.get(a) is None else out[a]['bill']
    seq = ['J0'] + [f'J{dname(x)}' for x in DELTAS]
    for a1, a2 in zip(seq[:-1], seq[1:]):
        if b(a1) is not None and (b(a2) is None or b(a2) > b(a1)):
            bad.append(f'{a2}>{a1}')
    for lo, hi_ in [('J0', 'S0tie'), ('S0tie', 'S0'), ('Jinf', 'N')] + [(f'J{dname(x)}', f'S{dname(x)}') for x in DELTAS]:
        if b(hi_) is not None and (b(lo) is None or b(lo) > b(hi_)):
            bad.append(f'{lo}>{hi_}')
    return bad


def timed(fn, *a, **k):
    t0 = time.perf_counter()
    r = fn(*a, **k)
    return r, time.perf_counter() - t0
