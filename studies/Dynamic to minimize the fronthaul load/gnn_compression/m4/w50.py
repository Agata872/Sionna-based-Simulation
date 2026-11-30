"""M4-02 宽带：局部打分表、完整帧账单与各臂（有限状态级激活库上）。

局部打分：与 M4-01 相同的 score4.local71 / local72（exp3.Score.exact 的 PRG 循环逐行相同）。每个状态级激活建一个 cand3.State
  视图（25 个 PRG 的掩码），所有视图共享同一完整业务格（B = 50，种子同 M3：用途、布局、噪声、序号）与 7-2x 的层符号缓存；
  每个 (PRG g, 掩码) 只算一次（在第一个含它的激活视图上），对每个统一配置给出 (c_g, 功率可行, 比值, v_g)。
  整状态 Q(a, f)：25 个 PRG 都功率可行，且 Σ_g v_g / B ≥ T·(1 + δ_f) − 1e-9。
账单：K(a, f) = Σ_r K_r(RU r 在 25 个 PRG 的图样, f)，图样表用 exp3.Ledger 快路径在 RU 0 上计算并按 (切分, 图样, f) 缓存；
  7-1 的图样为 RU 内 4 根天线在各 PRG 的激活位，7-2x 为 RU 在各 PRG 是否活跃（SE 11 全 TRX）。
各臂（同 M4-01 的定义与并列规则，激活下标 a 代替 (i, j)，激活按 (n, 各 PRG 整数掩码) 排序）：
  S0    a0 固定：min (K, −SE, f)
  S0tie 理想达标且 n = n0 的库内激活 × f：min (K, −SE, a, f)
  N     每个 f：n_f = min{n : Q}，同 n 内 min (K, −SE, a)；跨 f：min (K, n_f, −SE, f)
  S_Δ   f^H 下 min (K, n, −SE, a) 选激活，再 min (K, −SE, f)
  J_Δ   min (K, n, −SE, a, f)；J0 为 n ≤ n0
  预算 n ≤ n0 + ⌊B·Δ⌋，B = 50。为与 M4-01 的汇总接口一致，解记为 i = a、j = 0。
"""

import math
import time

import numpy as np

import common4 as cm  # noqa: F401
import arms4 as A4
import cand3 as C
import exp3 as E
import ledger3 as L
import lib4 as Lb
import lib50 as L5
import score4 as S
import env2

TOL = 1e-9
DELTAS = A4.DELTAS
ARMS = A4.ARMS
dname = A4.dname


def budget(n0, dl, B):
    return math.inf if math.isinf(dl) else n0 + math.floor(B * dl + 1e-12)


class Base50:
    def __init__(self, su):
        self.su = su
        self.grid = {}
        self.views = {}
        self.scores = {}
        self.shared72 = dict(delta={}, shat={})

    def view(self, a):
        if a not in self.views:
            st = C.State(self.su['d'], self.su['noise'], L5.prg_masks(self.su, a), self.su['T'], B=self.su['B'], prg=2,
                         D=self.su['D'])
            st.grid = self.grid
            self.views[a] = st
        return self.views[a]

    def score(self, a, split, mg):
        k = (a, split, tuple(sorted(mg.items())))
        if k not in self.scores:
            sc = E.Score(self.view(a), split, mg, {})
            if split == '7-2x':
                sc.delta = self.shared72['delta']
                sc.shat = self.shared72['shat']
            self.scores[k] = sc
        return self.scores[k]


def local_one(sc, split, g, f):
    if split == '7-1':
        return S.local71(sc, g, tuple(f))
    return S.local72(sc, g, tuple(f[0]), tuple(f[1]))


class Tables50:
    """(g, 掩码) → 各配置的局部项；按需计算（lazy=True）或全部计算。记录实际局部计算次数。"""

    def __init__(self, base, split, mg):
        self.base, self.split, self.mg = base, split, mg
        self.F = len(S.FAM[split])
        self.cache = {}                                         # (g, key, f) → (c, ok, r, v)
        self.n_eval = 0
        self.owner = {}
        su = base.su
        for a, act in enumerate(su['acts']):
            for g, key in enumerate(act['keys']):
                self.owner.setdefault((g, key), a)

    def get(self, g, key, f):
        k = (g, key, f)
        if k not in self.cache:
            a = self.owner[(g, key)]
            sc = self.base.score(a, self.split, self.mg)
            self.cache[k] = local_one(sc, self.split, g, S.FAM[self.split][f])
            self.n_eval += 1
        return self.cache[k]

    def act_q(self, a, f, T, delta_f, B):
        """整状态的 (SE, 功率可行, Q, c 列表)；任一 PRG 功率不可行时提前返回（SE 记 NaN）。"""
        keys = self.base.su['acts'][a]['keys']
        v, cs = 0.0, []
        for g, key in enumerate(keys):
            c, ok, r, vg = self.get(g, key, f)
            if not ok:
                return math.nan, False, False, None
            v += vg
            cs.append(c)
        se = v / B
        return se, True, bool(se >= T * (1 + delta_f) - TOL), cs

    def full(self, T, delta, B):
        """全部激活 × 配置：SE [L, F]、ok [L, F]、Q [L, F]、c[(a, f)]。"""
        Lact = len(self.base.su['acts'])
        SE = np.full((Lact, self.F), np.nan)
        OK = np.zeros((Lact, self.F), bool)
        Q = np.zeros((Lact, self.F), bool)
        cs = {}
        for a in range(Lact):
            for f in range(self.F):
                keys = self.base.su['acts'][a]['keys']
                v, ok, cl = 0.0, True, []
                for g, key in enumerate(keys):
                    c, okg, r, vg = self.get(g, key, f)
                    ok &= okg
                    v += vg
                    cl.append(c)
                SE[a, f] = v / B
                OK[a, f] = ok
                Q[a, f] = ok and SE[a, f] >= T * (1 + delta_of(delta, f)) - TOL
                cs[(a, f)] = cl
        return SE, OK, Q, cs


def delta_of(delta, f):
    return float(delta[f]) if np.ndim(delta) else float(delta)


# ---------------------------------------------------------------- 账单

class PatState50:
    def __init__(self, masks, B, qm=6):
        self.masks = [np.asarray(m, bool) for m in masks]
        self.B, self.prg, self.n_prg, self.qm = B, 2, B // 2, qm
        self.tmpl = L.SlotTemplate()
        self.groups = env2.prgs(B, 2)
        self.data_syms = [s for s in self.tmpl.pdsch if s not in self.tmpl.dmrs]

    def prg_of(self, b):
        return b // self.prg

    def act_ant(self, g):
        return np.flatnonzero(self.masks[g])

    def act_ru(self, g):
        return [r for r in range(L5.N_RU) if self.masks[g][r * L5.K:(r + 1) * L5.K].any()]


_BILL = {}


def ru_pattern(split, keys, r):
    sl = slice(r * L5.K, (r + 1) * L5.K)
    if split == '7-1':
        return tuple(int((k >> (r * L5.K)) & 0xF) for k in keys)
    return tuple(int(((k >> (r * L5.K)) & 0xF) != 0) for k in keys)


def ru_bill(split, pat, f, B):
    key = (split, pat, f, B)
    if key not in _BILL:
        masks = []
        for p in pat:
            m = np.zeros(L5.M, bool)
            if split == '7-1':
                m[:L5.K] = [(p >> k) & 1 for k in range(L5.K)]
            else:
                m[:L5.K] = bool(p)
            masks.append(m)
        if not any(m.any() for m in masks):
            _BILL[key] = 0
        else:
            ps = PatState50(masks, B)
            qmap, wmap = qw50(split, S.FAM[split][f], B)
            _BILL[key] = int(E.Ledger(ps, split, E.P0).ru_bytes(0, qmap, wmap)[0])
    return _BILL[key]


def qw50(split, f, B):
    if split == '7-1':
        return [tuple(f)] * B, None
    return [tuple(f[0])] * B, [tuple(f[1])] * (B // 2)


def bills(su, split):
    """K [L, F]（快路径 RU 图样缓存）。"""
    F = len(S.FAM[split])
    Kb = np.zeros((len(su['acts']), F), np.int64)
    for a, act in enumerate(su['acts']):
        for f in range(F):
            Kb[a, f] = sum(ru_bill(split, ru_pattern(split, act['keys'], r), f, su['B']) for r in range(L5.N_RU))
    return Kb


# ---------------------------------------------------------------- 各臂

def lexmin(keys):
    return int(np.lexsort(tuple(reversed(keys)))[0])


def _sol(su, Kb, SE, a, f, **kw):
    act = su['acts'][a]
    return dict(i=int(a), j=0, f=int(f), keys=act['keys'], n=int(act['n']), ru_prg=int(act['ru_prg']), bill=int(Kb[a, f]),
                se_sel=float(SE[a, f]), sources=act['sources'], **kw)


def arms_list(su, SE, OK, Q, Kb, hi, deltas=DELTAS):
    B = su['B']
    out, fb, diag = {}, {}, {}
    if su['coverage'] != 'ok':
        return {a: None for a in ARMS}, fb, dict(reason=su['coverage'])
    Lact, F = Q.shape
    n = np.array([a['n'] for a in su['acts']])
    rid = np.array([a['rid'] for a in su['acts']])
    n0, a0 = su['n0'], su['a0']
    A_, F_ = np.meshgrid(np.arange(Lact), np.arange(F), indexing='ij')
    N2 = np.broadcast_to(n[:, None], Q.shape)

    def best(mask, keys_fn):
        if not mask.any():
            return None
        aa, ff = A_[mask], F_[mask]
        k = lexmin(keys_fn(aa, ff))
        return aa[k], ff[k]
    fs = np.flatnonzero(Q[a0])
    out['S0'] = _sol(su, Kb, SE, a0, fs[lexmin([Kb[a0, fs], -SE[a0, fs], fs])]) if len(fs) else None
    tie = (rid >= su['T'] - TOL) & (n == n0)
    r = best(tie[:, None] & Q, lambda aa, ff: [Kb[aa, ff], -SE[aa, ff], aa, ff])
    out['S0tie'] = None if r is None else _sol(su, Kb, SE, *r)
    for name, dl in [('J0', None)] + [(f'J{dname(x)}', x) for x in deltas]:
        nb = n0 if dl is None else budget(n0, dl, B)
        r = best(Q & (N2 <= nb), lambda aa, ff: [Kb[aa, ff], N2[aa, ff], -SE[aa, ff], aa, ff])
        out[name] = None if r is None else _sol(su, Kb, SE, *r, budget=None if math.isinf(nb) else int(nb))
    if out['J0'] is not None:
        diag['J0_below_n0'] = bool(out['J0']['n'] < n0)
    for dl in deltas:
        name = f'S{dname(dl)}'
        nb = budget(n0, dl, B)
        mh = Q[:, hi] & (n <= nb)
        if not mh.any():
            out[name] = None
            diag[name + '_reason'] = 'no_high_precision_feasible'
            continue
        aa = np.flatnonzero(mh)
        a_s = aa[lexmin([Kb[aa, hi], n[aa], -SE[aa, hi], aa])]
        fs = np.flatnonzero(Q[a_s])
        out[name] = _sol(su, Kb, SE, a_s, fs[lexmin([Kb[a_s, fs], -SE[a_s, fs], fs])],
                         budget=None if math.isinf(nb) else int(nb), act_bill_high=int(Kb[a_s, hi]))
    per_f, nf_all = [], {}
    for f in range(F):
        qf = Q[:, f]
        if not qf.any():
            continue
        nf = int(n[qf].min())
        nf_all[f] = nf
        aa = np.flatnonzero(qf & (n == nf))
        k = lexmin([Kb[aa, f], -SE[aa, f], aa])
        per_f.append((int(Kb[aa[k], f]), nf, -float(SE[aa[k], f]), f, int(aa[k])))
    if per_f:
        b_ = min(per_f)
        out['N'] = _sol(su, Kb, SE, b_[4], b_[3], n_f=b_[1])
        diag['N_nf_below_n0'] = int(sum(1 for v in nf_all.values() if v < n0))
    else:
        out['N'] = None
    okh = OK[:, hi]

    def fallback(nb):
        m = okh & (n <= nb)
        if not m.any():
            return None
        aa = np.flatnonzero(m)
        k = lexmin([-SE[aa, hi], n[aa], aa])
        return _sol(su, Kb, SE, aa[k], hi, fallback=True)
    a0_fb = _sol(su, Kb, SE, a0, hi, fallback=True) if okh[a0] else None
    for arm in ARMS:
        if out.get(arm) is not None:
            continue
        if arm in ('S0', 'S0tie', 'J0'):
            fb[arm] = a0_fb
        elif arm == 'N':
            fb[arm] = fallback(math.inf)
        else:
            dl = math.inf if arm.endswith('inf') else float(arm[1:])
            fb[arm] = fallback(budget(n0, dl, B))
    return out, fb, diag


def check_relations(out):
    return A4.check_relations(out, None)


# ---------------------------------------------------------------- 在线求解（按账单升序、按需打分）

def online_J(su, tb, Kb, delta, nb):
    n = np.array([a['n'] for a in su['acts']])
    Lact, F = Kb.shape
    aa, ff = np.meshgrid(np.arange(Lact), np.arange(F), indexing='ij')
    m = (n[:, None] <= nb) & np.ones((Lact, F), bool)
    aa, ff = aa[m], ff[m]
    kb, nn = Kb[aa, ff], n[aa]
    order = np.lexsort((ff, aa, nn, kb))
    p = 0
    while p < len(order):
        q = p
        while q < len(order) and kb[order[q]] == kb[order[p]] and nn[order[q]] == nn[order[p]]:
            q += 1
        feas = []
        for t in order[p:q]:
            se, ok, qq, _ = tb.act_q(int(aa[t]), int(ff[t]), su['T'], delta_of(delta, int(ff[t])), su['B'])
            if qq:
                feas.append((-se, int(aa[t]), int(ff[t])))
        if feas:
            ns, a, f = min(feas)
            return dict(i=a, j=0, f=f, n=int(n[a]), bill=int(Kb[a, f]), se_sel=-ns)
        p = q
    return None


def online_S(su, tb, Kb, delta, nb, hi):
    n = np.array([a['n'] for a in su['acts']])
    aa = np.flatnonzero(n <= nb)
    kb = Kb[aa, hi]
    nn = n[aa]
    order = np.lexsort((aa, nn, kb))
    p, act = 0, None
    while p < len(order) and act is None:
        q = p
        while q < len(order) and kb[order[q]] == kb[order[p]] and nn[order[q]] == nn[order[p]]:
            q += 1
        feas = []
        for t in order[p:q]:
            se, ok, qq, _ = tb.act_q(int(aa[t]), hi, su['T'], delta_of(delta, hi), su['B'])
            if qq:
                feas.append((-se, int(aa[t])))
        if feas:
            act = min(feas)[1]
        p = q
    if act is None:
        return None
    F = Kb.shape[1]
    fs = np.arange(F)
    order = np.lexsort((fs, Kb[act, fs]))
    p = 0
    while p < F:
        q = p
        while q < F and Kb[act, order[q]] == Kb[act, order[p]]:
            q += 1
        feas = []
        for t in order[p:q]:
            se, ok, qq, _ = tb.act_q(act, int(fs[t]), su['T'], delta_of(delta, int(fs[t])), su['B'])
            if qq:
                feas.append((-se, int(fs[t])))
        if feas:
            ns, f = min(feas)
            return dict(i=act, j=0, f=f, n=int(n[act]), bill=int(Kb[act, f]), se_sel=-ns)
        p = q
    return None


def same(a, b):
    if a is None or b is None:
        return a is None and b is None
    return (a['i'], a['f'], a['bill']) == (b['i'], b['f'], b['bill'])


def timed(fn, *a, **k):
    t0 = time.perf_counter()
    r = fn(*a, **k)
    return r, time.perf_counter() - t0
