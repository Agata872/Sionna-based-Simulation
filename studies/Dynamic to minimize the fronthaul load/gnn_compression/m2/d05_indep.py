"""M2-02 独立抽查（只读辅助脚本）：不调用 zf2/methods2/gnn2 的打分与求解，只用 env2.drop 生成同一冻结 CSI。

读 results/m2_d05_reeval_20261129/full/rows.json，按布局分层抽样（rng 20261129）：
  含 t_up_ant_only 状态的布局 ≤ 3 个、含 t_up_ru_ok 的 ≤ 2 个、含 zf_infeasible 的其他 MRT 合法布局 3 个、MRT 不合法布局 4 个；
  每个布局核对全部 5 档噪声。独立实现：
  ZF：按尺寸批量 np.linalg.pinv（SVD），c² = P_max / max_j ‖w̃_j‖²，W = c W̃；SINR 用显式对角与行和，逐 PRB 求和；
  MRT：逐 RU 显式循环求映射 v_n = argmax_u Σ_k |ĥ0_{u,n,k}|²；覆盖 = 活跃 RU 的服务集合等于全部 UE；
       权值 √P_max ĥ0*_{v_n,k} / max_k |ĥ0_{v_n,k}|，同一 UE 的多个 RU 相干叠加。
  1) 公共参考：SE_ref,ZF、SE_ref,MRT 及其合法性、F_ref、T = 0.98·max_F 与类别，对照 rows.json；
  2) 精确：全部 64,839 个掩码的各尺寸最大估计值，Σ_g max 判 ZF 精确可行；独立穷举 PRG 组合的最少成本与独立 scipy MILP，
     对照 rows.json 的 exact_feasible 与 exact 成本；
  3) 胜出解（exact、ru_level、all_on、ru_count、greedy_back、rank_power、rank_q、GNN×3、无 MP×3）：
     重算估计/真实 SE、逐天线与总功率、ZF 残差、成本与估计侧达标；
  4) 逐掩码 SE：每布局每 PRG 30 个随机天线掩码 + 15 个整 RU 掩码（ZF 与 MRT），对照被测实现 zf2.eval_masks（只在此导入）；
  5) 盲评真 H：ε = 0 时 Ĥ ≡ H；另在 3 个布局上生成 ε = 0.1 的信道，被测实现的估计侧与 Ĥ、真实侧与 H（同一 Ĥ0 权值）一致。
"""

import argparse
import datetime as dt
import itertools
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import common2 as cm
import env2

M, K, U, B, P_PRG = 16, 4, 4, 4, 2
N = M // K
NOISES = (-90, -80, -70, -60, -50)
KAPPA = 0.98
TOL = 1e-9
OUT = cm.RESULTS_DIR / 'm2_d05_reeval_20261129'
SINGLE = ('exact', 'ru_level', 'all_on', 'ru_count', 'greedy_back', 'rank_power', 'rank_q')
LEARNED = tuple(f'{a}_s{s}' for a in ('gnn', 'nomp') for s in (17, 37, 71))


class PhaseRun(cm.Run):
    def __init__(self, phase, params):
        self.dir = OUT / phase
        if self.dir.exists() and any(self.dir.iterdir()):
            raise FileExistsError(f'{self.dir} 已存在且非空，拒绝覆盖')
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / 'src').mkdir()
        for f in cm.M2_DIR.glob('*.py'):
            shutil.copy2(f, self.dir / 'src' / f.name)
        meta = dict(name=f'm2_d05_reeval/{phase}', started=dt.datetime.now().isoformat(timespec='seconds'),
                    command=' '.join(sys.argv), cwd=os.getcwd(), python=sys.version.split()[0], numpy=np.__version__,
                    git=cm.git_commit(), params=params)
        (self.dir / 'metadata.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str))
        (self.dir / 'status').write_text('running\n')
        self._log = open(self.dir / 'log.txt', 'a', encoding='utf-8')


# ---------------------------------------------------------------- 独立打分

def sinr_sum(X, W, s2s):
    """X [U, M] 一个 PRB 的信道，W [M, U] → 各噪声下 Σ_u log2(1 + S/(I + σ²))。"""
    G = X @ W
    Pw = np.abs(G) ** 2
    S = np.array([Pw[u, u] for u in range(U)])
    I = np.array([sum(Pw[u, v] for v in range(U) if v != u) for u in range(U)])
    return np.array([np.sum(np.log2(1 + S / (I + s2))) for s2 in s2s])


def zf_single(Hh_g, H_g, S, s2s):
    """一个掩码：pinv 权值、PRG 内各 PRB 的估计/真实值、功率与残差。"""
    H0 = Hh_g[0][:, S]
    Wt = np.linalg.pinv(H0)
    q = np.sum(np.abs(Wt) ** 2, axis=1)
    c = np.sqrt(env2.P_MAX / q.max())
    W = np.zeros((M, U), complex)
    W[S] = c * Wt
    est = sum(sinr_sum(Hh_g[b], W, s2s) for b in range(Hh_g.shape[0]))
    tru = sum(sinr_sum(H_g[b], W, s2s) for b in range(H_g.shape[0]))
    pw = np.sum(np.abs(W) ** 2, axis=1)
    resid = float(np.max(np.abs(Hh_g[0] @ W - c * np.eye(U))) / c)
    return est, tru, dict(pmax=float(pw.max() / env2.P_MAX), ptot=float(pw.sum() / (S.sum() * env2.P_MAX)), resid=resid)


def mrt_single(Hh_g, H_g, ru_on, s2s):
    """整 RU 掩码 ru_on [N]（布尔）：显式循环的原稿 MRT。返回 legal、est、true、功率诊断。"""
    H0 = Hh_g[0]
    v = []
    for n in range(N):
        nrm = [sum(abs(H0[u, n * K + k]) ** 2 for k in range(K)) for u in range(U)]
        v.append(int(np.argmax(nrm)))
    served = {v[n] for n in range(N) if ru_on[n]}
    legal = len(served) == U
    W = np.zeros((M, U), complex)
    peak_err = 0.0
    for n in range(N):
        if not ru_on[n]:
            continue
        amax = max(abs(H0[v[n], n * K + k]) for k in range(K))
        for k in range(K):
            j = n * K + k
            W[j, v[n]] = np.sqrt(env2.P_MAX) * np.conj(H0[v[n], j]) / amax
        peak = max(abs(W[n * K + k, v[n]]) ** 2 for k in range(K))
        peak_err = max(peak_err, abs(peak / env2.P_MAX - 1))
    est = sum(sinr_sum(Hh_g[b], W, s2s) for b in range(Hh_g.shape[0]))
    tru = sum(sinr_sum(H_g[b], W, s2s) for b in range(H_g.shape[0]))
    pw = np.sum(np.abs(W) ** 2, axis=1)
    return legal, est, tru, dict(pmax=float(pw.max() / env2.P_MAX), peak_err=float(peak_err), mapping=v)


def zf_enum(Hh_g, s2s):
    """全部 |S| ≥ U 掩码（按尺寸批量 pinv）：各尺寸最大估计值 [噪声, M+1]（无为 -inf）与最小奇异值比。"""
    H0 = Hh_g[0]
    best = np.full((len(s2s), M + 1), -np.inf)
    n_masks, min_ratio = 0, np.inf
    for m in range(U, M + 1):
        idx = np.array(list(itertools.combinations(range(M), m)))
        n_masks += len(idx)
        A = np.transpose(H0[:, idx], (1, 0, 2))                     # [C, U, m]
        sv = np.linalg.svd(A, compute_uv=False)
        min_ratio = min(min_ratio, float(np.min(sv[:, -1] / sv[:, 0])))
        Wt = np.linalg.pinv(A)                                       # [C, m, U]
        q = np.sum(np.abs(Wt) ** 2, axis=2)
        W = np.sqrt(env2.P_MAX / q.max(1))[:, None, None] * Wt
        val = np.zeros((len(s2s), len(idx)))
        for b in range(Hh_g.shape[0]):
            X = np.transpose(Hh_g[b][:, idx], (1, 0, 2))
            Pw = np.abs(X @ W) ** 2                                  # [C, U, U]
            S = np.diagonal(Pw, axis1=1, axis2=2)
            I = Pw.sum(2) - S
            for i, s2 in enumerate(s2s):
                val[i] += np.sum(np.log2(1 + S / (I + s2)), axis=1)
        best[:, m] = val.max(1)
    return best, n_masks, min_ratio


def brute(options, target):
    out = None
    for combo in itertools.product(*options):
        if sum(v for _, v in combo) >= target - TOL:
            c = sum(c for c, _ in combo)
            out = c if out is None or c < out else out
    return out


def milp(options, target):
    from scipy.optimize import Bounds, LinearConstraint, milp as _milp
    flat = [(g, c, v) for g, ol in enumerate(options) for c, v in ol]
    cost = np.array([c for _, c, _ in flat], float)
    val = np.array([v for _, _, v in flat])
    A = np.zeros((len(options), len(flat)))
    for i, (g, _, _) in enumerate(flat):
        A[g, i] = 1
    r = _milp(cost, constraints=[LinearConstraint(A, 1, 1), LinearConstraint(val[None], target - TOL, np.inf)],
              integrality=np.ones(len(flat)), bounds=Bounds(0, 1))
    return None if r.x is None else int(round(r.fun))


def key_to_mask(key):
    return np.array([(int(key) >> j) & 1 for j in range(M)], bool)


# ---------------------------------------------------------------- 一个布局

def layout_check(args):
    d, recs, blind = args
    cm.single_thread()
    import zf2                                                       # 被测实现：只用于第 4、5 项的逐掩码对照
    t0 = time.perf_counter()
    D = env2.drop(d, M, K, U, B, 0.0)
    groups = env2.prgs(B, P_PRG)
    s2s = [env2.noise_mw(n) for n in NOISES]
    out = dict(d=d, H_equals_Hh=bool(np.array_equal(D['H'], D['Hh'])), states=[], per_mask={}, blind=None)
    ru_sets = [np.array([(s >> n) & 1 for n in range(N)], bool) for s in range(1, 2 ** N)]
    zf_ru, mrt_ru, enum = [], [], []
    for g in groups:
        Hh_g, H_g = D['Hh'][g], D['H'][g]
        zf_ru.append([zf_single(Hh_g, H_g, np.repeat(r, K), s2s) for r in ru_sets])
        mrt_ru.append([mrt_single(Hh_g, H_g, r, s2s) for r in ru_sets])
        enum.append(zf_enum(Hh_g, s2s))
    for k, nd in enumerate(NOISES):
        rec = recs[nd]
        ref_zf = sum(max(x[0][k] for x in zf_ru[gi]) for gi in range(len(groups)))
        legal_prg = [any(x[0] for x in mrt_ru[gi]) for gi in range(len(groups))]
        legal = all(legal_prg)
        ref_mrt = sum(max(x[1][k] for x in mrt_ru[gi] if x[0]) for gi in range(len(groups))) if legal else None
        F_ref = 'mrt' if (legal and ref_mrt > ref_zf) else 'zf'
        target = KAPPA * (ref_mrt if F_ref == 'mrt' else ref_zf)
        zmax = sum(float(np.max(enum[gi][0][k][np.isfinite(enum[gi][0][k])])) for gi in range(len(groups)))
        feas = zmax >= target - TOL
        ru_ok = ref_zf >= target - TOL
        cat = ('mrt_illegal' if not legal else 'mrt_le_zf' if F_ref == 'zf' else 't_up_ru_ok' if ru_ok
               else 't_up_ant_only' if feas else 'zf_infeasible')
        opts = [[(len(g) * m, float(enum[gi][0][k, m])) for m in range(U, M + 1) if np.isfinite(enum[gi][0][k, m])]
                for gi, g in enumerate(groups)]
        c_brute, c_milp = brute(opts, target), milp(opts, target)
        ex = rec['d05']['exact']
        c_rows = int(round(ex['ant_per_prb'] * B)) if ex.get('found') else None
        st = dict(d=d, noise=nd, category_rows=rec['category'], category_ind=cat,
                  T_rel=abs(target / B - rec['T']) / rec['T'], T_fix_rel=abs(KAPPA * ref_zf / B - rec['T_fix']) / rec['T_fix'],
                  se_ref_zf_rel=abs(ref_zf / B - rec['se_ref_zf']) / rec['se_ref_zf'],
                  mrt_legal_rows=rec['mrt_legal'], mrt_legal_ind=legal, mrt_legal_prg_ind=legal_prg,
                  se_ref_mrt_rel=(abs(ref_mrt / B - rec['se_ref_mrt']) / rec['se_ref_mrt']) if (legal and rec['se_ref_mrt']) else None,
                  F_ref_rows=rec['F_ref'], F_ref_ind=F_ref, zf_ant_max_rel=abs(zmax / B - rec['se_max_zf_ant']) / rec['se_max_zf_ant'],
                  feasible_rows=rec['exact_feasible'], feasible_ind=bool(feas), margin_over_target=float(zmax / target - 1),
                  exact_cost_rows=c_rows, exact_cost_brute=c_brute, exact_cost_milp=c_milp, solutions={})
        for meth in SINGLE + LEARNED:
            x = rec['d05'][meth]
            if not x.get('found'):
                st['solutions'][meth] = dict(found=False)
                continue
            masks = [key_to_mask(kk) for kk in x['masks']]
            est = tru = 0.0
            cost = 0
            pm = pt = rs = 0.0
            for gi, (g, S) in enumerate(zip(groups, masks)):
                e, t, pw = zf_single(D['Hh'][g], D['H'][g], S, [s2s[k]])
                est, tru, cost = est + e[0], tru + t[0], cost + len(g) * int(S.sum())
                pm, pt, rs = max(pm, pw['pmax']), max(pt, pw['ptot']), max(rs, pw['resid'])
            if meth in LEARNED:
                e_rows, t_rows, c_saved = x['est'], x['true'], x['cost']
            else:
                e_rows, t_rows, c_saved = x['est'] * B, x['true'] * B, int(round(x['ant_per_prb'] * B))
            st['solutions'][meth] = dict(found=True, est_rel=abs(est - e_rows) / e_rows, true_rel=abs(tru - t_rows) / t_rows,
                                         cost_match=bool(cost == c_saved), est_ok=bool(est >= target - TOL),
                                         pmax=pm, ptot=pt, resid=rs)
        out['states'].append(st)
    # 4) 逐掩码 SE：被测实现 vs 独立实现
    rng = np.random.default_rng([20261129, d])
    all_masks, _ = zf2.all_masks(M, U)
    pm = dict(zf_random=0, zf_ru=0, mrt_ru=0, zf_maxrel=0.0, mrt_maxrel=0.0, mrt_legal_mismatch=0)
    for gi, g in enumerate(groups):
        Hh_g, H_g = D['Hh'][g], D['H'][g]
        pick = all_masks[rng.choice(len(all_masks), 30, replace=False)]
        rum = np.array([np.repeat(r, K) for r in ru_sets])
        for mk, label in ((pick, 'zf_random'), (rum, 'zf_ru')):
            e_t, t_t, ok_t, _ = zf2.eval_masks(Hh_g, H_g, mk, env2.P_MAX, s2s, 'zf', K)
            for i, S in enumerate(mk):
                e, t, _ = zf_single(Hh_g, H_g, S, s2s)
                pm['zf_maxrel'] = max(pm['zf_maxrel'], float(np.max(np.abs(e_t[:, i] - e) / e)),
                                      float(np.max(np.abs(t_t[:, i] - t) / t)))
                pm[label] += 1
        e_t, t_t, ok_t, _ = zf2.eval_masks(Hh_g, H_g, rum, env2.P_MAX, s2s, 'mrt', K)
        for i, r in enumerate(ru_sets):
            legal, e, t, _ = mrt_single(Hh_g, H_g, r, s2s)
            pm['mrt_legal_mismatch'] += int(bool(ok_t[i]) != legal)
            if legal:
                pm['mrt_maxrel'] = max(pm['mrt_maxrel'], float(np.max(np.abs(e_t[:, i] - e) / e)),
                                       float(np.max(np.abs(t_t[:, i] - t) / t)))
            pm['mrt_ru'] += 1
    out['per_mask'] = pm
    # 5) 盲评真 H：ε = 0.1 时被测实现估计侧用 Ĥ、真实侧用 H（权值都来自 Ĥ0）
    if blind:
        De = env2.drop(d, M, K, U, B, 0.1)
        nmse = float(np.sum(np.abs(De['Hh'] - De['H']) ** 2) / np.sum(np.abs(De['H']) ** 2))
        bl = dict(nmse=nmse, n=0, est_maxrel=0.0, true_maxrel=0.0, true_differs_from_est=0)
        for gi, g in enumerate(groups):
            pick = all_masks[rng.choice(len(all_masks), 20, replace=False)]
            e_t, t_t, _, _ = zf2.eval_masks(De['Hh'][g], De['H'][g], pick, env2.P_MAX, s2s, 'zf', K)
            for i, S in enumerate(pick):
                e, t, _ = zf_single(De['Hh'][g], De['H'][g], S, s2s)
                bl['est_maxrel'] = max(bl['est_maxrel'], float(np.max(np.abs(e_t[:, i] - e) / e)))
                bl['true_maxrel'] = max(bl['true_maxrel'], float(np.max(np.abs(t_t[:, i] - t) / t)))
                bl['true_differs_from_est'] += int(np.max(np.abs(e - t)) > 1e-6)
                bl['n'] += 1
        out['blind'] = bl
    out['enum'] = dict(n_masks_per_prg=[e[1] for e in enum], min_sv_ratio=min(e[2] for e in enum))
    out['mrt_peak_err'] = max(x[3]['peak_err'] for gi in range(len(groups)) for x in mrt_ru[gi] if x[0]) \
        if any(x[0] for gi in range(len(groups)) for x in mrt_ru[gi]) else None
    out['mrt_pmax'] = max(x[3]['pmax'] for gi in range(len(groups)) for x in mrt_ru[gi])
    out['seconds'] = time.perf_counter() - t0
    return out


def sample_layouts(rows, rng):
    by_d = {}
    for r in rows:
        by_d.setdefault(r['d'], {})[r['noise']] = r
    cats = {d: {v['category'] for v in rs.values()} for d, rs in by_d.items()}
    legal = {d for d, rs in by_d.items() if any(v['mrt_legal'] for v in rs.values())}
    pick = []

    def take(pool, n):
        pool = sorted(set(pool) - set(pick))
        if pool:
            pick.extend(int(x) for x in rng.choice(pool, min(n, len(pool)), replace=False))

    take([d for d in by_d if 't_up_ant_only' in cats[d]], 3)
    take([d for d in by_d if 't_up_ru_ok' in cats[d]], 2)
    take([d for d in legal if 'zf_infeasible' in cats[d]], 3)
    take([d for d in by_d if d not in legal], 4)
    return pick, by_d


def main():
    cm.single_thread()
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    rows = json.loads((OUT / 'full' / 'rows.json').read_text())
    rng = np.random.default_rng(20261129)
    lays, by_d = sample_layouts(rows, rng)
    run = PhaseRun('indep', dict(layouts=lays, noises=NOISES, rows=str(OUT / 'full' / 'rows.json'), seed=20261129,
                                 blind_eps=0.1, blind_layouts=lays[:3]))
    run.log('抽样布局', lays)
    jobs = [(d, by_d[d], i < 3) for i, d in enumerate(lays)]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(layout_check, jobs))
    sts = [s for r in res for s in r['states']]
    sol = [(s['noise'], m, x) for s in sts for m, x in s['solutions'].items() if x['found']]
    worst = dict(
        n_layouts=len(res), n_states=len(sts), categories_ind={c: sum(s['category_ind'] == c for s in sts)
                                                                for c in sorted({s['category_ind'] for s in sts})},
        category_mismatch=sum(s['category_ind'] != s['category_rows'] for s in sts),
        T_rel=max(s['T_rel'] for s in sts), T_fix_rel=max(s['T_fix_rel'] for s in sts),
        se_ref_zf_rel=max(s['se_ref_zf_rel'] for s in sts),
        se_ref_mrt_rel=max([s['se_ref_mrt_rel'] for s in sts if s['se_ref_mrt_rel'] is not None], default=None),
        mrt_legal_mismatch=sum(s['mrt_legal_ind'] != s['mrt_legal_rows'] for s in sts),
        F_ref_mismatch=sum(s['F_ref_ind'] != s['F_ref_rows'] for s in sts),
        zf_ant_max_rel=max(s['zf_ant_max_rel'] for s in sts),
        feasible_mismatch=sum(s['feasible_ind'] != s['feasible_rows'] for s in sts),
        min_abs_margin=min(abs(s['margin_over_target']) for s in sts),
        exact_cost_mismatch_brute=sum(s['exact_cost_brute'] != s['exact_cost_rows'] for s in sts),
        exact_cost_mismatch_milp=sum(s['exact_cost_milp'] != s['exact_cost_rows'] for s in sts),
        n_solutions=len(sol), sol_est_rel=max(x['est_rel'] for _, _, x in sol), sol_true_rel=max(x['true_rel'] for _, _, x in sol),
        sol_cost_mismatch=sum(not x['cost_match'] for _, _, x in sol), sol_est_fail=sum(not x['est_ok'] for _, _, x in sol),
        sol_pmax=max(x['pmax'] for _, _, x in sol), sol_ptot=max(x['ptot'] for _, _, x in sol),
        sol_resid=max(x['resid'] for _, _, x in sol),
        per_mask=dict(zf_random=sum(r['per_mask']['zf_random'] for r in res), zf_ru=sum(r['per_mask']['zf_ru'] for r in res),
                      mrt_ru=sum(r['per_mask']['mrt_ru'] for r in res),
                      zf_maxrel=max(r['per_mask']['zf_maxrel'] for r in res),
                      mrt_maxrel=max(r['per_mask']['mrt_maxrel'] for r in res),
                      mrt_legal_mismatch=sum(r['per_mask']['mrt_legal_mismatch'] for r in res)),
        blind=[r['blind'] for r in res if r['blind']], H_equals_Hh=all(r['H_equals_Hh'] for r in res),
        enum_masks_per_prg=sorted({n for r in res for n in r['enum']['n_masks_per_prg']}),
        enum_min_sv_ratio=min(r['enum']['min_sv_ratio'] for r in res),
        mrt_peak_err=max([r['mrt_peak_err'] for r in res if r['mrt_peak_err'] is not None], default=None),
        mrt_pmax=max(r['mrt_pmax'] for r in res), seconds=[round(r['seconds'], 1) for r in res])
    ok = all([worst['category_mismatch'] == 0, worst['T_rel'] < 1e-9, worst['T_fix_rel'] < 1e-9, worst['se_ref_zf_rel'] < 1e-9,
              worst['se_ref_mrt_rel'] is None or worst['se_ref_mrt_rel'] < 1e-9, worst['mrt_legal_mismatch'] == 0,
              worst['F_ref_mismatch'] == 0, worst['zf_ant_max_rel'] < 1e-9, worst['feasible_mismatch'] == 0,
              worst['exact_cost_mismatch_brute'] == 0, worst['exact_cost_mismatch_milp'] == 0,
              worst['sol_est_rel'] < 1e-9, worst['sol_true_rel'] < 1e-9, worst['sol_cost_mismatch'] == 0,
              worst['sol_est_fail'] == 0, worst['sol_pmax'] <= 1 + 1e-9, worst['sol_ptot'] <= 1 + 1e-9,
              worst['sol_resid'] < 1e-9, worst['per_mask']['zf_maxrel'] < 1e-9, worst['per_mask']['mrt_maxrel'] < 1e-9,
              worst['per_mask']['mrt_legal_mismatch'] == 0, worst['H_equals_Hh'],
              all(b['est_maxrel'] < 1e-9 and b['true_maxrel'] < 1e-9 and b['true_differs_from_est'] == b['n'] for b in worst['blind']),
              worst['enum_masks_per_prg'] == [64839], worst['mrt_peak_err'] is None or worst['mrt_peak_err'] < 1e-12,
              worst['mrt_pmax'] <= 1 + 1e-9])
    run.save_json('indep.json', dict(worst=worst, layouts=res))
    run.log('worst', json.dumps(worst, ensure_ascii=False, default=float))
    run.log('all_pass', ok)
    run.finish(ok)


if __name__ == '__main__':
    main()
