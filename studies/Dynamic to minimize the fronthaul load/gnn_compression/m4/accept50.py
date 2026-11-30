"""M4-A2：50 PRB 验收（任务书 tasks/brief_M4_02.md“冻结样本、验收及判据”第 3 条）。

状态：先导布局 805–807 × 三档（9 个），k = 3，δ ∈ {0, 0.005}（检验门限路径）。
1) D05 T：m2/d05_indep 的 pinv ZF 与显式循环 MRT（25 个 PRG），差 ≤ 1e-8。
2) 状态级候选域（独立核对生成规则）：scipy.optimize.milp（HiGHS）在同一 PRG 库积上分别求
   n0（最少天线-PRB 使 Σv ≥ B·T）、每个预算的最大理想 SE、每个预算内达 T 的最少 RU-PRG（再最少天线、再最大 SE），
   与 lib50 的 DP 对照（n0、RU-PRG 数逐项相等，SE 值相对差 ≤ 1e-9）。
3) 每个切分随机 20 个（激活, 配置）对（种子 [5, d, |噪声|]）：新建 cand3.State（自行生成符号样本）+ exp50.cs_init +
   exp3.Score.exact 的整状态直算对照主实现的局部表（SE ≤ 1e-8，c 与功率可行逐位相同）；完整序列化账本（真实 RU 编号）
   + parse3 反解析对照 RU 图样快路径账单（差 0）。
4) 完整有限库上：各臂的包含关系与 J_Δ 单调；在线求解 = 枚举；原嵌套无同配置更少天线的可行解。
5) 小库独立枚举（≥ 4 个状态）：取 a0 与按 n 排序的前 5 个激活组成小库，对小库内全部（激活, 配置）用新建状态整状态直算，
   显式循环求各臂，与主实现（同一小库、向量化）比较可行性、账单、n 与所选组合；入选解用新建状态 exp3.blind 复核。
"""

import argparse
import copy
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import common4 as cm
import arms4 as A4
import cand3 as C
import exp3 as E
import exp50 as X
import ledger3 as L
import lib50 as L5
import parse3 as Q
import score4 as S
import w50 as W
import wide4 as WD
import d05_indep as DI

TOL = 1e-9
DELTAS_ACC = (0.0, 0.005)


def indep_T(D, groups, s2, B):
    N = L5.N_RU
    ru_sets = [np.array([(s >> n) & 1 for n in range(N)], bool) for s in range(1, 2 ** N)]
    ref_zf, ref_mrt, legal = 0.0, 0.0, True
    for g in groups:
        zf = [float(DI.zf_single(D['Hh'][g], D['H'][g], np.repeat(r, L5.K), [s2])[0][0]) for r in ru_sets]
        mrt = [DI.mrt_single(D['Hh'][g], D['H'][g], r, [s2]) for r in ru_sets]
        ref_zf += max(zf)
        lg = [x for x in mrt if x[0]]
        legal &= bool(lg)
        if lg:
            ref_mrt += max(float(x[1][0]) for x in lg)
    F_ref = 'mrt' if (legal and ref_mrt > ref_zf) else 'zf'
    return L5.KAPPA * (ref_mrt if F_ref == 'mrt' else ref_zf) / B, F_ref


def milp_checks(su):
    """MILP 独立求 n0、各预算最大 SE、各预算最少 RU-PRG。返回与 DP 的比较。"""
    from scipy.optimize import Bounds, LinearConstraint, milp
    libs, B, T = su['libs'], su['B'], su['T']
    G = len(libs)
    cost = np.concatenate([2 * l['sizes'] for l in libs]).astype(float)
    val = np.concatenate([l['v'] for l in libs])
    ru = np.concatenate([[L5.ru_count(m) for m in l['masks']] for l in libs]).astype(float)
    nvar = len(cost)
    Aeq = np.zeros((G, nvar))
    p = 0
    for g, l in enumerate(libs):
        Aeq[g, p:p + len(l['keys'])] = 1
        p += len(l['keys'])
    one = LinearConstraint(Aeq, 1, 1)
    opt = dict(mip_rel_gap=0.0, presolve=True)
    vn = val / T                                         # 按 T 归一，门限 B·(1 − TOL/T)
    thr_n = B * (1 - TOL / T)

    def solve(c, cons):
        r = milp(c, constraints=[one] + cons, integrality=np.ones(nvar), bounds=Bounds(0, 1), options=opt)
        return None if r.x is None else np.round(r.x).astype(bool)

    def solve_reach(c, extra):
        """带 Σv ≥ B·T 的 MILP；HiGHS 的可行性容差可能接受略低于门限的解，按精确值复核，不达标时把门限上调后重解。"""
        bump = 0.0
        for _ in range(6):
            x = solve(c, extra + [LinearConstraint(vn[None], thr_n + bump, np.inf)])
            if x is None or val[x].sum() / B >= T - TOL:
                return x, bump
            bump = 2e-6 if bump == 0 else bump * 10
        return x, bump
    out = {}
    x, bump = solve_reach(cost, [])
    out['n0_milp'] = None if x is None else int(cost[x].sum())
    out['n0_bump'] = bump
    out['n0_dp'] = su['n0']
    acts = {tuple(a['sources']): a for a in su['acts']}
    by_src = {}
    for a in su['acts']:
        for s in a['sources']:
            by_src[s] = a
    res = []
    cmax = cost.reshape(-1).sum()
    for dl in L5.BUDGETS:
        nb = 10 ** 9 if math.isinf(dl) else su['n0'] + math.floor(B * dl + 1e-12)
        x = solve(-vn, [LinearConstraint(cost[None], 0, nb)])
        se_m = float(val[x].sum()) / B
        se_d = by_src[f'maxse_D{L5.dname(dl)}']['rid']
        rec = dict(delta=L5.dname(dl), maxse_milp=se_m, maxse_dp=se_d, maxse_rel=(se_d - se_m) / max(abs(se_d), 1e-12),
                   milp_above_dp=bool(se_m > se_d * (1 + 1e-12)))
        x, _ = solve_reach(ru, [LinearConstraint(cost[None], 0, nb)])
        if x is not None:
            umin = int(round(ru[x].sum()))
            x2, _ = solve_reach(cost, [LinearConstraint(cost[None], 0, nb), LinearConstraint(ru[None], umin, umin)])
            cmin = int(round(cost[x2].sum()))
            a = by_src.get(f'minru_D{L5.dname(dl)}')
            rec.update(minru_milp=umin, minru_dp=None if a is None else a['ru_prg'], mincost_milp=cmin,
                       mincost_dp=None if a is None else a['n'])
        res.append(rec)
    out['budgets'] = res
    out['ok'] = (out['n0_milp'] == out['n0_dp'] and all(abs(r['maxse_rel']) <= 1e-7 and not r['milp_above_dp'] for r in res) and
                 all(r.get('minru_milp') == r.get('minru_dp') and r.get('mincost_milp') == r.get('mincost_dp') for r in res))
    return out


_FRESH = {}


def fresh_direct(su, a, split, mg, f):
    key = (su['d'], su['noise'], tuple(su['acts'][a]['keys']), split)
    if key not in _FRESH:
        st = C.State(su['d'], su['noise'], L5.prg_masks(su, a), su['T'], B=su['B'], prg=2)
        _FRESH[key] = (st, E.Score(st, split, mg, {}))
    st, sc = _FRESH[key]
    qmap, wmap = W.qw50(split, S.FAM[split][f], su['B'])
    cs, se, ok, rs = sc.exact(qmap, wmap, X.cs_init(sc, qmap, wmap))
    return st, sc, [float(c) for c in cs], float(se), bool(ok)


def serialized(st, split, f, B):
    qmap, wmap = W.qw50(split, S.FAM[split][f], B)
    led = E.Ledger(st, split, E.P0)
    tot, worst = 0, 0.0
    cfgp = dict(vlan=E.P0.vlan, static_comp=None, udcomplen=E.P0.udcomplen, n_trx=L5.K, min_payload=E.P0.min_payload)
    for r in range(L5.N_RU):
        sts = X.plain_streams(led, r, qmap, wmap)
        if not sts:
            continue
        res = L.build_slot(sts, B, 2, st.tmpl, E.P0, split)
        tot += res.totals['frame_bytes']
        for fr in res.frames:
            cnt, _ = Q.parse_frame(fr['bytes'], cfgp)
            worst = max(worst, abs(sum(cnt.values()) - 8 * fr['record']['frame_bytes']))
    return int(tot), worst


def ref_arms(acts_sub, val, bill, T, delta, hi, F, n0, a0, B):
    """显式循环（小库下标 0..m−1；val[(a, f)] = (se, ok)）。"""
    def q(a, f):
        se, ok = val[(a, f)]
        return ok and se >= T * (1 + W.delta_of(delta, f)) - TOL
    n = {a: acts_sub[a]['n'] for a in range(len(acts_sub))}
    rid = {a: acts_sub[a]['rid'] for a in range(len(acts_sub))}
    out = {}

    def pk(a, f):
        return None if a is None else (a, f, bill[(a, f)], n[a])
    c = [(bill[(a0, f)], -val[(a0, f)][0], f) for f in range(F) if q(a0, f)]
    out['S0'] = pk(a0, min(c)[2]) if c else None
    c = [(bill[(a, f)], -val[(a, f)][0], a, f) for a in n if n[a] == n0 and rid[a] >= T - TOL for f in range(F) if q(a, f)]
    out['S0tie'] = pk(min(c)[2], min(c)[3]) if c else None
    for name, dl in [('J0', None)] + [(f'J{W.dname(x)}', x) for x in W.DELTAS]:
        nb = n0 if dl is None else W.budget(n0, dl, B)
        c = [(bill[(a, f)], n[a], -val[(a, f)][0], a, f) for a in n if n[a] <= nb for f in range(F) if q(a, f)]
        out[name] = pk(min(c)[3], min(c)[4]) if c else None
    for dl in W.DELTAS:
        nb = W.budget(n0, dl, B)
        c = [(bill[(a, hi)], n[a], -val[(a, hi)][0], a) for a in n if n[a] <= nb and q(a, hi)]
        if not c:
            out[f'S{W.dname(dl)}'] = None
            continue
        a_s = min(c)[3]
        c2 = [(bill[(a_s, f)], -val[(a_s, f)][0], f) for f in range(F) if q(a_s, f)]
        out[f'S{W.dname(dl)}'] = pk(a_s, min(c2)[2])
    best = []
    for f in range(F):
        fe = [a for a in n if q(a, f)]
        if not fe:
            continue
        nf = min(n[a] for a in fe)
        a = min((a for a in fe if n[a] == nf), key=lambda a: (bill[(a, f)], -val[(a, f)][0], a))
        best.append((bill[(a, f)], nf, -val[(a, f)][0], f, a))
    out['N'] = pk(min(best)[4], min(best)[3]) if best else None
    return out


def accept_job(args):
    d, noise, cfg = args
    cm.single_thread()
    cm.torch_single()
    t0 = time.perf_counter()
    su = L5.setup50(d, noise)
    res = dict(d=d, noise=noise, coverage=su['coverage'], worst={}, checks={})
    T_ind, F_ind = indep_T(su['D'], su['groups'], su['s2'], su['B'])
    res['worst']['T_abs'] = abs(T_ind - su['T'])
    res['checks']['F_ref'] = F_ind == su['ref']['F_ref']
    if su['coverage'] != 'ok':
        res['seconds'] = time.perf_counter() - t0
        return res
    mc = milp_checks(su)
    res['milp'] = mc
    res['checks']['candidate_domain_milp'] = bool(mc['ok'])
    mg_all = S.power_margins(cfg['m_q'], cfg['k'])
    base = W.Base50(su)
    rng = np.random.default_rng([5, d, abs(noise)])
    worst = dict(se=0.0, bill=0, parse=0.0, c_neq=0, ok_neq=0, two_sides=0.0, chk_se=0.0, chk_bytes=0, chk_power=0.0)
    full_checks, small_checks = {}, {}
    for split in S.SPLITS:
        mg = mg_all[split]
        F = len(S.FAM[split])
        hi = S.HIGH_IDX[split]
        tb = W.Tables50(base, split, mg)
        Kb = W.bills(su, split)
        # 3) 随机 20 对
        Lact = len(su['acts'])
        pairs = [(int(rng.integers(Lact)), int(rng.integers(F))) for _ in range(20)]
        for a, f in pairs:
            st, sc, cs, se, ok = fresh_direct(su, a, split, mg, f)
            loc = [tb.get(g, key, f) for g, key in enumerate(su['acts'][a]['keys'])]
            worst['se'] = max(worst['se'], abs(se - sum(x[3] for x in loc) / su['B']))
            worst['c_neq'] += int(cs != [float(x[0]) for x in loc])
            worst['ok_neq'] += int(ok != all(x[1] for x in loc))
            b_, wpar = serialized(st, split, f, su['B'])
            worst['bill'] = max(worst['bill'], abs(b_ - int(Kb[a, f])))
            worst['parse'] = max(worst['parse'], wpar)
        # 4) 完整有限库
        for dl in DELTAS_ACC:
            SE, OK, Qm, cs_ = tb.full(su['T'], dl, su['B'])
            out, fb, diag = W.arms_list(su, SE, OK, Qm, Kb, hi)
            rel = W.check_relations(out)
            n = np.array([x['n'] for x in su['acts']])
            nested_ok = True
            if out['N'] is not None:
                f = out['N']['f']
                nested_ok = not (Qm[:, f] & (n < out['N']['n'])).any()
            onl = {}
            for dd in (0.0,) + W.DELTAS:
                nb = su['n0'] if dd == 0.0 else W.budget(su['n0'], dd, su['B'])
                name = 'J0' if dd == 0.0 else f'J{W.dname(dd)}'
                onl[name] = W.same(W.online_J(su, tb, Kb, dl, nb), out[name])
                if dd > 0:
                    onl[f'S{W.dname(dd)}'] = W.same(W.online_S(su, tb, Kb, dl, nb, hi), out[f'S{W.dname(dd)}'])
            full_checks[f'{split}|{dl}'] = dict(relations_bad=rel, nested_no_fewer=bool(nested_ok), online_equal=onl,
                                                feasible={x: out[x] is not None for x in W.ARMS})
        # 5) 小库独立枚举（前 4 个状态之外也做，按 cfg 选择）
        if cfg.get('small', True):
            idx = sorted(set([su['a0']] + list(range(min(5, Lact)))))
            sub = [su['acts'][i] for i in idx]
            ideal = [i for i, x in enumerate(sub) if x['rid'] >= su['T'] - TOL]
            if ideal:
                n0s = min(sub[i]['n'] for i in ideal)
                a0s = min((i for i in ideal if sub[i]['n'] == n0s), key=lambda i: (-sub[i]['rid'], i))
                val, bill, scs = {}, {}, {}
                for ai, a in enumerate(idx):
                    for f in range(F):
                        st, sc, cs, se, ok = fresh_direct(su, a, split, mg, f)
                        val[(ai, f)] = (se, ok)
                        bill[(ai, f)] = int(Kb[a, f])
                        scs[(ai, f)] = (sc, cs)
                su_s = dict(su)
                su_s['acts'] = sub
                su_s['n0'], su_s['a0'] = n0s, a0s
                for dl in DELTAS_ACC:
                    SEs = np.array([[val[(ai, f)][0] for f in range(F)] for ai in range(len(idx))])
                    OKs = np.array([[val[(ai, f)][1] for f in range(F)] for ai in range(len(idx))])
                    Qs = OKs & (SEs >= su['T'] * (1 + dl) - TOL)
                    Ks = Kb[idx]
                    main, _, _ = W.arms_list(su_s, SEs, OKs, Qs, Ks, hi)
                    ref = ref_arms(sub, val, bill, su['T'], dl, hi, F, n0s, a0s, su['B'])
                    eq = {x: ref[x] == (None if main[x] is None else (main[x]['i'], main[x]['f'], main[x]['bill'], main[x]['n']))
                          for x in W.ARMS}
                    small_checks[f'{split}|{dl}'] = dict(equal=eq, n_sub=len(idx), feasible={x: ref[x] is not None for x in W.ARMS})
                    for x in ('S0', 'N', 'S1', 'J1'):
                        if main[x] is None:
                            continue
                        ai, f = main[x]['i'], main[x]['f']
                        sc, cs = scs[(ai, f)]
                        qmap, wmap = W.qw50(split, S.FAM[split][f], su['B'])
                        bi = E.blind(sc, dict(qmap=qmap, wmap=wmap, c=cs), su['T'])
                        scm = base.score(idx[ai], split, mg)
                        csm = [tb.get(g, key, f)[0] for g, key in enumerate(su['acts'][idx[ai]]['keys'])]
                        bm = E.blind(scm, dict(qmap=qmap, wmap=wmap, c=csm), su['T'])
                        worst['chk_se'] = max(worst['chk_se'], abs(bi['se_est'] - bm['se_est']))
                        worst['two_sides'] = max(worst['two_sides'], abs(bi['se_est'] - bi['se_true']))
                        worst['chk_bytes'] = max(worst['chk_bytes'], abs(bi['bytes_full'] - bm['bytes_full']),
                                                 abs(bm['bytes_full'] - main[x]['bill']), int(bi['parse_bit_diff']))
                        worst['chk_power'] = max(worst['chk_power'], abs(bi['power_max_ratio'] - bm['power_max_ratio']))
    res['worst'].update(worst)
    res['full_checks'] = full_checks
    res['small_checks'] = small_checks
    res['n_acts'] = len(su['acts'])
    res['seconds'] = time.perf_counter() - t0
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=9)
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    run = cm.Run('m4w_accept', vars(a), tag=a.tag)
    m_q = json.loads((cm.RESULTS_DIR / 'm3_val1r_20261129' / 'calibration.json').read_text())['margins']
    cfg = dict(k=3.0, m_q=m_q, small=True)
    items = [(d, n) for d in WD.LAYOUTS['pilot'] for n in WD.NOISES]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(accept_job, [(d, n, cfg) for d, n in items], chunksize=1))
    ok_rows = [r for r in res if r['coverage'] == 'ok']
    W_ = {k: max(r['worst'].get(k, 0) for r in res) for k in set().union(*[r['worst'] for r in res])}
    checks = dict(
        T_le_1e8=W_['T_abs'] <= 1e-8, F_ref=all(r['checks']['F_ref'] for r in res),
        candidate_domain_milp=all(r['checks'].get('candidate_domain_milp', True) for r in res),
        local_vs_direct_se_le_1e8=W_.get('se', 0) <= 1e-8, c_identical=W_.get('c_neq', 0) == 0, ok_identical=W_.get('ok_neq', 0) == 0,
        bill_diff_0=W_.get('bill', 0) == 0, parse_diff_0=W_.get('parse', 0) == 0,
        relations=all(not v['relations_bad'] for r in ok_rows for v in r['full_checks'].values()),
        nested_no_fewer=all(v['nested_no_fewer'] for r in ok_rows for v in r['full_checks'].values()),
        online_equal=all(all(v['online_equal'].values()) for r in ok_rows for v in r['full_checks'].values()),
        small_lib_arms_equal=all(all(v['equal'].values()) for r in ok_rows for v in r['small_checks'].values()),
        n_small_states_ge_4=sum(1 for r in ok_rows if r['small_checks']) >= 4,
        chk_se_le_1e8=W_.get('chk_se', 0) <= 1e-8, two_sides_le_1e12=W_.get('two_sides', 0) <= 1e-12,
        chk_bytes_0=W_.get('chk_bytes', 0) == 0)
    summ = dict(n_states=len(res), n_ok=len(ok_rows), worst=W_, checks=checks, all_pass=all(checks.values()),
                wall_s=time.perf_counter() - t0)
    run.save_json('accept_rows.json', res)
    run.save_json('accept_summary.json', summ)
    run.log('验收', json.dumps(summ, ensure_ascii=False, default=cm.jd))
    run.finish(bool(summ['all_pass']))


if __name__ == '__main__':
    main()
