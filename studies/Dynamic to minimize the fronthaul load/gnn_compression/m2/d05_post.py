"""M2-02 只读后处理（读 results/m2_d05_reeval_20261129/full/rows.json，不改原运行记录）。

1) MILP 容差反例复原：全量 8,832 次 DP 核对中唯一的 MILP 不一致（布局 564、−50 dBm、D05 目标、rank_power）。
   用与 full 相同的调用路径（run_exact2 的整表 + methods2 的 prefix_swap 与 options_from）重建该状态的 rank_power 选项，
   求 DP、暴力组合、zf2.milp_min_cost（原量纲约束 Σv ≥ BT − 1e-9）与按门限归一化的 MILP（Σ v/(BT) ≥ 1 − 1e-9/(BT)），
   给出 MILP 所选成本下的最大可加 SE 与门限之差，并在原量纲复核 DP 解达标。
2) 以共同参考为分母的真侧保持率（只作诊断，plan §2.2）：比较集（D05 下 ZF 精确可行）上，
   各方法真实 SE / ref_d05_true（D05 参考激活 F_ref 的真实 SE），找到的状态先在布局内平均，再按布局 bootstrap。
"""

import itertools
import json

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

import common2 as cm
import env2
import methods2 as mt
import run_exact2 as RE
import summarize2 as SM
import zf2
from reeval_d05 import C, OUT, PhaseRun, SEEDS

CASE = dict(d=564, noise=-50, target='d05', method='rank_power')


def milp_normalized(options, target):
    flat = [(g, c, v) for g, opts in enumerate(options) for c, v, _ in opts if np.isfinite(v)]
    cost = np.array([c for _, c, _ in flat], float)
    val = np.array([v for _, _, v in flat]) / target
    A = np.zeros((len(options), len(flat)))
    for i, (g, _, _) in enumerate(flat):
        A[g, i] = 1
    r = milp(cost, constraints=[LinearConstraint(A, 1, 1), LinearConstraint(val[None], 1 - 1e-9 / target, np.inf)],
             integrality=np.ones(len(flat)), bounds=Bounds(0, 1))
    return None if r.x is None else int(round(r.fun))


def milp_case(rows):
    rec = next(r for r in rows if r['d'] == CASE['d'] and r['noise'] == CASE['noise'])
    M, K, U, B, P = C['M'], C['K'], C['U'], C['B'], C['P']
    D = env2.drop(CASE['d'], M, K, U, B, C['eps'])
    groups = env2.prgs(B, P)
    masks, keys, row = RE.mask_table(M, U)
    s2 = env2.noise_mw(CASE['noise'])
    opts = []
    for g in groups:
        est, tru, _, _ = zf2.eval_masks(D['Hh'][g], D['H'][g], masks, env2.P_MAX, [s2], 'zf', K)
        sc = mt.PRGScorer(D['Hh'][g], D['H'][g], env2.P_MAX, s2, 'zf', K, table=(row, est[0], tru[0]))
        opts.append(mt.options_from(sc, mt.prefix_swap(mt.score_power(D['Hh'][g]), U, M), len(g)))
    target = rec['T'] * B
    c_dp, tags = mt.solve_state(opts, target)
    c_brute = zf2.brute_min_cost(opts, target)
    c_milp = zf2.milp_min_cost(opts, target)
    c_norm = milp_normalized(opts, target)
    best_at = {}
    for combo in itertools.product(*opts):
        c = sum(o[0] for o in combo)
        best_at[c] = max(best_at.get(c, -np.inf), sum(o[1] for o in combo))
    chosen = [opts[gi][t] for gi, t in enumerate(tags)]
    v_dp = sum(o[1] for o in chosen)
    return dict(case=CASE, T=rec['T'], target_sum=target, options=[[(c, float(v)) for c, v, _ in ol] for ol in opts],
                cost_dp=c_dp, cost_brute=c_brute, cost_milp=c_milp, cost_milp_normalized=c_norm,
                best_sum_at_milp_cost=float(best_at[c_milp]) if c_milp in best_at else None,
                gap_at_milp_cost=float(target - best_at[c_milp]) if c_milp in best_at else None,
                dp_value_sum=float(v_dp), dp_margin=float(v_dp - target), dp_reaches=bool(v_dp >= target - 1e-9),
                rows_rank_power=rec['d05']['rank_power'])


def retention_d05(rows):
    B = C['B']
    out = {}
    for gname, ns in SM.GROUPS.items():
        S = [r for r in rows if str(r['noise']) in ns and r['exact_feasible']]
        if not S:
            continue
        G = {}
        for m in ('exact', 'greedy_back', 'ru_count', 'gnn', 'nomp', 'all_on', 'ru_level', 'rank_power', 'rank_q'):
            per, vals = {}, []
            for r in S:
                xs = [r['d05'][f'{m}_s{q}'] for q in SEEDS] if m in ('gnn', 'nomp') else [r['d05'][m]]
                for x in xs:
                    if not x.get('found'):
                        continue
                    t = x['true'] / B if m in ('gnn', 'nomp') else x['true']
                    per.setdefault(r['d'], []).append(t / r['ref_d05_true'])
                    vals.append(t / r['ref_d05_true'])
            G[m] = dict(SM.bt(per), min=float(np.min(vals)) if vals else None, n_solutions=len(vals))
        G['ref_zf_over_ref_d05'] = dict(SM.bt({r['d']: [r['ref_zf']['true'] / r['ref_d05_true']] for r in S}),
                                        min=float(np.min([r['ref_zf']['true'] / r['ref_d05_true'] for r in S])))
        out[gname] = G
    return out


def main():
    cm.single_thread()
    rows = json.loads((OUT / 'full' / 'rows.json').read_text())
    run = PhaseRun('post', dict(rows=str(OUT / 'full' / 'rows.json'), milp_case=CASE))
    mc = milp_case(rows)
    run.log('MILP 反例', json.dumps({k: v for k, v in mc.items() if k != 'options'}, ensure_ascii=False, default=float))
    ret = retention_d05(rows)
    for g in ('train_noises', 'held_noises'):
        run.log('共同参考分母的保持率', g, {m: (round(v['mean'], 4), round(v['lo'], 4), round(v['hi'], 4), v.get('min'))
                                      for m, v in ret[g].items()})
    run.save_json('post.json', dict(milp_case=mc, retention_d05=ret))
    ok = mc['cost_dp'] == mc['cost_brute'] == mc['cost_milp_normalized'] and mc['dp_reaches']
    run.log('ok', ok)
    run.finish(ok)


if __name__ == '__main__':
    main()
