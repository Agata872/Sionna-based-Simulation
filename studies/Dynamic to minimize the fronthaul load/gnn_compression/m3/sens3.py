"""M3-T3：预定敏感性单元的固定样本估时（PRG = 4 的 4 PRB、NMSE 0.01/0.1、Qm = 2/8），只计时不出结论。

固定样本：测试布局 500、501 的 −70 dBm（两个状态）。每个单元：
  激活（同 act50 的 D05 + greedy_back + 状态级 DP，改 PRG / ε）与一个状态的完整对照（静态 BFP9、每状态一组、逐 PRB、三者的盲测），
  两个切分。由单状态 CPU 秒外推到 600 个测试状态与 300 个验证状态的校准（校准按 M3-V50 每状态耗时与本单元测试耗时之比估计）。
"""

import argparse
import json
import sys
import time

import numpy as np

import cand3 as C
import common3 as cm
import exp3 as E
import exp50 as X

sys.path.insert(0, str(cm.STUDY_DIR / 'm2'))
import env2  # noqa: E402
import methods2 as mt  # noqa: E402
import zf2  # noqa: E402

M, K, U = 16, 4, 4


def activate(d, noise, B, prg, eps):
    D = env2.drop(d, M, K, U, B, eps)
    groups = env2.prgs(B, prg)
    ru = mt.ru_level_masks(M, K, U)
    s2 = env2.noise_mw(noise)
    ref, ref_masks = 0.0, []
    for g in groups:
        e, _, _, _ = zf2.eval_masks(D['Hh'][g], D['H'][g], ru, env2.P_MAX, [s2], 'zf', K)
        j = int(np.argmax(e[0]))
        ref += float(e[0][j])
        ref_masks.append(ru[j])
    target = 0.98 * ref
    opts = []
    for g in groups:
        sc = mt.PRGScorer(D['Hh'][g], D['H'][g], env2.P_MAX, s2, 'zf', K)
        opts.append(mt.options_from(sc, mt.greedy_back(sc, M, U), len(g)))
    cost, tags = mt.solve_state(opts, target)
    masks = [opts[gi][t][2] for gi, t in enumerate(tags)] if cost is not None else ref_masks
    return D, masks, target / B


def time_case(d, noise, B, prg, eps, qm):
    t0 = time.perf_counter()
    D, masks, T = activate(d, noise, B, prg, eps)
    t_act = time.perf_counter() - t0
    st = C.State(d, noise, masks, T, B=B, prg=prg, eps=eps, qm=qm, D=D)
    cal = json.loads((cm.RESULTS_DIR / 'm3_val1r_20261129' / 'calibration.json').read_text())
    out = dict(t_act=t_act)
    for split in ('7-1', '7-2x'):
        t1 = time.perf_counter()
        sc = E.Score(st, split, dict(cal['margins'][split]), cal['se_margins'][split])
        led = E.Ledger(st, split, E.P0)
        E.fixed_eval(sc, E.Ledger(st, split, E.P0, static=True), [('bfp', 9)] * B, None if split == '7-1' else [('bfp', 9)] * st.n_prg)
        uni, _ = X.uniform_opt(sc, led, T)
        per, info = X.per_prb(sc, led, T, uni, 600.0)
        t_dec = time.perf_counter() - t1
        t2 = time.perf_counter()
        for sol in (uni, per):
            if sol is not None:
                E.blind(sc, sol, T)
        out[split] = dict(t_decision=t_dec, t_blind=time.perf_counter() - t2, t_cand=info['t_cand'], n_cand=info['n_cand'])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    run = cm.Run('m3_senstime', vars(a), tag=a.tag)
    cases = {'prg4': dict(B=4, prg=4, eps=0.0, qm=6), 'nmse0.01': dict(B=4, prg=2, eps=0.01, qm=6),
             'nmse0.1': dict(B=4, prg=2, eps=0.1, qm=6), 'qm2': dict(B=4, prg=2, eps=0.0, qm=2),
             'qm8': dict(B=4, prg=2, eps=0.0, qm=8), 'main_ref': dict(B=4, prg=2, eps=0.0, qm=6)}
    res = {}
    cm.single_thread()
    for name, c in cases.items():
        r = []
        for d in (500, 501):
            r.append(time_case(d, -70, **c))
        per_state = float(np.mean([x['t_act'] + x['7-1']['t_decision'] + x['7-1']['t_blind'] + x['7-2x']['t_decision'] + x['7-2x']['t_blind']
                                   for x in r]))
        res[name] = dict(case=c, runs=r, cpu_s_per_state=per_state,
                         est_test_cpu_h=per_state * 600 / 3600, est_test_wall_min_16=per_state * 600 / 16 / 60)
        run.log(name, round(per_state, 1), 's/状态')
    run.save_json('senstime.json', res)
    run.finish(True)


if __name__ == '__main__':
    main()
