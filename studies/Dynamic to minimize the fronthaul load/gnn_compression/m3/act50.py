"""M3-03 规模格激活（M3-A50）：B 个 PRB、PRG = 2 的 D05 公共 T、greedy_back 状态级最少激活与覆盖分类。

与 M2-02（reeval_d05.layout_job）的差别只在打分方式：greedy_back 的 PRG 打分按需计算（methods2.PRGScorer 不带整表），
D05 参考只在整 RU 掩码域求（与 M2-02 相同的定义）；完整天线域（64,839 个掩码）只在 greedy_back 未找到且 ZF 整 RU 参考未达 T 时计算。
覆盖类别：
  greedy    greedy_back 构造出达标解；
  ru_ref    greedy_back 未找到、ZF 整 RU 参考已达 T：回退到 RU 参考掩码；
  exact     未找到、ZF 整 RU 参考未达 T、完整天线域上界 ≥ B·T：完整表上 DP 的精确解；
  infeasible 完整天线域上界 < B·T（ZF 精确不可行）。
--check4：同一代码取 B = 4，与 M2-02 冻结表逐状态比较 T 与 greedy_back 掩码。
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import common3 as cm

sys.path.insert(0, str(cm.STUDY_DIR / 'm2'))
import env2  # noqa: E402
import methods2 as mt  # noqa: E402
import run_exact2 as RE  # noqa: E402
import zf2  # noqa: E402

M, K, U, PRG = 16, 4, 4, 2
KAPPA = 0.98
TOL = 1e-9
NOISES = (-90, -70, -50)


def keys_of(masks):
    return [int(x) for x in zf2.masks_to_keys(np.asarray(masks, bool))]


def layout_job(args):
    d, B, noises = args
    cm.single_thread()
    t0 = time.perf_counter()
    D = env2.drop(d, M, K, U, B, 0.0)
    groups = env2.prgs(B, PRG)
    ru_masks = mt.ru_level_masks(M, K, U)
    sig = [env2.noise_mw(n) for n in noises]
    zf_ru, mrt_ru = [], []
    for g in groups:
        e, t, ok, _ = zf2.eval_masks(D['Hh'][g], D['H'][g], ru_masks, env2.P_MAX, sig, 'zf', K)
        zf_ru.append((e, t))
        e_m, t_m, ok_m, _ = zf2.eval_masks(D['Hh'][g], D['H'][g], ru_masks, env2.P_MAX, sig, 'mrt', K)
        mrt_ru.append((e_m, t_m, ok_m))
    mrt_legal = all(bool(np.any(m[2])) for m in mrt_ru)
    t_ref = time.perf_counter() - t0
    out = dict(d=d, B=B, mrt_legal=mrt_legal, states=[])
    for k, nd in enumerate(noises):
        ts = time.perf_counter()
        ref_zf, ref_zf_true, ref_masks = 0.0, 0.0, []
        for gi, g in enumerate(groups):
            e = zf_ru[gi][0][k]
            j = int(np.argmax(e))
            ref_zf += float(e[j])
            ref_zf_true += float(zf_ru[gi][1][k][j])
            ref_masks.append(ru_masks[j])
        ref_mrt = ref_mrt_true = None
        if mrt_legal:
            ref_mrt = ref_mrt_true = 0.0
            for gi in range(len(groups)):
                e = mrt_ru[gi][0][k]
                j = int(np.argmax(e))
                ref_mrt += float(e[j])
                ref_mrt_true += float(mrt_ru[gi][1][k][j])
        F_ref = 'mrt' if (mrt_legal and ref_mrt > ref_zf) else 'zf'
        target = KAPPA * (ref_mrt if F_ref == 'mrt' else ref_zf)
        ru_ok = bool(ref_zf >= target - TOL)
        opts, n_eval = [], 0
        for gi, g in enumerate(groups):
            sc = mt.PRGScorer(D['Hh'][g], D['H'][g], env2.P_MAX, sig[k], 'zf', K)
            opts.append(mt.options_from(sc, mt.greedy_back(sc, M, U), len(g)))
            n_eval += sc.evals
        cost, tags = mt.solve_state(opts, target)
        st = dict(d=d, noise=nd, B=B, T=target / B, F_ref=F_ref, mrt_legal=mrt_legal, se_ref_zf=ref_zf / B,
                  se_ref_mrt=None if ref_mrt is None else ref_mrt / B,
                  ref_d05_true=(ref_mrt_true if F_ref == 'mrt' else ref_zf_true) / B, zf_ru_reaches_T=ru_ok,
                  greedy_found=cost is not None, greedy_evals=n_eval)
        if cost is not None:
            chosen = [opts[gi][t] for gi, t in enumerate(tags)]
            st.update(category='greedy', masks=keys_of([o[2] for o in chosen]), ant_per_prb=cost / B,
                      se_est=sum(o[1] for o in chosen) / B)
        elif ru_ok:
            st.update(category='ru_ref', masks=keys_of(ref_masks),
                      ant_per_prb=sum(len(g) * m.sum() for g, m in zip(groups, ref_masks)) / B, se_est=ref_zf / B)
        else:
            masks, _, _ = RE.mask_table(M, U)
            sizes = masks.sum(1)
            ub, ex_opts = 0.0, []
            for g in groups:
                e, _, _, _ = zf2.eval_masks(D['Hh'][g], D['H'][g], masks, env2.P_MAX, [sig[k]], 'zf', K)
                ub += float(np.max(e[0]))
                best, arg = zf2.best_per_size(e, sizes, M)
                ex_opts.append([(len(g) * m, float(best[0, m]), masks[arg[0, m]]) for m in range(M + 1) if arg[0, m] >= 0])
            st['ub_full_domain'] = ub / B
            if ub < target - TOL:
                st.update(category='infeasible', masks=None)
            else:
                c2, t2 = mt.solve_state(ex_opts, target)
                chosen = [ex_opts[gi][t] for gi, t in enumerate(t2)]
                st.update(category='exact', masks=keys_of([o[2] for o in chosen]), ant_per_prb=c2 / B,
                          se_est=sum(o[1] for o in chosen) / B)
        st['seconds'] = time.perf_counter() - ts + t_ref / len(noises)
        out['states'].append(st)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=50)
    ap.add_argument('--which', choices=('test', 'val', 'check4'), required=True)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--first', type=int, default=None)
    ap.add_argument('--last', type=int, default=None)
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    run = cm.Run('m3_act50' if a.which != 'check4' else 'm3_act4chk', vars(a), tag=a.tag)
    if a.which == 'val':
        lays = sorted(int(x) for x in np.random.default_rng(4).choice(np.arange(300, 500), size=100, replace=False))
    else:
        lays = list(range(500, 700))
    if a.first is not None:
        lays = [x for x in lays if a.first <= x <= (a.last if a.last is not None else 10 ** 9)]
    B = 4 if a.which == 'check4' else a.B
    t0 = time.perf_counter()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(layout_job, [(d, B, NOISES) for d in lays], chunksize=1))
    states = [s for r in res for s in r['states']]
    cats = {}
    for s in states:
        cats.setdefault(s['category'], 0)
        cats[s['category']] += 1
    summ = dict(n_layouts=len(lays), n_states=len(states), categories=cats,
                mrt_legal_layouts=sum(r['mrt_legal'] for r in res),
                t_up_states=sum(1 for s in states if s['F_ref'] == 'mrt'),
                seconds_p50=float(np.percentile([s['seconds'] for s in states], 50)),
                seconds_p95=float(np.percentile([s['seconds'] for s in states], 95)),
                wall_s=time.perf_counter() - t0)
    if a.which == 'check4':
        import exp3 as E
        fz = {(x['layout'], x['noise_dbm']): x for x in E.load_frozen()['states']}
        mT = mM = n = 0
        bad = []
        for s in states:
            f = fz[(s['d'], s['noise'])]
            n += 1
            if abs(s['T'] - f['T']) > 1e-12 * max(1.0, abs(f['T'])):
                mT += 1
                bad.append(('T', s['d'], s['noise'], s['T'], f['T']))
            fg = f['greedy_back']
            if fg['found'] != s['greedy_found'] or (fg['found'] and list(fg['masks']) != list(s['masks'])):
                mM += 1
                bad.append(('mask', s['d'], s['noise']))
        summ.update(check4=dict(n=n, T_mismatch=mT, greedy_mismatch=mM, examples=bad[:10]))
        ok = mT == 0 and mM == 0
    else:
        ok = True
    run.save_json('act50.json', dict(states=states, layouts=lays, B=B, noises=list(NOISES)))
    run.save_json('act50_summary.json', summ)
    run.log('完成', summ)
    run.finish(ok)


if __name__ == '__main__':
    main()
