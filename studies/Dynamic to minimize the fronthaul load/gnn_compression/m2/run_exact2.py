"""M2-E1：小尺度（M = 16）精确最少天线、公共参考与强基线；主单元同时产出训练标签。

每个 (格, 布局)：Ĥ 与 H 由 env2.drop 生成；每个 PRG 对全部 |S| ≥ U 掩码（64,839 个）建表（估计侧与真实侧，5 个噪声档）。
  公共目标 T = 0.98 · Σ_g max_{整 RU 合法掩码} v̂_g / B（固定 F、估计侧、理想前传；D05）。
  方法（同一 T、同一 DP、同一估计侧打分）：exact（天线级各成本最大值，精确）、ru_level、all_on、ru_count（完整计数搜索）、
  greedy_back、rank_power、rank_q（与 GNN 同预算的前缀 + 替换）；oracle_true（用真实 H 事后选择，不可达诊断，不进入策略）。
  每个方法记录：是否在候选中找到达标解、天线数/PRB、估计与真实 SE、真实达标、相对参考保持率、预算（不同掩码打分数），
  找不到时回退到整 RU 参考激活（另记）。参考激活（各 PRG 的整 RU 最大值掩码）的真实达标与真/估比另报。
主单元（K = 4、U = 4、B = 4、PRG = 2、ε = 0）的训练/验证布局另存标签：y_j = 各尺寸 m 的估计最优掩码中含天线 j 的比例。
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import common2 as cm
import env2
import methods2 as mt
import zf2

NOISES = (-90, -80, -70, -60, -50)
KAPPA = 0.98
TEST = list(env2.SPLITS['test'])
TRAIN = list(env2.SPLITS['train']) + list(env2.SPLITS['train_extra'])
VAL = list(env2.SPLITS['val'])
BASE = dict(M=16, K=4, U=4, B=4, P=2, eps=0.0, F='zf')
CELLS = {
    'main': dict(BASE),
    'prg1': dict(BASE, P=1), 'prg4': dict(BASE, P=4),
    'eps01': dict(BASE, eps=0.01), 'eps10': dict(BASE, eps=0.1),
    'k1': dict(BASE, K=1), 'k2': dict(BASE, K=2), 'k8': dict(BASE, K=8),
    'u6': dict(BASE, U=6), 'u8': dict(BASE, U=8),
    'mrt_k1': dict(BASE, K=1, F='mrt'), 'mrt_k2': dict(BASE, K=2, F='mrt'), 'mrt_k4': dict(BASE, F='mrt'),
    'mrt_k8': dict(BASE, K=8, F='mrt'),
}
METHODS = ('exact', 'ru_level', 'all_on', 'ru_count', 'greedy_back', 'rank_power', 'rank_q', 'oracle_true')
_MASKS = {}


def mask_table(M, U):
    if (M, U) not in _MASKS:
        masks, keys = zf2.all_masks(M, U)
        row = -np.ones(1 << M, np.int64)
        row[keys] = np.arange(len(keys))
        _MASKS[(M, U)] = (masks, keys, row)
    return _MASKS[(M, U)]


def job(args):
    cell, d = args
    cm.single_thread()
    c = CELLS[cell]
    M, K, U, B, P, eps, F = c['M'], c['K'], c['U'], c['B'], c['P'], c['eps'], c['F']
    D = env2.drop(d, M, K, U, B, eps)
    groups = env2.prgs(B, P)
    masks, keys, row = mask_table(M, U)
    sizes = masks.sum(1)
    ru = zf2.is_ru_level(masks, K)
    sig = [env2.noise_mw(n) for n in NOISES]
    tabs, power_viol = [], 0
    for g in groups:
        est, tru, ok, pw = zf2.eval_masks(D['Hh'][g], D['H'][g], masks, env2.P_MAX, sig, F, K)
        power_viol += int(np.sum(np.where(ok[:, None], pw, 0) > env2.P_MAX * (1 + 1e-9)))
        tabs.append((est, tru, ok))
    out = dict(cell=cell, d=d, power_viol=power_viol, coverage=[bool(np.any(t[2][ru])) for t in tabs], res={},
               labels=None, exact_best=None)
    labels = np.zeros((len(groups), len(NOISES), M))
    exact_best = np.full((len(groups), len(NOISES), M + 1), -np.inf)
    for k, nd in enumerate(NOISES):
        R = {}
        ref_masks, ref_est, ref_tru, opts = [], 0.0, 0.0, {m: [] for m in METHODS}
        feasible_ref = True
        for gi, g in enumerate(groups):
            est, tru, ok = tabs[gi][0][k], tabs[gi][1][k], tabs[gi][2]
            n_g = len(g)
            e_ru = np.where(ru, est, -np.inf)
            if not np.any(np.isfinite(e_ru)):
                feasible_ref = False
                continue
            j_ref = int(np.argmax(e_ru))
            ref_masks.append(masks[j_ref])
            ref_est += est[j_ref]
            ref_tru += tru[j_ref]
            best, arg = zf2.best_per_size(est[None], sizes, M)
            exact_best[gi, k] = best[0]
            tbest, _ = zf2.best_per_size(tru[None], sizes, M)
            opts['exact'].append([(n_g * m, best[0, m], masks[arg[0, m]]) for m in range(M + 1) if arg[0, m] >= 0])
            rb, ra = zf2.best_per_size(e_ru[None], sizes, M)
            opts['ru_level'].append([(n_g * m, rb[0, m], masks[ra[0, m]]) for m in range(M + 1) if ra[0, m] >= 0])
            opts['oracle_true'].append([(n_g * m, tbest[0, m], None) for m in range(M + 1) if np.isfinite(tbest[0, m])])
            vals = [arg[0, m] for m in range(U, M + 1) if arg[0, m] >= 0]
            labels[gi, k] = masks[vals].mean(0) if vals else 0.0
            sc = {name: mt.PRGScorer(D['Hh'][g], D['H'][g], env2.P_MAX, sig[k], F, K, table=(row, est, tru))
                  for name in ('all_on', 'ru_count', 'greedy_back', 'rank_power', 'rank_q')}
            opts['all_on'].append(mt.options_from(sc['all_on'], mt.all_on(M), n_g))
            opts['ru_count'].append(mt.options_from(sc['ru_count'], mt.ru_count_full(D['Hh'][g], K, U), n_g))
            opts['greedy_back'].append(mt.options_from(sc['greedy_back'], mt.greedy_back(sc['greedy_back'], M, U), n_g))
            opts['rank_power'].append(mt.options_from(sc['rank_power'], mt.prefix_swap(mt.score_power(D['Hh'][g]), U, M), n_g))
            opts['rank_q'].append(mt.options_from(sc['rank_q'], mt.prefix_swap(mt.score_q(D['Hh'][g], env2.P_MAX), U, M), n_g))
            for name in sc:
                R.setdefault(f'evals_{name}', 0)
                R[f'evals_{name}'] += sc[name].evals
        R['evals_exact'] = len(masks) * len(groups)
        if not feasible_ref:
            out['res'][nd] = dict(feasible_ref=False)
            continue
        target = KAPPA * ref_est                                   # Σ_b 目标 = B·T
        T = target / B
        R.update(feasible_ref=True, T=T, se_max_ru=ref_est / B, ref_true=ref_tru / B,
                 ref_true_attain=bool(ref_tru >= target - 1e-9))
        for name in METHODS:
            cost, tags = mt.solve_state(opts[name], target)
            if cost is None:
                R[name] = dict(found=False)
                continue
            chosen = [opts[name][gi][t] for gi, t in enumerate(tags)]
            if name == 'oracle_true':
                R[name] = dict(found=True, ant_per_prb=cost / B, true=sum(o[1] for o in chosen) / B)
                continue
            est_tot = sum(o[1] for o in chosen)
            tru_tot = 0.0
            for gi, (o, g) in enumerate(zip(chosen, groups)):
                r_ = row[int(zf2.masks_to_keys(o[2][None])[0])]
                tru_tot += tabs[gi][1][k][r_]
            R[name] = dict(found=True, ant_per_prb=cost / B, est=est_tot / B, true=tru_tot / B,
                           attain_true=bool(tru_tot >= target - 1e-9), retention=tru_tot / ref_tru if ref_tru > 0 else np.nan,
                           ratio=tru_tot / est_tot if est_tot > 0 else np.nan,
                           masks=[zf2.masks_to_keys(o[2][None])[0] for o in chosen])
        R['ref_ant_per_prb'] = float(sum(len(g) * m.sum() for g, m in zip(groups, ref_masks)) / B)
        out['res'][nd] = R
    if cell == 'main':
        out['labels'] = labels
        out['exact_best'] = exact_best
    return out


def main():
    cm.single_thread()
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--tag', default=None)
    ap.add_argument('--cells', default=','.join(CELLS))
    a = ap.parse_args()
    cells = a.cells.split(',')
    run = cm.Run('m2_exact', dict(cells={k: CELLS[k] for k in cells}, noises=NOISES, kappa=KAPPA, train=[0, 299],
                                  train_extra=[10000, 10699], val=[300, 499], test=[500, 699], methods=METHODS), tag=a.tag)
    jobs = [('main', d) for d in TRAIN + VAL + TEST] if 'main' in cells else []
    jobs += [(c_, d) for c_ in cells if c_ != 'main' for d in TEST]
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(job, jobs, chunksize=2)):
            rows.append(r)
            if (i + 1) % 500 == 0:
                run.log(f'{i + 1}/{len(jobs)}')
    # 标签与原始结果
    main_rows = {r['d']: r for r in rows if r['cell'] == 'main'}
    if main_rows:
        L = sorted(main_rows)
        np.savez_compressed(run.dir / 'labels_main.npz', layouts=np.array(L),
                            labels=np.stack([main_rows[d]['labels'] for d in L]),
                            exact_best=np.stack([main_rows[d]['exact_best'] for d in L]), noises=np.array(NOISES))
    slim = [dict(cell=r['cell'], d=r['d'], power_viol=r['power_viol'], coverage=r['coverage'], res=r['res']) for r in rows]
    run.save_json('rows.json', slim)
    run.log('power violations', sum(r['power_viol'] for r in rows))
    run.finish(True)


if __name__ == '__main__':
    main()
