"""M2-E3：GNN、无消息传递对照与同预算排序的评估（小尺度各格对 M2-E1 精确解；规模格对强基线），以及计时。

小尺度格（测试布局 500–699，M2-E1 已给 T、精确与强基线）：main、prg1、prg4、eps01、eps10、k1、k2、k8、u6、u8。
  GNN/无 MP（3 个种子）只在主单元训练，其余为零样本；解码 = 前缀加替换候选 + 共同估计侧打分 + 状态级 DP。
规模格（无精确解；T 由整 RU 全枚举精确给出，N ≤ 16）：
  n32（M = 32，K = 4，U = 4）、n64（M = 64，K = 4，U = 4），噪声 5 档；combo（M = 64，K = 8，U = 6，噪声 −80/−60）。
  方法：all_on、ru_level（整 RU 精确，参考）、ru_beam（宽 16）、greedy_back、rank_power、rank_q、GNN、无 MP。
计时：单线程，一次一个网络状态（状态内 PRG 依次处理，可向量化的打分均已批量），含特征、网络、候选打分与 DP；另测单个 PRG。
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import common2 as cm
import env2
import methods2 as mt
import zf2

NOISES = (-90, -80, -70, -60, -50)
SEEDS = (17, 37, 71)
SMALL = {'main': dict(M=16, K=4, U=4, B=4, P=2, eps=0.0), 'prg1': dict(M=16, K=4, U=4, B=4, P=1, eps=0.0),
         'prg4': dict(M=16, K=4, U=4, B=4, P=4, eps=0.0), 'eps01': dict(M=16, K=4, U=4, B=4, P=2, eps=0.01),
         'eps10': dict(M=16, K=4, U=4, B=4, P=2, eps=0.1), 'k1': dict(M=16, K=1, U=4, B=4, P=2, eps=0.0),
         'k2': dict(M=16, K=2, U=4, B=4, P=2, eps=0.0), 'k8': dict(M=16, K=8, U=4, B=4, P=2, eps=0.0),
         'u6': dict(M=16, K=4, U=6, B=4, P=2, eps=0.0), 'u8': dict(M=16, K=4, U=8, B=4, P=2, eps=0.0)}
SCALE = {'n32': dict(M=32, K=4, U=4, B=4, P=2, eps=0.0, noises=NOISES),
         'n64': dict(M=64, K=4, U=4, B=4, P=2, eps=0.0, noises=NOISES),
         'combo': dict(M=64, K=8, U=6, B=4, P=2, eps=0.0, noises=(-80, -60))}
_MODELS = {}


def models(model_dir):
    import torch
    import gnn2 as G
    if model_dir not in _MODELS:
        torch.set_num_threads(1)
        ms = {}
        for arch in ('gnn', 'nomp'):
            for s in SEEDS:
                ck = torch.load(Path(model_dir) / f'{arch}_s{s}' / 'model.pt', weights_only=False)
                m = G.BiGNN2(ck['d'], ck['rounds'], ck['mix'])
                m.load_state_dict(ck['state'])
                ms[(arch, s)] = m.eval()
        _MODELS[model_dir] = ms
    return _MODELS[model_dir]


def learned(ms, Dd, groups, c, s2, target):
    import gnn2 as G
    out = {}
    for (arch, s), m in ms.items():
        r = G.decode_state(m, Dd['Hh'], Dd['H'], groups, c['K'], c['U'], env2.P_MAX, s2, target)
        out[f'{arch}_s{s}'] = r
    return out


def small_job(args):
    cell, d, model_dir, targets = args
    cm.single_thread()
    c = SMALL[cell]
    ms = models(model_dir)
    Dd = env2.drop(d, c['M'], c['K'], c['U'], c['B'], c['eps'])
    groups = env2.prgs(c['B'], c['P'])
    res = {}
    for nd, tgt in targets.items():
        if tgt is None:
            continue
        res[nd] = learned(ms, Dd, groups, c, env2.noise_mw(nd), tgt)
    return cell, d, res


def run_methods(Dd, groups, c, s2, target, ru_tabs):
    """规模格的非学习方法：返回各方法的 dict(found, cost, est, true, evals)。
    ru_tabs：每个 PRG 的 (整 RU 掩码, 估计值, 真实值)，ru_level 直接用它（与求 T 的枚举相同，不重算）。"""
    M, K, U = c['M'], c['K'], c['U']
    out = {}
    opts, tru_l = [], []
    for (rm, e, t), g in zip(ru_tabs, groups):
        best, arg = zf2.best_per_size(e[None], rm.sum(1), M)
        opts.append([(len(g) * m, best[0, m], rm[arg[0, m]]) for m in range(M + 1) if arg[0, m] >= 0])
        tru_l.append({int(zf2.masks_to_keys(rm[arg[0, m]][None])[0]): t[arg[0, m]] for m in range(M + 1) if arg[0, m] >= 0})
    cost, tags = mt.solve_state(opts, target)
    if cost is None:
        out['ru_level'] = dict(found=False, evals=sum(len(x[0]) for x in ru_tabs))
    else:
        ch = [opts[gi][t] for gi, t in enumerate(tags)]
        out['ru_level'] = dict(found=True, cost=cost, est=sum(o[1] for o in ch), evals=sum(len(x[0]) for x in ru_tabs),
                               true=sum(tru_l[gi][int(zf2.masks_to_keys(o[2][None])[0])] for gi, o in enumerate(ch)),
                               masks=[np.flatnonzero(o[2]).tolist() for o in ch])
    gens = {
        'all_on': lambda sc, g: mt.all_on(M),
        'ru_beam': lambda sc, g: mt.ru_beam(sc, Dd['Hh'][g], K, U, 16),
        'greedy_back': lambda sc, g: mt.greedy_back(sc, M, U),
        'rank_power': lambda sc, g: mt.prefix_swap(mt.score_power(Dd['Hh'][g]), U, M),
        'rank_q': lambda sc, g: mt.prefix_swap(mt.score_q(Dd['Hh'][g], env2.P_MAX), U, M),
    }
    for name, gen in gens.items():
        opts, scs, evals = [], [], 0
        for g in groups:
            sc = mt.PRGScorer(Dd['Hh'][g], Dd['H'][g], env2.P_MAX, s2)
            opts.append(mt.options_from(sc, gen(sc, g), len(g)))
            evals += sc.evals
            scs.append(sc)
        cost, tags = mt.solve_state(opts, target)
        if cost is None:
            out[name] = dict(found=False, evals=evals)
            continue
        ch = [opts[gi][t] for gi, t in enumerate(tags)]
        out[name] = dict(found=True, cost=cost, est=sum(o[1] for o in ch),
                         true=sum(float(scs[gi].true(o[2][None])[0]) for gi, o in enumerate(ch)), evals=evals,
                         masks=[np.flatnonzero(o[2]).tolist() for o in ch])        # 逐 PRG 的激活天线下标，供抽查
    return out


def scale_job(args):
    cell, d, model_dir = args
    cm.single_thread()
    c = SCALE[cell]
    ms = models(model_dir)
    Dd = env2.drop(d, c['M'], c['K'], c['U'], c['B'], c['eps'])
    groups = env2.prgs(c['B'], c['P'])
    ru = mt.ru_level_masks(c['M'], c['K'], c['U'])
    sig = [env2.noise_mw(n) for n in c['noises']]
    ref = np.zeros(len(sig))
    ref_true = np.zeros(len(sig))
    tabs = []
    for g in groups:
        est, tru, _, _ = zf2.eval_masks(Dd['Hh'][g], Dd['H'][g], ru, env2.P_MAX, sig)
        j = np.argmax(est, axis=1)
        ref += est[np.arange(len(sig)), j]
        ref_true += tru[np.arange(len(sig)), j]
        tabs.append((est, tru))
    res = {}
    for k, nd in enumerate(c['noises']):
        target = 0.98 * ref[k]
        R = dict(T=target / c['B'], se_max_ru=ref[k] / c['B'], ref_true=ref_true[k] / c['B'])
        R.update(run_methods(Dd, groups, c, sig[k], target, [(ru, e[k], t[k]) for e, t in tabs]))
        R.update(learned(ms, Dd, groups, c, sig[k], target))
        res[nd] = R
    return cell, d, res


def timing_job(args):
    cell, model_dir, n_states = args
    cm.single_thread()
    import torch
    import gnn2 as G
    torch.set_num_threads(1)
    ms = models(model_dir)
    c = dict(SMALL.get(cell, {}), **SCALE.get(cell, {}))
    nd = -70 if cell != 'combo' else -60
    s2 = env2.noise_mw(nd)
    T = {}

    def tm(key, f):
        f()
        t = time.perf_counter()
        f()
        T.setdefault(key, []).append((time.perf_counter() - t) * 1e3)

    for d in list(env2.SPLITS['test'])[:n_states]:
        Dd = env2.drop(d, c['M'], c['K'], c['U'], c['B'], c['eps'])
        groups = env2.prgs(c['B'], c['P'])
        ru = mt.ru_level_masks(c['M'], c['K'], c['U'])
        ref = sum(zf2.eval_masks(Dd['Hh'][g], Dd['H'][g], ru, env2.P_MAX, [s2])[0].max() for g in groups)
        tgt = 0.98 * ref
        for arch in ('gnn', 'nomp'):
            tm(f'{arch}_state', lambda: G.decode_state(ms[(arch, 17)], Dd['Hh'], Dd['H'], groups, c['K'], c['U'],
                                                       env2.P_MAX, s2, tgt))
            tm(f'{arch}_one_prg', lambda: G.decode_state(ms[(arch, 17)], Dd['Hh'], Dd['H'], groups[:1], c['K'], c['U'],
                                                         env2.P_MAX, s2, tgt / len(groups)))
        names = ['rank_q', 'greedy_back'] + (['ru_level', 'ru_count'] if c['M'] == 16 else ['ru_beam'])
        for name in names:
            def one(gs, name=name):
                opts = []
                for g in gs:
                    sc = mt.PRGScorer(Dd['Hh'][g], Dd['H'][g], env2.P_MAX, s2)
                    if name == 'rank_q':
                        mk = mt.prefix_swap(mt.score_q(Dd['Hh'][g], env2.P_MAX), c['U'], c['M'])
                    elif name == 'greedy_back':
                        mk = mt.greedy_back(sc, c['M'], c['U'])
                    elif name == 'ru_level':
                        mk = ru
                    elif name == 'ru_beam':
                        mk = mt.ru_beam(sc, Dd['Hh'][g], c['K'], c['U'], 16)
                    else:
                        mk = mt.ru_count_full(Dd['Hh'][g], c['K'], c['U'])
                    opts.append(mt.options_from(sc, mk, len(g)))
                return mt.solve_state(opts, tgt * len(gs) / len(groups))
            tm(f'{name}_state', lambda: one(groups))
            tm(f'{name}_one_prg', lambda: one(groups[:1]))
        if c['M'] == 16:
            masks, _ = zf2.all_masks(16, c['U'])
            tm('exact_state', lambda: [zf2.eval_masks(Dd['Hh'][g], Dd['H'][g], masks, env2.P_MAX, [s2]) for g in groups])
    return cell, {k: dict(p50_ms=float(np.percentile(v, 50)), p95_ms=float(np.percentile(v, 95)), n=len(v))
                  for k, v in T.items()}


def main():
    cm.single_thread()
    ap = argparse.ArgumentParser()
    ap.add_argument('--exact', required=True)
    ap.add_argument('--models', required=True)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--tag', default=None)
    ap.add_argument('--timing-small', type=int, default=100)
    ap.add_argument('--timing-scale', type=int, default=20)
    a = ap.parse_args()
    run = cm.Run('m2_eval', dict(exact=a.exact, models=a.models, small=SMALL, scale=SCALE, seeds=SEEDS), tag=a.tag)
    rows = json.loads((Path(a.exact) / 'rows.json').read_text())
    test = set(env2.SPLITS['test'])
    jobs = []
    for r in rows:
        if r['cell'] in SMALL and r['d'] in test:
            tg = {int(nd): (v['T'] * SMALL[r['cell']]['B'] if v.get('feasible_ref') else None) for nd, v in r['res'].items()}
            jobs.append((r['cell'], r['d'], a.models, tg))
    out_small = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (cell, d, res) in enumerate(ex.map(small_job, jobs, chunksize=2)):
            out_small[f'{cell}|{d}'] = res
            if (i + 1) % 400 == 0:
                run.log(f'small {i + 1}/{len(jobs)}')
        run.save_json('small.json', out_small)
        sjobs = [(cell, d, a.models) for cell in SCALE for d in env2.SPLITS['test']]
        out_scale = {}
        for i, (cell, d, res) in enumerate(ex.map(scale_job, sjobs, chunksize=1)):
            out_scale[f'{cell}|{d}'] = res
            if (i + 1) % 100 == 0:
                run.log(f'scale {i + 1}/{len(sjobs)}')
        run.save_json('scale.json', out_scale)
        tjobs = [('main', a.models, a.timing_small), ('prg1', a.models, a.timing_small),
                 ('n32', a.models, a.timing_scale), ('n64', a.models, a.timing_scale)]
        timing = dict(ex.map(timing_job, tjobs))
    run.save_json('timing.json', timing)
    for cell, t in timing.items():
        run.log('timing', cell, {k: (round(v['p50_ms'], 2), round(v['p95_ms'], 2)) for k, v in t.items()})
    run.finish(True)


if __name__ == '__main__':
    main()
