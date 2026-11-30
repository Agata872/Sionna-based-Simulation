"""M1-E4：GNN v0 与基线的配对评估、零样本外推和计时。格的定义见 experiments.md。

每个状态（布局 × 噪声）上同时算：
  MRT：主域穷举（N ≤ 16）、开放域穷举（N = 8）、算法 1（mapped/global）、全开、SLR 前缀、前向贪心、
       GNN 与无消息传递对照（各 3 个种子；主域前缀、阈值、开放域 argmax、开放域前缀）；
  ZF：穷举（N ≤ 16）、全开、增益筛选、后向贪心、q 前缀、GNN-ZF 与对照（前缀、阈值）。
参照分母：有穷举用穷举，否则用预先指定的非学习基线逐状态最大值。
C4（64/10/10 PRB，P = 1 mW）逐 PRB 决策后按 SE_10 评估。
计时：评估结束后在主进程单线程、batch = 1 逐状态测端到端耗时（特征、前向、解码中的全部打分）。
用法：python eval_gnn.py --models <results/m1_train_*> --workers 16
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import algos10 as al
import common
import score10 as sc
import sim10

SEEDS = (17, 37, 71)
CELLS = {
    'C0_8x3': dict(N=8, U=3, B=1, P=10.0, noises=(-90, -70, -50)),
    'C1_8x3_heldout_noise': dict(N=8, U=3, B=1, P=10.0, noises=(-80, -60)),
    'C2_16x3': dict(N=16, U=3, B=1, P=10.0, noises=(-90, -70, -50)),
    'C2_32x3': dict(N=32, U=3, B=1, P=10.0, noises=(-90, -70, -50)),
    'C2_64x3': dict(N=64, U=3, B=1, P=10.0, noises=(-90, -70, -50)),
    'C3_32x5': dict(N=32, U=5, B=1, P=10.0, noises=(-90, -70, -50)),
    'C3_32x10': dict(N=32, U=10, B=1, P=10.0, noises=(-90, -70, -50)),
    'C3_32x20': dict(N=32, U=20, B=1, P=10.0, noises=(-90, -70, -50)),
    'C4_64x10x10prb': dict(N=64, U=10, B=10, P=1.0, noises=(-90, -80, -70, -60, -50)),
}
MRT_BASE = ('alg1_mapped', 'alg1_global', 'all_on', 'slr_prefix', 'greedy')
ZF_BASE = ('all_on', 'gain_only', 'backward', 'q_prefix')
MRT_DEC = ('prefix', 'thresh', 'open_argmax', 'open_prefix')
ZF_DEC = ('prefix', 'thresh')
_MODELS = {}


def load_models(model_dir):
    import torch
    import gnn10 as G
    if model_dir in _MODELS:
        return _MODELS[model_dir]
    torch.set_num_threads(1)
    ms = {}
    for F in ('mrt', 'zf'):
        for arch in ('gnn', 'nomp'):
            for s in SEEDS:
                ck = torch.load(Path(model_dir) / f'{F}_{arch}_s{s}' / 'model.pt', weights_only=False)
                m = G.BiGNN(ck['d'], ck['rounds'], ck['mix'])
                m.load_state_dict(ck['state'])
                ms[(F, arch, s)] = m.eval()
    _MODELS[model_dir] = ms
    return ms


def mrt_methods(h, p, nz, models, with_open):
    import torch
    import gnn10 as G
    out, ev = {}, {}
    for name, f in (('alg1_mapped', lambda: al.alg1(h, p, nz, 'mapped')), ('alg1_global', lambda: al.alg1(h, p, nz, 'global')),
                    ('all_on', lambda: al.mrt_all_on(h)), ('slr_prefix', lambda: al.mrt_slr_prefix(h, p, nz)),
                    ('greedy', lambda: al.mrt_greedy(h, p, nz))):
        out[name], ev[name] = f()
    feats = tuple(torch.from_numpy(x[None]) for x in G.features(h, p, nz))
    for arch in ('gnn', 'nomp'):
        for s in SEEDS:
            with torch.no_grad():
                act, op = models[('mrt', arch, s)](*feats)
            dec = G.decode_mrt(h, p, nz, act[0].numpy(), op[0].numpy())
            for k in MRT_DEC:
                out[f'{arch}_{k}_s{s}'] = dec[k]
    return out, ev


def zf_methods(h, p, nz, models):
    import torch
    import gnn10 as G
    out, ev = {}, {}
    for name, f in (('all_on', lambda: al.zf_all_on(h.shape[1])), ('gain_only', lambda: al.zf_gain_only(h, p, nz)),
                    ('backward', lambda: al.zf_backward(h, p, nz)), ('q_prefix', lambda: al.zf_q_prefix(h, p, nz))):
        out[name], ev[name] = f()
    feats = tuple(torch.from_numpy(x[None]) for x in G.features(h, p, nz))
    for arch in ('gnn', 'nomp'):
        for s in SEEDS:
            with torch.no_grad():
                act, _ = models[('zf', arch, s)](*feats)
            dec = G.decode_zf(h, p, nz, act[0].numpy())
            for k in ZF_DEC:
                out[f'{arch}_{k}_s{s}'] = dec[k]
    return out, ev


def eval_job(job):
    cell, d, model_dir = job
    common.single_thread()
    models = load_models(model_dir)
    c = CELLS[cell]
    N, U, B, p = c['N'], c['U'], c['B'], c['P']
    D = sim10.drop(N, U, B, d)
    hB = D['h']
    res = dict(cell=cell, d=d, mrt={}, zf={}, evals={})
    for k, nd in enumerate(c['noises']):
        nz = sim10.noise_mw(D['z'], nd)
        if B == 1:
            h = hB[0]
            acts, ev = mrt_methods(h, p, nz, models, N == 8)
            for name, a in acts.items():
                res['mrt'].setdefault(name, []).append(al.mrt_se_batch(h, p, a[None], [nz])[0, 0])
            if N <= 16:
                res['mrt'].setdefault('exh_main', []).append(np.max(al.exhaustive_mrt_main(h, p, [nz])[2]))
            if N == 8:
                res['mrt'].setdefault('exh_open', []).append(np.max(al.exhaustive_mrt_open(h, p, [nz])[1]))
            zacts, zev = zf_methods(h, p, nz, models)
            for name, m in zacts.items():
                res['zf'].setdefault(name, []).append(al.zf_se_batch(h, p, m[None], [nz])[0, 0] if m.sum() >= U
                                                      else -np.inf)
            if N <= 16:
                res['zf'].setdefault('exh', []).append(np.nanmax(al.exhaustive_zf(h, p, [nz])[1]))
            for name, e in list(ev.items()) + [(f'zf_{k2}', v) for k2, v in zev.items()]:
                res['evals'].setdefault(name, []).append(e)
        else:
            per = [mrt_methods(hB[b], p, nz, models, False) for b in range(B)]
            for name in per[0][0]:
                r = sc.evaluate(hB, 'mrt', np.stack([x[0][name] for x in per]), p, nz)
                res['mrt'].setdefault(name, []).append(r['se10'])
                res['mrt'].setdefault(f'{name}__kappa', []).append(r['kappa'])
            zper = [zf_methods(hB[b], p, nz, models) for b in range(B)]
            for name in zper[0][0]:
                ms = np.stack([x[0][name] for x in zper])
                r = sc.evaluate(hB, 'zf', ms, p, nz)
                res['zf'].setdefault(name, []).append(r['se10'])
            for name in per[0][1]:
                res['evals'].setdefault(name, []).append(sum(x[1][name] for x in per))
            for name in zper[0][1]:
                res['evals'].setdefault(f'zf_{name}', []).append(sum(x[1][name] for x in zper))
    return res


def summarize(cell, rows):
    c = CELLS[cell]
    L = len(rows)
    out = dict(n_layouts=L, noises=c['noises'], N=c['N'], U=c['U'], B=c['B'], P=c['P'])
    for F, base in (('mrt', MRT_BASE), ('zf', ZF_BASE)):
        se = {k: np.array([r[F][k] for r in rows]) for k in rows[0][F] if not k.endswith('__kappa')}
        exact = 'exh_main' if F == 'mrt' else 'exh'
        if exact in se:
            ref, ref_name = se[exact], f'穷举（{exact}）'
        else:
            ref = np.max(np.stack([se[b] for b in base]), axis=0)
            ref_name = '非学习基线逐状态最大值：' + '、'.join(base)
        S = dict(reference=ref_name, mean_ref=float(ref.mean()))
        if F == 'mrt' and 'exh_open' in se:
            S['domain_gap_main_vs_open'] = common.bootstrap_ci((se['exh_open'] - se['exh_main']) / se['exh_open'])
        a1 = se['alg1_mapped'] if F == 'mrt' else None
        methods = [k for k in se if k not in (exact,)]
        groups = {}
        for k in methods:
            if '_s' in k and k.rsplit('_s', 1)[1].isdigit():
                groups.setdefault(k.rsplit('_s', 1)[0], []).append(k)
            else:
                groups[k] = [k]
        for g, ks in groups.items():
            x_raw = np.stack([se[k] for k in ks], axis=-1)               # [L, K, seeds]
            x = np.where(np.isfinite(x_raw), x_raw, 0.0)                   # 不可行记 SE = 0（缺口 100%）
            gap = (ref[..., None] - x) / ref[..., None]
            att = (x >= 0.98 * ref[..., None] - 1e-12).astype(float)
            d = dict(mean_se=common.bootstrap_ci(x), rel_gap=common.bootstrap_ci(gap),
                     attain_098=common.bootstrap_ci(att), infeasible_frac=float(np.mean(~np.isfinite(x_raw))))
            if a1 is not None:
                d['rel_diff_vs_alg1'] = common.bootstrap_ci((x - a1[..., None]) / a1[..., None])
            if len(ks) > 1:
                d['per_seed'] = {k: dict(rel_gap=float(np.mean(gap[..., i])), attain=float(np.mean(att[..., i])))
                                 for i, k in enumerate(ks)}
            S[g] = d
        if F == 'mrt' and 'gnn_prefix' in groups:                          # 部署变体：GNN 前缀与算法 1 取大
            x = np.maximum(np.stack([se[k] for k in groups['gnn_prefix']], -1), a1[..., None])
            S['gnn_prefix_fallback_alg1'] = dict(rel_gap=common.bootstrap_ci((ref[..., None] - x) / ref[..., None]),
                                                 attain_098=common.bootstrap_ci((x >= 0.98 * ref[..., None]).astype(float)))
        out[F] = S
    ev = {k: float(np.mean([np.mean(r['evals'][k]) for r in rows])) for k in rows[0]['evals']}
    out['evals_per_state'] = ev
    return out


def timing(cell, model_dir, n_states=100):
    import torch
    import gnn10 as G
    torch.set_num_threads(1)
    models = load_models(model_dir)
    c = CELLS[cell]
    N, U, B, p = c['N'], c['U'], c['B'], c['P']
    T = {}

    def tm(key, f):
        f()                                                            # 预热
        t = time.perf_counter()
        f()
        T.setdefault(key, []).append((time.perf_counter() - t) * 1e3)

    for d in list(sim10.SPLITS['test'])[:n_states]:
        D = sim10.drop(N, U, B, d)
        nz = sim10.noise_mw(D['z'], c['noises'][0])
        hs = [D['h'][b] for b in range(B)]

        def gnn_mrt(arch):
            for h in hs:
                feats = tuple(torch.from_numpy(x[None]) for x in G.features(h, p, nz))
                with torch.no_grad():
                    act, op = models[('mrt', arch, SEEDS[0])](*feats)
                al.mrt_prefix_search(h, p, nz, 1 / (1 + np.exp(-act[0].numpy())))

        def gnn_zf(arch):
            for h in hs:
                feats = tuple(torch.from_numpy(x[None]) for x in G.features(h, p, nz))
                with torch.no_grad():
                    act, _ = models[('zf', arch, SEEDS[0])](*feats)
                al.zf_prefix_search(h, p, nz, act[0].numpy())

        tm('mrt_gnn_prefix', lambda: gnn_mrt('gnn'))
        tm('mrt_nomp_prefix', lambda: gnn_mrt('nomp'))
        tm('mrt_alg1_mapped', lambda: [al.alg1(h, p, nz, 'mapped') for h in hs])
        tm('mrt_slr_prefix', lambda: [al.mrt_slr_prefix(h, p, nz) for h in hs])
        tm('mrt_greedy', lambda: [al.mrt_greedy(h, p, nz) for h in hs])
        tm('zf_gnn_prefix', lambda: gnn_zf('gnn'))
        tm('zf_backward', lambda: [al.zf_backward(h, p, nz) for h in hs])
        tm('zf_gain_only', lambda: [al.zf_gain_only(h, p, nz) for h in hs])
        if N <= 16:
            tm('mrt_exh_main', lambda: [al.exhaustive_mrt_main(h, p, [nz]) for h in hs])
            tm('zf_exh', lambda: [al.exhaustive_zf(h, p, [nz]) for h in hs])
        if N == 8:
            tm('mrt_exh_open', lambda: [al.exhaustive_mrt_open(h, p, [nz]) for h in hs])
    return {k: dict(p50_ms=float(np.percentile(v, 50)), p95_ms=float(np.percentile(v, 95)), n=len(v),
                    per='state（' + str(B) + ' 个 PRB）') for k, v in T.items()}


def timing_job(args):
    common.single_thread()
    return timing(*args)


def main():
    common.single_thread()
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', required=True)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--layouts', type=int, default=500)
    ap.add_argument('--cells', default=','.join(CELLS))
    ap.add_argument('--timing-states', type=int, default=100)
    ap.add_argument('--tag', default=None, help='同一天再次运行时的新目录后缀（不覆盖旧结果）')
    args = ap.parse_args()
    cells = args.cells.split(',')
    params = dict(cells={k: CELLS[k] for k in cells}, layouts=args.layouts, seeds=SEEDS, models=args.models,
                  timing_states=args.timing_states, device='cpu')
    run = common.Run('m1_eval', params, tag=args.tag)
    test = list(sim10.SPLITS['test'])[:args.layouts]
    jobs = [(cell, d, args.models) for cell in cells for d in test]
    rows = {cell: [] for cell in cells}
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        for i, r in enumerate(ex.map(eval_job, jobs, chunksize=2)):
            rows[r['cell']].append(r)
            if (i + 1) % 500 == 0:
                run.log(f'{i + 1}/{len(jobs)}，{time.time() - t0:.0f} s')
    summary = {}
    for cell in cells:
        rows[cell].sort(key=lambda r: r['d'])
        raw = {F: {k: np.array([r[F][k] for r in rows[cell]]) for k in rows[cell][0][F]} for F in ('mrt', 'zf')}
        np.savez_compressed(run.dir / f'raw_{cell}.npz', layouts=np.array([r['d'] for r in rows[cell]]),
                            **{f'{F}__{k}': v for F in raw for k, v in raw[F].items()})
        summary[cell] = summarize(cell, rows[cell])
        run.log(cell, 'MRT gnn_prefix', summary[cell]['mrt'].get('gnn_prefix', {}).get('rel_gap'),
                'attain', summary[cell]['mrt'].get('gnn_prefix', {}).get('attain_098'))
        run.save_json('summary.json', summary)
    tim = {}
    with ProcessPoolExecutor(len(cells)) as ex:                        # 每格一个单线程进程
        for cell, t in zip(cells, ex.map(timing_job, [(c_, args.models, args.timing_states) for c_ in cells])):
            tim[cell] = t
            run.log('timing', cell, json.dumps({k: (round(v['p50_ms'], 3), round(v['p95_ms'], 3)) for k, v in t.items()}))
    run.save_json('timing.json', tim)
    c0 = summary.get('C0_8x3', {}).get('mrt', {})
    if c0:
        g = c0['gnn_prefix']
        summary['passline_C0'] = dict(
            gap_ub_le_3pct=dict(value=g['rel_gap'], pass_=g['rel_gap'][2] <= 0.03),
            attain_point_ge_90pct=dict(value=g['attain_098'], pass_=g['attain_098'][0] >= 0.90),
            diff_vs_alg1_lb_ge_m1pct=dict(value=g['rel_diff_vs_alg1'], pass_=g['rel_diff_vs_alg1'][1] >= -0.01))
        run.log('passline C0', summary['passline_C0'])
    run.save_json('summary.json', summary)
    run.finish(True)


if __name__ == '__main__':
    main()
