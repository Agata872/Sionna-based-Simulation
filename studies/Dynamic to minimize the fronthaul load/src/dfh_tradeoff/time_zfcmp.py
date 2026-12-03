"""DFH-20261203-03 · 预登记计时（单进程、单线程 CPU、预热后；登记见主题根 experiments.md 的 ZC-T1）。

样本：正式布局 4410–4421 × 三档噪声 × PRB {0, 10, 20, 30, 40} = 180 个状态；每个状态按固定顺序重复 3 次，共 540 次/阶段。
预热：先导布局 4400、−70 dBm、PRB 0–9，每条流水线 3 次，不计时。
计时边界（time.perf_counter_ns，batch = 1）：
  GNN（每个种子）：feat = gnn10.features（含全开 ZF 行功率特征）；infer = numpy → torch 张量 + no_grad 前向；
                   rank = float32 sigmoid + 稳定降序排序 + 取 RAP = 35 前缀掩码；total = 三者之和。
  算法 2：alg2 = algos10.zf_order（含 |h|²）+ 取 RAP = 35 前缀掩码。
  SE 验算（单列，不计入任一选择流水线）：se1 = zf2.eval_masks 对一个掩码（算法 2 的 N = 35）；
                   se61 = zf2.eval_masks 对算法 2 的全部 61 个前缀（等预算最大 SE 的打分开销）。
核对：计时中得到的两个 N = 35 掩码须与正式行文件的 hex35 相同。产出 timing.json（各阶段 P50/P95，毫秒）。
"""

import os

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'

import argparse                                                   # noqa: E402
import time                                                       # noqa: E402

import numpy as np                                                # noqa: E402

import common_dfh as cd                                           # noqa: E402
import zfcmp as Z                                                 # noqa: E402

import env2                                                       # noqa: E402

PRBS = (0, 10, 20, 30, 40)
REPS = 3


def pipelines(models, h, s2):
    import torch
    import gnn10 as G
    import algos10 as al
    out = {}
    for s, mdl in models.items():
        t0 = time.perf_counter_ns()
        e, a, u = G.features(h, env2.P_MAX, Z.noise_vec(s2))
        t1 = time.perf_counter_ns()
        with torch.no_grad():
            act, _ = mdl(torch.from_numpy(e[None]), torch.from_numpy(a[None]), torch.from_numpy(u[None]))
        act = act[0].numpy()
        t2 = time.perf_counter_ns()
        order = np.argsort(-(1 / (1 + np.exp(-act))), kind='stable')
        m = np.zeros(Z.M, bool)
        m[order[:Z.RAP]] = True
        t3 = time.perf_counter_ns()
        out[f'gnn{s}'] = dict(feat=t1 - t0, infer=t2 - t1, rank=t3 - t2, total=t3 - t0, mask=m)
    t0 = time.perf_counter_ns()
    order = al.zf_order(h)
    m = np.zeros(Z.M, bool)
    m[order[:Z.RAP]] = True
    t1 = time.perf_counter_ns()
    out['alg2'] = dict(alg2=t1 - t0, mask=m)
    import zf2
    t0 = time.perf_counter_ns()
    zf2.eval_masks(h[None], h[None], m[None], env2.P_MAX, [s2], 'zf', 1)
    t1 = time.perf_counter_ns()
    pm = Z.prefix_masks(np.asarray(order))
    t2 = time.perf_counter_ns()
    zf2.eval_masks(h[None], h[None], pm, env2.P_MAX, [s2], 'zf', 1)
    t3 = time.perf_counter_ns()
    out['se'] = dict(se1=t1 - t0, se61=t3 - t2)
    return out


def body(a, run):
    cd.single_thread()
    import torch
    models = Z.load_models()
    run.meta.update(torch_threads=torch.get_num_threads(), loadavg_start=os.getloadavg())
    rows = Z.load_rows(cd.RESULTS_DIR / a.src)
    Dw = env2.drop(4400, Z.M, Z.K1, Z.U, Z.B, 0.0)
    for b in range(10):
        for _ in range(REPS):
            pipelines(models, Dw['H'][b], env2.noise_mw(-70))
    samples = {}
    mismatch = 0
    chans = {d: env2.drop(d, Z.M, Z.K1, Z.U, Z.B, 0.0)['H'] for d in Z.LAY['formal']}
    for rep in range(REPS):
        for d in Z.LAY['formal']:
            for nz in Z.NOISES:
                for b in PRBS:
                    o = pipelines(models, chans[d][b], env2.noise_mw(nz))
                    rec = rows[d]['noises'][str(nz)]['prbs'][b]
                    for k, v in o.items():
                        if 'mask' in v and Z.mask_hex(v['mask']) != rec['hex35'][k]:
                            mismatch += 1
                        for st, ns in v.items():
                            if st != 'mask':
                                samples.setdefault(f'{k}.{st}', []).append(ns / 1e6)
    stats = {k: dict(n=len(v), p50_ms=float(np.percentile(v, 50)), p95_ms=float(np.percentile(v, 95)),
                     mean_ms=float(np.mean(v))) for k, v in sorted(samples.items())}
    pooled = {}
    for st in ('feat', 'infer', 'rank', 'total'):
        v = sum((samples[f'gnn{s}.{st}'] for s in Z.SEEDS), [])
        pooled[f'gnn.{st}'] = dict(n=len(v), p50_ms=float(np.percentile(v, 50)), p95_ms=float(np.percentile(v, 95)),
                                   mean_ms=float(np.mean(v)))
    run.meta.update(loadavg_end=os.getloadavg())
    out = dict(sample=dict(layouts=Z.LAY['formal'], noises=list(Z.NOISES), prbs=list(PRBS), reps=REPS,
                           n_states=len(Z.LAY['formal']) * len(Z.NOISES) * len(PRBS)),
               warmup='4400, −70 dBm, PRB 0–9, 3 次/流水线', stats=stats, pooled=pooled, mask_mismatch=mismatch,
               loadavg=dict(start=run.meta['loadavg_start'], end=run.meta['loadavg_end']))
    run.save_json('timing.json', out)
    run.log('计时', {k: (round(v['p50_ms'], 3), round(v['p95_ms'], 3)) for k, v in {**stats, **pooled}.items()},
            '掩码不一致', mismatch)
    return mismatch == 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', required=True)
    p.add_argument('--tag', default=None)
    a = p.parse_args()
    Z.set_dims()
    run = cd.Run('zfcmp_timing', vars(a) | dict(prbs=list(PRBS), reps=REPS), a.tag)
    cd.main_guard(run, lambda r: body(a, r))


if __name__ == '__main__':
    main()
