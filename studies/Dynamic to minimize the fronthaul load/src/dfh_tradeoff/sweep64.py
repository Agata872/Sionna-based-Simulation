"""DFH-20261203-02 · 64 个单天线 O-RU 的逐 PRB 扫描（先导/正式；登记见主题根 experiments.md，计划 plan.md 同名节）。

阶段 1（链）：每个布局一个作业，三档噪声逐 PRB 后向删除链（model64.chain_layout），写 chains/<布局>.json
  （逐 PRB 删除顺序、N ∈ {4, 8, 16, 24, 32, 48, 64} 的掩码十六进制串与理想 ZF sum SE、每步相对间隔与并列数）。
阶段 2（扫描）：每个 (布局, 噪声, 切分, 族) 一个作业，族 ∈ {bfp, bs, mu}（9…3 bit），Cat B 另有 mod（固定 64QAM，3 bit/I 或 Q）。
  每个 (格式, N) 一个点：冻结功率规程 → 逐 PRB c_b；复核样本逐 PRB SE（主值）与选码样本 SE；128 slot 独立功率逐 PRB 最大比；
  fast64 线路字节（逐 RU）。--ser 选择做完整序列化/逐帧反解析核对的点：
    none；ends9 = 每作业 9 bit（mod 作业为 mod）在 N = 4 与 64；ends = 全部格式在 N = 4 与 64；all = 全部点。
  不设门限、不提前停止、不过滤样本；独立功率超限或冻结规程不可行的点保留原始 SE 并标状态。
产出：chains/、rows/<布局>_<噪声>_<切分>_<族>.json、failures.json、log.txt、metadata.json、src/ 快照、status、exit_info.json。
"""

import os

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'

import argparse                                                   # noqa: E402
import time                                                       # noqa: E402
import traceback                                                  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import common_dfh as cd                                           # noqa: E402

NOISES = (-90, -70, -50)
LAY = dict(pilot=[4400, 4401], formal=list(range(4410, 4422)))
SER_MODES = ('none', 'ends9', 'ends', 'all')


def chain_job(d):
    cd.single_thread()
    import model64 as M6
    M6.set_dims64()
    t = time.perf_counter()
    out = M6.chain_layout(d)
    out['seconds'] = time.perf_counter() - t
    return out


def want_ser(mode, q, N):
    import model64 as M6
    if mode == 'all':
        return True
    if N not in (min(M6.NS), max(M6.NS)):
        return False
    if mode == 'ends':
        return True
    if mode == 'ends9':
        return q == M6.MOD or q[1] == 9
    return False


def sweep_job(args):
    chain, noise, split, fam, ser_mode = args
    cd.single_thread()
    import model64 as M6
    M6.set_dims64()
    import model_dfh as MD
    t0 = time.perf_counter()
    mt = MD.margin_table()
    d = chain['d']
    cn = chain['noises'][str(noise)]
    ctx = M6.Ctx(d, noise, cn)
    fmts = M6.fam_formats(split, fam)
    row = dict(d=d, noise=noise, split=split, fam=fam, dims=M6.dims(), B=M6.B50, NS=list(M6.NS),
               seeds=dict(channel_root=M6.ROOT, ue=[M6.ROOT, d, 0, 64], los_shadow=[M6.ROOT, d, 1, 1, 64],
                          small=[M6.ROOT, d, 2, 64],
                          symbols={k: [c, d, abs(noise), 'i'] for k, c in (('sel', 1), ('chk', 2), ('pow', 3), ('ind', 194))},
                          n_pow=16, n_ind=M6.N_IND),
               margins={MD.name(q): dict(m_q=mt['m_q'][split][str(q)], k=mt['k'], power_limit=1 - mt['mg'][split][str(q)],
                                         src_m=mt['src_m'][split][MD.name(q)]) for q in fmts},
               margin_files=mt['files'], weights=None if split == '7-1' else MD.name(M6.W72),
               ideal_se={str(N): cn['ideal_se'][str(N)] for N in M6.NS},
               ideal_prb={str(N): [p['vals'][str(N)] for p in cn['prbs']] for N in M6.NS},
               ser_mode=ser_mode, points=[])
    for q in fmts:
        for N in M6.NS:
            t = time.perf_counter()
            p = M6.eval_point(ctx, split, q, N, mt, ser=want_ser(ser_mode, q, N))
            p['seconds'] = time.perf_counter() - t
            row['points'].append(p)
        ctx.clear(split)
    row['seconds'] = time.perf_counter() - t0
    return row


FIRST6 = tuple(range(4410, 4416))


def job_cost(it):
    """提交顺序（只影响调度，不影响结果）：Cat A 在前（独立功率按天线算，耗时长），同一层内正式前 6 个布局（4410–4415）在前，
    μ-law 最慢。若超时，缺失的作业落在后 6 个布局的 Cat B，前 6 个布局保持完整（P64-F1 先导后补记）。"""
    ch, noise, split, fam, _ = it
    return (split != '7-1', ch['d'] not in FIRST6, {'mu': 0, 'bfp': 1, 'bs': 2, 'mod': 3}[fam], noise != -90)


def run_phase(a, run, layouts):
    import model64 as M6                                          # noqa: F401  （父进程：依赖快照）
    (run.dir / 'chains').mkdir(exist_ok=True)
    (run.dir / 'rows').mkdir(exist_ok=True)
    t0 = time.perf_counter()
    fails, chains = [], {}
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(chain_job, d): d for d in layouts}
        for f in as_completed(futs):
            d = futs[f]
            try:
                chains[d] = f.result()
            except Exception as e:                               # noqa: BLE001
                fails.append(dict(item=['chain', d], error=repr(e), tb=traceback.format_exc()))
                run.log('链失败', d, repr(e))
                continue
            run.save_json(f'chains/{d}.json', chains[d])
            run.log('链', d, f"{chains[d]['seconds']:.1f}s",
                    {k: (round(v['gap_min'], 12), v['ties_max'], round(v['ideal_se']['64'], 4)) for k, v in
                     chains[d]['noises'].items()})
        run.meta['chain_wall'] = time.perf_counter() - t0
        items = [(chains[d], n, s, f, a.ser) for d in layouts if d in chains for n in a.noises for s in a.splits
                 for f in M6.jobs_fams(s) if f in a.fams]
        items.sort(key=job_cost)
        run.log('扫描作业数', len(items), 'workers', a.workers)
        futs = {ex.submit(sweep_job, it): it for it in items}
        for f in as_completed(futs):
            it = futs[f]
            key = f'{it[0]["d"]}_{it[1]}_{it[2]}_{it[3]}'
            try:
                r = f.result()
            except Exception as e:                               # noqa: BLE001
                fails.append(dict(item=key, error=repr(e), tb=traceback.format_exc()))
                run.log('作业失败', key, repr(e))
                continue
            run.save_json(f'rows/{key}.json', r)
            bad = [(p['fmt'], p['N'], p['status']) for p in r['points'] if p['status'] != 'ok']
            ser = [(p['fmt'], p['N'], p['ser']['ok'], p['ser']['fast_equal']) for p in r['points'] if 'ser' in p]
            run.log('完成', key, f"{r['seconds']:.1f}s", 'pmax', round(max(p['indep_pmax'] for p in r['points']), 6),
                    '非ok', bad[:8], len(bad), 'ser', [x for x in ser if not (x[2] and x[3])], len(ser))
    wall = time.perf_counter() - t0
    run.meta.update(wall_seconds=wall, n_jobs=len(items), n_failed=len(fails), layouts=layouts)
    run.save_json('failures.json', fails)
    run.log('墙钟', f'{wall:.1f}s', '失败', len(fails))
    return not fails


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--phase', required=True, choices=('pilot', 'formal'))
    p.add_argument('--layouts', type=int, nargs='*', default=None)
    p.add_argument('--noises', type=int, nargs='*', default=list(NOISES))
    p.add_argument('--splits', nargs='*', default=['7-1', '7-2x'])
    p.add_argument('--fams', nargs='*', default=['bfp', 'bs', 'mu', 'mod'])
    p.add_argument('--ser', default='ends9', choices=SER_MODES)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--name', default=None)
    p.add_argument('--tag', default=None)
    a = p.parse_args()
    assert a.workers <= 16, '计划：最多 16 个单线程进程'
    layouts = a.layouts if a.layouts else LAY[a.phase]
    assert all(d in set(LAY['pilot']) | set(LAY['formal']) for d in layouts), '只用 plan.md 指定的先导/正式布局'
    import model64 as M6
    M6.set_dims64()
    run = cd.Run(a.name or f'p64_{a.phase}', vars(a), a.tag)
    cd.main_guard(run, lambda r: run_phase(a, r, layouts))


if __name__ == '__main__':
    main()
