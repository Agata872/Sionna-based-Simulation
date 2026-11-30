"""M3-C2：4 PRB 统一域的真实最优与 M3-E1 每状态一组（候选预筛域）的比较（全部训练噪声档 544 个可行状态，两个切分）。

M3-H1 发现 3/100 个 7-2x 状态的统一域真实最优（统一配置按完整帧字节升序逐个精算）比 M3-E1 的认证解便宜：
候选阶段的功率缩放循环对 BFP5 等权值格式在迭代上限内不收敛，候选被标为功率不可行而不进入分支定界的候选域，精算再迭代后可行。
本运行量化该缺口对 M3-E1 的影响（只读 M3-E1，不改动其结果）。打分设置同 M3-E1（k = 1、M3-V1r 相对 SE 裕度）。
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import cand3 as C
import common3 as cm
import exp3 as E
import exp50 as X


def job(args):
    item, e1 = args
    cm.single_thread()
    import torch
    torch.set_num_threads(1)
    cal = json.loads((cm.RESULTS_DIR / 'm3_val1r_20261129' / 'calibration.json').read_text())
    st = C.State(item['layout'], item['noise'], [np.array([(int(k) >> j) & 1 for j in range(C.M)], bool) for k in item['masks']], item['T'])
    out = dict(layout=item['layout'], noise=item['noise'])
    for split in ('7-1', '7-2x'):
        sc = E.Score(st, split, dict(cal['margins'][split]), cal['se_margins'][split])
        uni, info = X.uniform_opt(sc, E.Ledger(st, split, E.P0), st.T)
        out[split] = dict(true_uniform=None if uni is None else int(uni['bytes']),
                          cfg=None if uni is None else [list(uni['qmap'][0]), None if uni['wmap'] is None else list(uni['wmap'][0])],
                          e1_uniform=e1[split]['uni'], e1_uniform_fb=e1[split]['uni_fb'], e1_per=e1[split]['per'], e1_per_fb=e1[split]['per_fb'],
                          n_exact=info['n_exact'])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=15)
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    run = cm.Run('m3_cert2', vars(a), tag=a.tag)
    fz = {(x['layout'], x['noise_dbm']): x for x in E.load_frozen()['states']}
    R = [r for r in json.loads((cm.RESULTS_DIR / 'm3_test_20261129' / 'rows.json').read_text())['rows'] if r['noise'] in (-90, -70, -50)]
    jobs = []
    for r in R:
        f = fz[(r['layout'], r['noise'])]
        src = f['greedy_back'] if f['greedy_back']['found'] else f['exact']
        e1 = {sp: dict(uni=r[sp]['strategies']['uniform_opt']['bytes'], uni_fb=r[sp]['strategies']['uniform_opt']['fallback'],
                       per=r[sp]['strategies']['per_prb']['bytes'], per_fb=r[sp]['strategies']['per_prb']['fallback']) for sp in ('7-1', '7-2x')}
        jobs.append((dict(layout=r['layout'], noise=r['noise'], T=f['T'], masks=src['masks']), e1))
    t0 = time.perf_counter()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(job, jobs, chunksize=2))
    summ = {}
    for sp in ('7-1', '7-2x'):
        v = [x[sp] for x in res if x[sp]['true_uniform'] is not None and not x[sp]['e1_uniform_fb']]
        cheaper = [x for x in v if x['true_uniform'] < x['e1_uniform']]
        beats_per = [x for x in v if not x['e1_per_fb'] and x['true_uniform'] < x['e1_per']]
        summ[sp] = dict(n=len(v), true_uniform_cheaper=len(cheaper),
                        mean_gap_when_cheaper=float(np.mean([(x['e1_uniform'] - x['true_uniform']) / x['e1_uniform'] for x in cheaper])) if cheaper else 0.0,
                        max_gap=float(max([(x['e1_uniform'] - x['true_uniform']) / x['e1_uniform'] for x in cheaper], default=0.0)),
                        true_uniform_beats_e1_per_prb=len(beats_per),
                        e1_fallback_but_true_uniform_exists=sum(1 for x in res if x[sp]['e1_uniform_fb'] and x[sp]['true_uniform'] is not None),
                        cfgs_cheaper=sorted({str(x['cfg']) for x in cheaper}))
    run.save_json('cert2_rows.json', res)
    run.save_json('cert2_summary.json', summ)
    run.log('完成', len(res), f'{time.perf_counter() - t0:.0f} s', summ)
    run.finish(True)


if __name__ == '__main__':
    main()
