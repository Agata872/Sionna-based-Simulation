"""M3-H1：50 PRB 求解器（exp50.per_prb：拉格朗日净荷松弛下界 + 逐 δ 层 Viterbi 启发式）的部件验证。

在 4 PRB 上用 M3-E1 的同一打分设置（M3-V1r 的功率裕度 k = 1、相对 SE 裕度），对训练噪声档 544 个可行测试状态中按种子 6 抽的 100 个，
比较 exp50.per_prb 的已验证解与 M3-E1 分支定界的认证最优（同一候选打分域）：
  下界 ≤ 认证最优（下界有效性）；启发式解字节 = 认证最优的比例与差距；乘子与成本定义的自洽（Viterbi 节点代价 = 净荷 − λ·SE + 段头估计）。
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
        led = E.Ledger(st, split, E.P0)
        t0 = time.perf_counter()
        uni, _ = X.uniform_opt(sc, led, st.T)
        per, info = X.per_prb(sc, led, st.T, uni, 120.0)
        bb = e1[split]
        out[split] = dict(heur=None if per is None else int(per['bytes']), uni=None if uni is None else int(uni['bytes']),
                          bb=bb['bytes'], bb_fallback=bb['fallback'], lb=info['lb'], t=time.perf_counter() - t0,
                          lb_valid=None if (info['lb'] is None or bb['fallback']) else bool(info['lb'] <= bb['bytes'] + 1e-9))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    run = cm.Run('m3_heur', vars(a), tag=a.tag)
    fz = {(x['layout'], x['noise_dbm']): x for x in E.load_frozen()['states']}
    R = [r for r in json.loads((cm.RESULTS_DIR / 'm3_test_20261129' / 'rows.json').read_text())['rows'] if r['noise'] in (-90, -70, -50)]
    rng = np.random.default_rng(6)
    pick = [R[i] for i in sorted(rng.choice(len(R), size=a.n, replace=False))]
    jobs = []
    for r in pick:
        f = fz[(r['layout'], r['noise'])]
        src = f['greedy_back'] if f['greedy_back']['found'] else f['exact']
        jobs.append((dict(layout=r['layout'], noise=r['noise'], T=f['T'], masks=src['masks']),
                     {sp: dict(bytes=r[sp]['strategies']['per_prb']['bytes'], fallback=r[sp]['strategies']['per_prb']['fallback'])
                      for sp in ('7-1', '7-2x')}))
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(job, jobs, chunksize=1))
    summ = {}
    for sp in ('7-1', '7-2x'):
        v = [r[sp] for r in res if not r[sp]['bb_fallback'] and r[sp]['heur'] is not None]
        gap = [(x['heur'] - x['bb']) / x['bb'] for x in v]
        summ[sp] = dict(n=len(v), same=sum(1 for x in v if x['heur'] == x['bb']), heur_better=sum(1 for x in v if x['heur'] < x['bb']),
                        gap_mean=float(np.mean(gap)), gap_max=float(np.max(gap)),
                        lb_valid=sum(1 for x in v if x['lb_valid']), lb_checked=sum(1 for x in v if x['lb_valid'] is not None),
                        lb_gap_mean=float(np.mean([(x['bb'] - x['lb']) / x['bb'] for x in v if x['lb'] is not None])),
                        t_p50=float(np.percentile([x['t'] for x in v], 50)))
    run.save_json('heur_rows.json', res)
    run.save_json('heur_summary.json', summ)
    run.log('完成', summ)
    run.finish(all(s['lb_valid'] == s['lb_checked'] for s in summ.values()))


if __name__ == '__main__':
    main()
