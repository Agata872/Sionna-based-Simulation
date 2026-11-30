"""M3-T50：50 PRB 单线程端到端时延（交叉审查补充第 2 条）。

每个状态分段计时（冷缓存，单线程）：
  共同输入：State 构造（信道、ZF 权值）与选码/功率/复核符号网格生成，再加两个切分各自的打分与账本对象初始化；
  统一求解：exp50.uniform_opt；逐 PRB 求解：exp50.per_prb（以统一解为初始解）；
  共同输出：最终帧计费（复核样本真实编码 + 完整账本序列化，不含验收反解析）；
  独立盲测（另列）：exp3.blind（复核样本 SE、128 slot 独立功率流、完整账本反解析）。
端到端：每状态一组 = 输入 + 统一 + 输出；逐 PRB = 输入 + 统一 + 逐 PRB + 输出。回退状态（无可行统一解或逐 PRB 无解）照常计入。
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import cand3 as C
import common3 as cm
import diag3 as Dg
import exp3 as E
import exp50 as X


def job(args):
    item, cal = args
    cm.single_thread()
    import torch
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    st = X.mk_state(item)
    st.layer_grid('sel')
    for i in range(C.N_POW):
        st.layer_grid('pow', i)
    st.layer_grid('chk')
    t_state = time.perf_counter() - t0
    T = st.T
    out = dict(layout=item['d'], noise=item['noise'], t_state=t_state)
    for split in ('7-1', '7-2x'):
        t1 = time.perf_counter()
        mg = {k: v * cal['k'] for k, v in cal['m_q'][split].items()}
        sc = E.Score(st, split, mg, cal['se_margins'][split])
        led = E.Ledger(st, split, E.P0)
        t_init = time.perf_counter() - t1
        t1 = time.perf_counter()
        uni, _ = X.uniform_opt(sc, led, T)
        t_uni = time.perf_counter() - t1
        t1 = time.perf_counter()
        per, info = X.per_prb(sc, led, T, uni, 120.0)
        t_per = time.perf_counter() - t1
        fb_u, fb_p = uni is None, per is None
        hq = E.HIGH[split]
        high = None
        if fb_u or fb_p:
            high = E.fixed_eval(sc, led, [hq if split == '7-1' else hq[0]] * st.B, None if split == '7-1' else [hq[1]] * st.n_prg)
        su, sp_ = (high if fb_u else uni), (high if fb_p else per)
        t1 = time.perf_counter()
        Dg.final_frames(sc, su, False)
        t_out_u = time.perf_counter() - t1
        t1 = time.perf_counter()
        Dg.final_frames(sc, sp_, False)
        t_out_p = time.perf_counter() - t1
        t1 = time.perf_counter()
        E.blind(sc, sp_, T)
        t_blind = time.perf_counter() - t1
        out[split] = dict(t_init=t_init, t_uniform=t_uni, t_per_prb=t_per, t_out_uniform=t_out_u, t_out_per_prb=t_out_p,
                          t_blind_per_prb=t_blind, fallback_uniform=fb_u, fallback_per_prb=fb_p, timeout=bool(info.get('timeout')),
                          e2e_uniform=t_state + t_init + t_uni + t_out_u,
                          e2e_per_prb=t_state + t_init + t_uni + t_per + t_out_p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=32)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    run = cm.Run('m3_time50', vars(a), tag=a.tag)
    cal = json.loads((cm.RESULTS_DIR / 'm3_cal50_20261129' / 'cal50.json').read_text())
    items = X.items_from('m3_act50_20261129')
    rng = np.random.default_rng(7)
    pick = [items[i] for i in sorted(rng.choice(len(items), size=a.n, replace=False))]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(job, [(x, cal) for x in pick], chunksize=1))
    summ = dict(n=len(res), t_state=dict(p50_s=float(np.percentile([r['t_state'] for r in res], 50)),
                                         p95_s=float(np.percentile([r['t_state'] for r in res], 95))))
    for sp in ('7-1', '7-2x'):
        summ[sp] = {k: dict(p50_s=float(np.percentile([r[sp][k] for r in res], 50)), p95_s=float(np.percentile([r[sp][k] for r in res], 95)))
                    for k in ('t_init', 't_uniform', 't_per_prb', 't_out_uniform', 't_out_per_prb', 't_blind_per_prb',
                              'e2e_uniform', 'e2e_per_prb')}
        summ[sp]['fallback_uniform'] = int(sum(r[sp]['fallback_uniform'] for r in res))
        summ[sp]['fallback_per_prb'] = int(sum(r[sp]['fallback_per_prb'] for r in res))
        summ[sp]['timeouts'] = int(sum(r[sp]['timeout'] for r in res))
    run.save_json('time50_rows.json', res)
    run.save_json('time50_summary.json', summ)
    run.log('完成', summ)
    run.finish(True)


if __name__ == '__main__':
    main()
