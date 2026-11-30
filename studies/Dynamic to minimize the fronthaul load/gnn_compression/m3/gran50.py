"""M3-D50：50 PRB 的配置族粒度诊断（7-1）。

问题：50 PRB 上逐 PRB 相对每状态一组的节省，有多少来自“在 50 个 PRB 上混用相邻位宽、逼近所需的平均精度”，
而不是频域上的异质性？做法：把统一配置族从 IQ71（BFP 5/7/9/12 等）扩到 IQ71 ∪ {BFP 4, 6, 8, 10, 11}（逐位 BFP），
只在统一域内求精确最优（按完整帧字节升序精算），并与 M3-E50 的每状态一组（IQ71）、逐 PRB（IQ71）配对比较。
--phase cal：50 PRB 验证集（M3-A50v）上补标新增宽度的相对 SE 裕度（口径同 M3-V50）；功率裕度取 M3-V1r 的 m_q 乘 M3-V50 的 k。
--phase test：测试状态上的扩展族统一最优与盲测。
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

EXTRA = [('bfp', 4), ('bfp', 6), ('bfp', 8), ('bfp', 10), ('bfp', 11)]
FAM = list(dict.fromkeys(C.IQ71 + EXTRA))


def cal_job(item):
    cm.single_thread()
    import torch
    torch.set_num_threads(1)
    st = X.mk_state(item)
    S_chk = st.layer_grid('chk')[0]
    sc = E.Score(st, '7-1', {})
    out = dict(layout=item['d'], noise=item['noise'], T=st.T, se=[])
    for q in EXTRA:
        sol = E.fixed_eval(sc, E.Ledger(st, '7-1'), [q] * st.B, None)
        xh_b, _ = E.recon_slot(sc, sol, S_chk)
        se = 0.0
        for b in range(st.B):
            Sd = C.data_cols(st, S_chk[:, :, 12 * b:12 * b + 12].transpose(1, 0, 2))
            se += C.se_prb(st, b, C.data_cols(st, xh_b[b]), Sd, 'est')
        out['se'].append(dict(q=list(q), se_sel=float(sol['se']), se_chk=float(se / st.B)))
    return out


def test_job(args):
    item, cal, se_ext = args
    cm.single_thread()
    import torch
    torch.set_num_threads(1)
    st = X.mk_state(item)
    T = st.T
    mg = {k: v * cal['k'] for k, v in cal['m_q']['7-1'].items()}
    se_m = dict(cal['se_margins']['7-1'], **se_ext)
    sc = E.Score(st, '7-1', mg, se_m)
    led = E.Ledger(st, '7-1', E.P0)
    t0 = time.perf_counter()
    lst = sorted(((int(led.bytes([f] * st.B, None)), f) for f in FAM), key=lambda x: x[0])
    sol = None
    n_exact = 0
    for byt, f in lst:
        n_exact += 1
        r = X.exact_check(sc, [f] * st.B, None, X.cs_init(sc, [f] * st.B, None), T)
        if r['feasible']:
            sol = dict(r, bytes=byt, cfg=list(f))
            break
    t_s = time.perf_counter() - t0
    out = dict(layout=item['d'], noise=item['noise'], t=t_s, n_exact=n_exact)
    if sol is not None:
        out['uniform_ext'] = E._clean(dict(sol, blind=E.blind(sc, sol, T)))
    return out


def per_job(args):
    """扩展族上的逐 PRB（以扩展族统一最优为初始解），盲测同 M3-E50。"""
    item, cal, se_ext = args
    cm.single_thread()
    import torch
    torch.set_num_threads(1)
    st = X.mk_state(item)
    T = st.T
    mg = {k: v * cal['k'] for k, v in cal['m_q']['7-1'].items()}
    se_m = dict(cal['se_margins']['7-1'], **se_ext)
    sc = E.Score(st, '7-1', mg, se_m)
    led = E.Ledger(st, '7-1', E.P0)
    t0 = time.perf_counter()
    uni, _ = X.uniform_opt(sc, led, T, fam=FAM)
    t_u = time.perf_counter() - t0
    t0 = time.perf_counter()
    per, info = X.per_prb(sc, led, T, uni, 120.0, fam=FAM)
    t_p = time.perf_counter() - t0
    out = dict(layout=item['d'], noise=item['noise'], t_uniform=t_u, t_per=t_p)
    for name, sol in (('uniform_ext', uni), ('per_prb_ext', per)):
        if sol is not None:
            out[name] = E._clean(dict(sol, blind=E.blind(sc, sol, T)))
    out['info'] = info
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=('cal', 'test', 'per'), required=True)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    run = cm.Run({'test': 'm3_gran50', 'cal': 'm3_gran50cal', 'per': 'm3_gran50per'}[a.phase], vars(a), tag=a.tag)
    t0 = time.perf_counter()
    if a.phase == 'cal':
        items = X.items_from('m3_act50_20261129_val')
        with ProcessPoolExecutor(a.workers) as ex:
            res = list(ex.map(cal_job, items, chunksize=1))
        se_ext = {}
        for q in EXTRA:
            d = [(x['se_sel'] - x['se_chk']) / r['T'] for r in res for x in r['se'] if tuple(x['q']) == q]
            se_ext[str(q)] = float(max(0.0, np.quantile(d, 0.99)))
        run.save_json('gran50cal_rows.json', res)
        run.save_json('se_ext.json', se_ext)
        run.log('完成', len(res), f'{time.perf_counter() - t0:.0f} s', se_ext)
        run.finish(True)
        return
    cal = json.loads((cm.RESULTS_DIR / 'm3_cal50_20261129' / 'cal50.json').read_text())
    se_ext = json.loads((cm.RESULTS_DIR / 'm3_gran50cal_20261129' / 'se_ext.json').read_text())
    items = X.items_from('m3_act50_20261129')
    fn = test_job if a.phase == 'test' else per_job
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(fn, [(x, cal, se_ext) for x in items], chunksize=1))
    run.save_json('gran50_rows.json' if a.phase == 'test' else 'gran50per_rows.json', res)
    run.log('完成', len(res), f'{time.perf_counter() - t0:.0f} s')
    run.finish(True)


if __name__ == '__main__':
    main()
