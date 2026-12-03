"""WS-K：κ 敏感性（次要分析，登记见 experiments.md 的“WS 位宽折中”）。

用 WS-E 保存的局部表（tables/<d>_<noise>.npz），在 κ' ∈ {0.95, 0.90} 下重做选码：T' = κ'/0.98·T（D05 参考不变），
δ_c、k 与 WS-E 相同（rows.json 中的 mg、delta）。入选解做与 WS-E 相同的复核：整状态直算、复核样本 SE（相对 T'）、
128 slot 独立功率流、完整序列化账本与反解析、账单构成。只覆盖 κ = 0.98 时理想可行的状态（其余状态没有局部表）。
输出 rows_<κ'>.json 与 summary.json / tables.md（汇总口径同 summ_ws）。
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import common_ws as cw
import core_ws as K
import summ_ws as SM

KAPPAS = (0.95, 0.90)


def load_tab(path, split, nm):
    z = np.load(path)
    return {k: z[f'{split}|{nm}|{k}'] for k in ('c', 'ok', 'r', 'v')}


def kappa_job(args):
    d, noise, mg, delta, tab_path, kappas = args
    cw.single_thread()
    cw.torch_single()
    t0 = time.perf_counter()
    su = K.setup(d, noise)
    views = K.Views(su, mg)
    z = np.load(tab_path)
    out = {}
    for kp in kappas:
        T2 = su['T'] * kp / K.L5.KAPPA
        um, usol = K.u_min(su['vhat'], K.B * (T2 - K.TOL))
        row = dict(d=d, noise=noise, kappa=kp, T=T2, T098=su['T'], ideal_max=su['ideal_max'],
                   ideal_feasible=bool(su['ideal_max'] >= T2 - K.TOL), ideal_umin=um,
                   ideal_umin_bill={s: {} for s in K.SPLITS}, res={})
        for s in K.SPLITS:
            row['res'][s] = {}
            for c in K.CONFIGS[s]:
                nm = K.name(s, c)
                tab = {k: z[f'{s}|{nm}|{k}'] for k in ('c', 'ok', 'r', 'v')}
                res = K.select(s, c, tab, T2, float(delta[s][nm]))
                row['ideal_umin_bill'][s][nm] = K.bill(s, usol, c)
                if res['feasible']:
                    sc = K.sol_score(views, s, res['sol'])
                    res['direct'] = K.direct(sc, s, c, res)
                    bl = K.blind(sc, s, c, res['c'], T2)
                    bl['bill_diff_full'] = int(bl['bytes_full'] - res['bill'])
                    bl['bill_diff_fast'] = int(bl['bytes_fast'] - res['bill'])
                    res['blind'] = bl
                    qmap, wmap = K.qw(s, c)
                    res['comp'] = W4.composition50(sc.st, s, qmap, wmap, K.B)
                row['res'][s][nm] = res
        out[str(kp)] = row
    return dict(rows=out, seconds=time.perf_counter() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test', default='ws_test_20261201')
    ap.add_argument('--workers', type=int, default=48)
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    run = cw.Run('ws_kappa', vars(a), tag=a.tag)
    t0 = time.perf_counter()
    data = json.loads((cw.RESULTS_DIR / a.test / 'rows.json').read_text())
    tdir = cw.RESULTS_DIR / a.test / 'tables'
    its = [(r['d'], r['noise'], data['mg'], data['delta'], tdir / f"{r['d']}_{r['noise']}.npz", KAPPAS)
           for r in data['rows'] if r['ideal_feasible']]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(kappa_job, its, chunksize=1))
    summ, chk = {}, {}
    for kp in KAPPAS:
        rows = [x['rows'][str(kp)] for x in res]
        run.save_json(f'rows_{kp}.json', dict(rows=rows))
        summ[str(kp)] = SM.summarize(rows)
        chk[str(kp)] = SM.checks(rows)
        (run.dir / f'tables_{kp}.md').write_text(SM.md(summ[str(kp)]))
    run.save_json('summary.json', dict(summary=summ, checks=chk, test=a.test, kappas=KAPPAS))
    run.log('核对', json.dumps(chk, ensure_ascii=False))
    run.log('用时', round(time.perf_counter() - t0, 1), 's')
    run.finish(True)


import wide4 as W4  # noqa: E402

if __name__ == '__main__':
    main()
