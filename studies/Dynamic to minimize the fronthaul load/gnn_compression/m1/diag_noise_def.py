"""M1-D1（事后诊断，不参与任何通过判据）：原文"平均噪声"若指对数正态的 dB 均值（中位数），
线性均值比标称高 σ²·ln10/20 = 2.65 dB（σ = 4.8 dB）。主配置按任务书用线性均值；这里只在 M1-E2 的测试 A
（64/10/10 PRB，P = 1 mW）和 M1-E1 的测试布局（8/3/1 PRB，两种功率口径）上，把每 UE 噪声乘 exp(s²/2)，
重算算法 1（mapped）、ZF 全开、算法 2 RAP = 35、Round Robin 与开放域穷举（8/3），对照原文锚点。
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import algos10 as al
import common
import score10 as sc
import sim10

S = sim10.NOISE_SIGMA_DB * np.log(10) / 10
SHIFT = np.exp(S ** 2 / 2)                       # 线性均值 / dB 均值
NOISES = (-90, -70, -60, -50)


def big(d):
    D = sim10.drop(64, 10, 10, d)
    hB, p = D['h'], sim10.p_max_mw(10)
    out = {}
    for nd in NOISES:
        nz = sim10.noise_mw(D['z'], nd) * SHIFT
        r = {}
        acts = np.stack([al.alg1(hB[b], p, nz, 'mapped')[0] for b in range(10)])
        r['mrt_alg1_mapped'] = sc.evaluate(hB, 'mrt', acts, p, nz)['se10']
        r['zf_all_on'] = sc.evaluate(hB, 'zf', np.ones((10, 64), bool), p, nz)['se10']
        r['zf_alg2_rap35'] = sc.evaluate(hB, 'zf', np.stack([al.alg2(hB[b], 35)[0] for b in range(10)]), p, nz)['se10']
        r['mrt_round_robin'] = sc.evaluate(hB, 'mrt', al.round_robin(hB), p, nz)['se10']
        out[nd] = r
    return out


def small(d):
    D = sim10.drop(8, 3, 1, d)
    h = D['h'][0]
    out = {}
    for p in (10.0, 1.0):
        for nd in (-90, -80, -70, -60, -50):
            nz = sim10.noise_mw(D['z'], nd) * SHIFT
            out[(p, nd)] = dict(exh_open=float(np.max(al.exhaustive_mrt_open(h, p, [nz])[1])),
                                alg1_mapped=float(al.mrt_se_batch(h, p, al.alg1(h, p, nz)[0][None], [nz])[0, 0]),
                                zf_all_on=float(al.zf_se_batch(h, p, np.ones((1, 8), bool), [nz])[0, 0]),
                                round_robin=float(al.mrt_se_batch(h, p, al.round_robin(D['h'])[0][None], [nz])[0, 0]))
    return out


def main():
    common.single_thread()
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--tag', default=None, help='同一天再次运行时的新目录后缀（不覆盖旧结果）')
    args = ap.parse_args()
    run = common.Run('m1_diag_noise_def', dict(shift_db=10 * np.log10(SHIFT), noises=NOISES, post_hoc=True), tag=args.tag)
    test = list(sim10.SPLITS['test'])
    with ProcessPoolExecutor(args.workers) as ex:
        B = list(ex.map(big, test, chunksize=4))
        Sm = list(ex.map(small, test, chunksize=8))
    res = {'shift_db': 10 * np.log10(SHIFT), 'big_64x10': {}, 'small_8x3': {}}
    for nd in NOISES:
        res['big_64x10'][str(nd)] = {k: dict(mean=float(np.mean([b[nd][k] for b in B])),
                                             median=float(np.median([b[nd][k] for b in B]))) for k in B[0][nd]}
    for p in (10.0, 1.0):
        for nd in (-90, -80, -70, -60, -50):
            res['small_8x3'][f'p{int(p)}_{nd}'] = {k: float(np.mean([s[(p, nd)][k] for s in Sm])) for k in Sm[0][(p, nd)]}
    run.save_json('summary.json', res)
    run.log(json.dumps(res, ensure_ascii=False, default=float)[:3000])
    run.finish(True)


if __name__ == '__main__':
    main()
