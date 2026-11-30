"""回归核对：用给定源码目录（M1-01 的 src 快照或当前 m1/）在固定的非零随机信道上计算一组输出并存成 npz。
acceptance.py 分别以两个目录各跑一次（子进程，避免模块重名），比较两份输出是否逐位相同，
以证明 M1-02 的零信道修复不改变现有 Monte Carlo 结果。
用法：python regress_snapshot.py --src <源码目录> --out <npz>
"""

import argparse
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.src)
    import numpy as np
    import algos10 as al
    import gnn10 as G
    import score10 as sc
    import sim10
    out = {}
    rng = np.random.default_rng(424242)
    for i, d in enumerate(range(9700, 9710)):
        D = sim10.drop(8, 3, 1, d)
        h = D['h'][0]
        for nd in (-90, -70, -50):
            nz = sim10.noise_mw(D['z'], nd)
            key = f's{i}_{nd}'
            e, apf, uf = G.features(h, 10.0, nz)
            out[key + '_fe'], out[key + '_fa'], out[key + '_fu'] = e, apf, uf
            out[key + '_alg1'] = al.alg1(h, 10.0, nz)[0]
            out[key + '_slr'] = al.mrt_slr_prefix(h, 10.0, nz)[0]
            out[key + '_greedy'] = al.mrt_greedy(h, 10.0, nz)[0]
            assign = rng.integers(-1, 3, size=(64, 8))
            out[key + '_se_rand'] = al.mrt_se_batch(h, 10.0, assign, [nz])[0]
            out[key + '_exh_main'] = al.exhaustive_mrt_main(h, 10.0, [nz])[2]
            out[key + '_exh_zf'] = al.exhaustive_zf(h, 10.0, [nz])[1]
            out[key + '_zf_backward'] = al.zf_backward(h, 10.0, nz)[0]
    D = sim10.drop(64, 10, 10, 9800)
    nz = sim10.noise_mw(D['z'], -60)
    acts = np.stack([al.alg1(D['h'][b], 1.0, nz)[0] for b in range(10)])
    r = sc.evaluate(D['h'], 'mrt', acts, 1.0, nz)
    for k in ('se10', 'se_prb', 'se10_literal', 'kappa', 'alloc', 'power', 'S', 'I'):
        out['big_' + k] = np.asarray(r[k])
    rz = sc.evaluate(D['h'], 'zf', np.ones((10, 64), bool), 1.0, nz)
    for k in ('se10', 'kappa', 'power'):
        out['bigzf_' + k] = np.asarray(rz[k])
    out['big_rr'] = al.round_robin(D['h'])
    np.savez(a.out, **out)


if __name__ == '__main__':
    main()
