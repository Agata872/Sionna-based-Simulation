"""M1-E5：图 9 小网络（8/3/1 PRB，测试布局 2000–2499）上 MRT 各方法的零信号覆盖统计。
UE u 被服务 ⇔ 至少一个 AP 的数据流给 u（资源掩码非空）。报告每状态平均服务 UE 数与"至少一个 UE 未被服务"的状态比例，
P ∈ {10, 1} mW × 噪声 5 档；GNN 用 M1-E3 的三个种子（主域前缀解码）。
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import algos10 as al
import common
import sim10

NOISES = (-90, -80, -70, -60, -50)
_M = {}


def job(args):
    d, model_dir = args
    common.single_thread()
    import torch
    import gnn10 as G
    torch.set_num_threads(1)
    if model_dir not in _M:
        ms = {}
        for s in (17, 37, 71):
            ck = torch.load(f'{model_dir}/mrt_gnn_s{s}/model.pt', weights_only=False)
            m = G.BiGNN(ck['d'], ck['rounds'], ck['mix'])
            m.load_state_dict(ck['state'])
            ms[s] = m.eval()
        _M[model_dir] = ms
    D = sim10.drop(8, 3, 1, d)
    h = D['h'][0]
    out = {}
    for p in (10.0, 1.0):
        for nd in NOISES:
            nz = sim10.noise_mw(D['z'], nd)
            acts = {}
            _, am, se = al.exhaustive_mrt_main(h, p, [nz])
            acts['exh_main'] = am[int(np.argmax(se[0]))]
            ao, so = al.exhaustive_mrt_open(h, p, [nz])
            acts['exh_open'] = ao[int(np.argmax(so[0]))]
            acts['alg1_mapped'] = al.alg1(h, p, nz)[0]
            acts['all_on'] = al.mrt_all_on(h)[0]
            acts['slr_prefix'] = al.mrt_slr_prefix(h, p, nz)[0]
            acts['greedy'] = al.mrt_greedy(h, p, nz)[0]
            acts['round_robin'] = al.round_robin(D['h'])[0]
            f = tuple(torch.from_numpy(x[None]) for x in G.features(h, p, nz))
            for s, m in _M[model_dir].items():
                with torch.no_grad():
                    act, op = m(*f)
                acts[f'gnn_prefix_s{s}'] = G.decode_mrt(h, p, nz, act[0].numpy(), op[0].numpy())['prefix']
            out[(p, nd)] = {k: len(set(a[a >= 0].tolist())) for k, a in acts.items()}
    return out


def main():
    common.single_thread()
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', required=True)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--tag', default=None, help='同一天再次运行时的新目录后缀（不覆盖旧结果）')
    a = ap.parse_args()
    run = common.Run('m1_coverage', dict(layouts='2000–2499', noises=NOISES, powers=(10, 1), models=a.models), tag=a.tag)
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(job, [(d, a.models) for d in sim10.SPLITS['test']], chunksize=8))
    res = {}
    for p in (10.0, 1.0):
        for nd in NOISES:
            keys = rows[0][(p, nd)].keys()
            res[f'p{int(p)}_{nd}'] = {k: dict(mean_served=float(np.mean([r[(p, nd)][k] for r in rows])),
                                             frac_some_unserved=float(np.mean([r[(p, nd)][k] < 3 for r in rows])))
                                      for k in keys}
    run.save_json('coverage.json', res)
    for k, v in res.items():
        run.log(k, {m: (round(x['mean_served'], 3), round(x['frac_some_unserved'], 3)) for m, x in v.items()})
    run.finish(True)


if __name__ == '__main__':
    main()
