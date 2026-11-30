"""M1-A1：对 M1-E4 的胜出解做显式抽查（CLAUDE.md：全量运行中对胜出解做显式抽查）。

C0（8/3/1 PRB）：随机抽 30 个（布局, 噪声）状态，重跑 GNN（种子 17）前缀解码与算法 1，
  用 acceptance.plain_mrt（独立明文循环，不调用 score10）重算 SE，与 raw_C0_8x3.npz 中存下的值比较；
  同时核对 C0 的主域穷举与 M1-E1 small.npz 的主域穷举逐状态相同（同布局、同种子）。
C4（64/10/10 PRB）：抽 5 个布局（−60 dBm），重跑算法 1 与 GNN 前缀，用本文件独立写的多 PRB 明文 SE_10 重算，
  与 raw_C4 存值比较。
"""

import argparse
import math

import numpy as np

import acceptance as acc
import algos10 as al
import common
import sim10


def plain_se10(hB, p, assigns, noise):
    """多 PRB 明文 SE_10：逐 PRB 明文求每 UE 的 S、I，按 UE 在已分配 PRB 上求和后取 log。"""
    B, U, N = hB.shape
    num = [0.0] * U
    den = [0.0] * U
    for b in range(B):
        h = [[complex(hB[b, u, n]) for n in range(N)] for u in range(U)]
        a = list(assigns[b])
        w = [[0j] * U for _ in range(N)]
        for n in range(N):
            if a[n] >= 0:
                hv = h[a[n]][n]
                w[n][a[n]] = math.sqrt(p) * hv.conjugate() / abs(hv)
        for u in range(U):
            if u not in a:
                continue
            amps = [sum(h[u][n] * w[n][v] for n in range(N)) for v in range(U)]
            num[u] += abs(amps[u]) ** 2
            den[u] += sum(abs(amps[v]) ** 2 for v in range(U) if v != u) + noise[u]
    return sum(math.log2(1 + num[u] / den[u]) for u in range(U) if den[u] > 0)


def main():
    common.single_thread()
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval', required=True)
    ap.add_argument('--small', required=True)
    ap.add_argument('--models', required=True)
    ap.add_argument('--tag', default=None, help='同一天再次运行时的新目录后缀（不覆盖旧结果）')
    a = ap.parse_args()
    import torch
    import gnn10 as G
    torch.set_num_threads(1)
    run = common.Run('m1_spotcheck', dict(eval=a.eval, small=a.small, models=a.models), tag=a.tag)
    ck = torch.load(f'{a.models}/mrt_gnn_s17/model.pt', weights_only=False)
    m = G.BiGNN(ck['d'], ck['rounds'], ck['mix'])
    m.load_state_dict(ck['state'])
    m.eval()
    rng = np.random.default_rng(20261128)
    raw = np.load(f'{a.eval}/raw_C0_8x3.npz')
    layouts = list(raw['layouts'])
    noises = (-90, -70, -50)
    errs, rows = [], []
    for _ in range(30):
        i, k = int(rng.integers(len(layouts))), int(rng.integers(3))
        d = layouts[i]
        D = sim10.drop(8, 3, 1, d)
        h, nz = D['h'][0], sim10.noise_mw(D['z'], noises[k])
        f = tuple(torch.from_numpy(x[None]) for x in G.features(h, 10.0, nz))
        with torch.no_grad():
            act, op = m(*f)
        ag = G.decode_mrt(h, 10.0, nz, act[0].numpy(), op[0].numpy())['prefix']
        aa = al.alg1(h, 10.0, nz)[0]
        hl = [[complex(h[u, n]) for n in range(8)] for u in range(3)]
        se_g = acc.plain_mrt(hl, 10.0, list(ag), nz)[0]
        se_a = acc.plain_mrt(hl, 10.0, list(aa), nz)[0]
        stored_g = raw['mrt__gnn_prefix_s17'][i, k]
        stored_a = raw['mrt__alg1_mapped'][i, k]
        errs += [abs(se_g - stored_g), abs(se_a - stored_a)]
        rows.append(dict(layout=d, noise=noises[k], gnn_plain=se_g, gnn_stored=float(stored_g), alg1_plain=se_a,
                         alg1_stored=float(stored_a), exh_main_stored=float(raw['mrt__exh_main'][i, k])))
    small = np.load(a.small)
    k_small = [0, 2, 4]                                   # small.npz 的 −90/−70/−50 位置
    exh_e1 = small['p10_mrt'][np.array(layouts)][:, k_small, 1]
    exh_diff = float(np.max(np.abs(exh_e1 - raw['mrt__exh_main'])))
    raw4 = np.load(f'{a.eval}/raw_C4_64x10x10prb.npz')
    errs4, rows4 = [], []
    k60 = 3                                               # C4 噪声 (−90, −80, −70, −60, −50)
    for i in range(5):
        d = int(raw4['layouts'][i])
        D = sim10.drop(64, 10, 10, d)
        nz = sim10.noise_mw(D['z'], -60)
        acts_a = np.stack([al.alg1(D['h'][b], 1.0, nz)[0] for b in range(10)])
        acts_g = []
        for b in range(10):
            f = tuple(torch.from_numpy(x[None]) for x in G.features(D['h'][b], 1.0, nz))
            with torch.no_grad():
                act, op = m(*f)
            acts_g.append(G.decode_mrt(D['h'][b], 1.0, nz, act[0].numpy(), op[0].numpy())['prefix'])
        pa = plain_se10(D['h'], 1.0, acts_a, nz)
        pg = plain_se10(D['h'], 1.0, np.stack(acts_g), nz)
        errs4 += [abs(pa - raw4['mrt__alg1_mapped'][i, k60]), abs(pg - raw4['mrt__gnn_prefix_s17'][i, k60])]
        rows4.append(dict(layout=d, alg1_plain=pa, alg1_stored=float(raw4['mrt__alg1_mapped'][i, k60]),
                          gnn_plain=pg, gnn_stored=float(raw4['mrt__gnn_prefix_s17'][i, k60])))
    res = dict(c0_max_abs_err=float(max(errs)), c0_rows=rows, c0_exh_main_vs_e1_maxdiff=exh_diff,
               c4_max_abs_err=float(max(errs4)), c4_rows=rows4,
               pass_=max(errs) <= 1e-8 and exh_diff <= 1e-9 and max(errs4) <= 1e-8)
    run.save_json('spotcheck.json', res)
    run.log({k: v for k, v in res.items() if not k.endswith('rows')})
    run.finish(res['pass_'])


if __name__ == '__main__':
    main()
