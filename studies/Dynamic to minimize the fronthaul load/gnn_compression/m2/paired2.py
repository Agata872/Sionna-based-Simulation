"""M2-S2：补充配对差（只读 M2-E1 rows.json 与 M2-E3 small.json）。

小尺度 ZF 各格、训练噪声档（−90/−70/−50 dBm）与留出噪声档（−80/−60 dBm），测试布局 500–699：
  天线数配对差 Δ = GNN − X（根/PRB），X ∈ {无 MP, greedy_back, ru_count, rank_power}；
  GNN 与无 MP 先对 3 个种子平均（仅在 3 个种子与 X 都找到的状态上配对），再布局内平均，按布局 bootstrap（2,000 次）。
"""

import argparse
import json
from pathlib import Path

import numpy as np

import common2 as cm

SEEDS = (17, 37, 71)
CELLS = ('main', 'prg1', 'prg4', 'eps01', 'eps10', 'k1', 'k2', 'k8', 'u6', 'u8')
GROUPS = {'train_noises': ('-90', '-70', '-50'), 'held_noises': ('-80', '-60')}
B = 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exact', required=True)
    ap.add_argument('--eval', required=True)
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    run = cm.Run('m2_paired', vars(a), tag=a.tag)
    rows = {(r['cell'], r['d']): r for r in json.loads((Path(a.exact) / 'rows.json').read_text()) if 500 <= r['d'] < 700}
    small = json.loads((Path(a.eval) / 'small.json').read_text())
    out = {}
    for cell in CELLS:
        for g, ns in GROUPS.items():
            res = {}
            for other in ('nomp', 'greedy_back', 'ru_count', 'rank_power'):
                per, skip = {}, 0
                for d in range(500, 700):
                    v_all = rows[(cell, d)]['res']
                    L = small[f'{cell}|{d}']
                    for n in ns:
                        v = v_all[n]
                        if not v.get('feasible_ref'):
                            continue
                        gx = [L[n][f'gnn_s{s}'] for s in SEEDS]
                        if other == 'nomp':
                            ox = [L[n][f'nomp_s{s}'] for s in SEEDS]
                            ok = all(x['found'] for x in gx + ox)
                            o = np.mean([x['cost'] for x in ox]) / B if ok else None
                        else:
                            ok = all(x['found'] for x in gx) and v[other].get('found')
                            o = v[other]['ant_per_prb'] if ok else None
                        if not ok:
                            skip += 1
                            continue
                        per.setdefault(d, []).append(np.mean([x['cost'] for x in gx]) / B - o)
                x = np.array([np.mean(per[d]) if d in per else np.nan for d in range(500, 700)])
                p, lo, hi, nv = cm.boot(x)
                res[f'gnn_minus_{other}'] = dict(mean=p, lo=lo, hi=hi, n_layouts=nv, n_states_skipped=skip)
            out[f'{cell}|{g}'] = res
    run.save_json('paired.json', out)
    for k, v in out.items():
        run.log(k, {kk: (round(vv['mean'], 3), round(vv['lo'], 3), round(vv['hi'], 3), vv['n_states_skipped'])
                    for kk, vv in v.items()})
    run.finish(True)


if __name__ == '__main__':
    main()
