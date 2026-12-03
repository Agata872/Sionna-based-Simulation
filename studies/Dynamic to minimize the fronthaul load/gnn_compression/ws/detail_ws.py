"""WS-S 的补充明细（派生分析，在 WS-S 之后加）：回升状态列表、只用真实达标解时的 w* 与形状、L(BFP10) < L(BFP9) 的计数、
w* 相对 BFP9 的 RU-PRG 与账单比、逐位（相邻可行位宽）的 RU-PRG 比与账单比。
用法：detail_ws.py <ws_test 的 rows.json>，输出到标准输出（存为 results/ws_summary_20261201/detail.txt）。
"""
import sys, json
sys.path.insert(0, '.')
import numpy as np
from collections import Counter
import summ_ws as SM
rows = json.load(open(sys.argv[1]))['rows']
R = [r for r in rows if r['ideal_feasible']]
for split in SM.SPLITS:
    print('=====', split)
    rises, att_shapes, att_w, above9 = [], Counter(), Counter(), 0
    ratio_u, steps = [], []
    for r in R:
        res = r['res'][split]
        L = {int(nm[3:]): res[nm]['bill'] for nm in SM.MAIN if res[nm]['feasible']}
        w, s = SM.shape_of(L)
        La = {int(nm[3:]): res[nm]['bill'] for nm in SM.MAIN if res[nm]['feasible'] and res[nm]['blind']['attain_true']}
        wa, sa = SM.shape_of(La)
        att_shapes[(r['noise'], sa)] += 1; att_w[(r['noise'], wa)] += 1
        if w is not None and w != wa: print('  attained-only changes w*', r['d'], r['noise'], w, '->', wa)
        if res['bfp10']['feasible'] and res['bfp9']['feasible'] and res['bfp10']['bill'] < res['bfp9']['bill']: above9 += 1
        if w is not None and res['bfp9']['feasible']:
            ratio_u.append((r['noise'], res[f'bfp{w}']['u'] / res['bfp9']['u'], L[w] / L[9]))
        if s == 'rise':
            low = {x: (L[x], res[f'bfp{x}']['u']) for x in L if x < w}
            rises.append((r['noise'], r['d'], w, L[w], res[f'bfp{w}']['u'], low))
        # one-bit steps: for consecutive feasible widths w+1 -> w: u ratio and L ratio
        for x in range(9, 1, -1):
            if x in L and (x - 1) in L:
                steps.append((r['noise'], x, res[f'bfp{x-1}']['u'] / res[f'bfp{x}']['u'], L[x - 1] / L[x]))
    print(' rise states:', len(rises))
    for t in sorted(rises): print('   noise %d d %d w* %d L %d u %d | lower %s' % (t[0], t[1], t[2], t[3], t[4], {k: (v[0], v[1], round(v[0]/t[3], 3)) for k, v in t[5].items()}))
    print(' attained-only shapes:', dict(att_shapes))
    print(' attained-only w*:', dict(att_w))
    print(' states with L(bfp10) < L(bfp9):', above9)
    for n in (-90, -70, -50):
        x = [(a, b) for nn, a, b in ratio_u if nn == n]
        print(' noise', n, 'u(w*)/u(9) mean %.3f max %.3f; L(w*)/L(9) mean %.3f' % (np.mean([a for a, b in x]), np.max([a for a, b in x]), np.mean([b for a, b in x])))
    for x in range(9, 1, -1):
        st = [(a, b) for nn, xx, a, b in steps if xx == x]
        if st:
            print(' step %d->%d: n %d, u ratio mean %.3f max %.3f, L ratio mean %.3f max %.3f, frac L rises %.3f' % (x, x-1, len(st), np.mean([a for a, b in st]), np.max([a for a, b in st]), np.mean([b for a, b in st]), np.max([b for a, b in st]), np.mean([b > 1 for a, b in st])))
