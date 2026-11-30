"""M2-D1：按 plan §2.2 在验证布局上标记 CSI 子组（参考激活的真侧达标是否 ≥ 95%），并在测试布局上与 M2-E1 交叉核对。

子组 = (ε, 噪声档)，ε ∈ {0, 0.01, 0.1}（NMSE 0、−20、−10 dB），主单元 M = 16、K = 4、U = 4、B = 4、PRG = 2、ZF。
对每个状态：T = 0.98 · Σ_g max_{整 RU 掩码} v̂_g / B（与 run_exact2 相同）；参考激活 = 各 PRG 估计侧最优的整 RU 掩码；
真侧达标 = 参考激活在真实 H 上的 Σ v_g / B ≥ T。输出每个子组的达标率、真/估比均值与 P5。
测试布局的同一量与 rows.json 的 ref_true_attain、ref_true 逐状态比对（不变量：完全一致）。
"""

import argparse
import json
from pathlib import Path

import numpy as np

import common2 as cm
import env2
import zf2

NOISES = (-90, -80, -70, -60, -50)
EPS = {'main': 0.0, 'eps01': 0.01, 'eps10': 0.1}
M, K, U, B, P = 16, 4, 4, 4, 2


def state(d, eps):
    Dd = env2.drop(d, M, K, U, B, eps)
    ru = np.repeat(((np.arange(1, 2 ** (M // K))[:, None] >> np.arange(M // K)) & 1).astype(bool), K, axis=1)
    sig = [env2.noise_mw(n) for n in NOISES]
    ref, ref_true = np.zeros(len(NOISES)), np.zeros(len(NOISES))
    for g in env2.prgs(B, P):
        est, tru, _, _ = zf2.eval_masks(Dd['Hh'][g], Dd['H'][g], ru, env2.P_MAX, sig)
        j = np.argmax(est, axis=1)
        ref += est[np.arange(len(NOISES)), j]
        ref_true += tru[np.arange(len(NOISES)), j]
    T = 0.98 * ref / B
    return T, ref / B, ref_true / B


def main():
    cm.single_thread()
    ap = argparse.ArgumentParser()
    ap.add_argument('--exact', required=True)
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    run = cm.Run('m2_subgroup', dict(exact=a.exact, eps=EPS, noises=NOISES), tag=a.tag)
    out = {}
    for split in ('val', 'test'):
        for cell, eps in EPS.items():
            R = np.array([np.stack(state(d, eps)) for d in env2.SPLITS[split]])     # [L, 3, 5]
            T, est, tru = R[:, 0], R[:, 1], R[:, 2]
            for k, n in enumerate(NOISES):
                ratio = tru[:, k] / est[:, k]
                out[f'{split}|{cell}|{n}'] = dict(
                    ref_true_attain=float(np.mean(tru[:, k] >= T[:, k] - 1e-12)),
                    ratio_mean=float(ratio.mean()), ratio_p5=float(np.percentile(ratio, 5)),
                    T_mean=float(T[:, k].mean()), reliable=bool(np.mean(tru[:, k] >= T[:, k] - 1e-12) >= 0.95))
            if split == 'test':
                rows = {r['d']: r for r in json.loads((Path(a.exact) / 'rows.json').read_text()) if r['cell'] == cell}
                mism = 0
                for i, d in enumerate(env2.SPLITS['test']):
                    for k, n in enumerate(NOISES):
                        v = rows[d]['res'][str(n)]
                        mism += (bool(v['ref_true_attain']) != bool(tru[i, k] >= T[i, k] - 1e-12)
                                 or abs(v['ref_true'] - tru[i, k]) > 1e-9 or abs(v['T'] - T[i, k]) > 1e-9)
                out[f'check_test_vs_rows|{cell}'] = int(mism)
    run.save_json('subgroups.json', out)
    for k, v in out.items():
        run.log(k, v)
    run.finish(all(v == 0 for k, v in out.items() if k.startswith('check')))


if __name__ == '__main__':
    main()
