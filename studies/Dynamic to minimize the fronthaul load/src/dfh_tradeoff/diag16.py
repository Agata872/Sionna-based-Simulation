"""DFH-20261203-01 · 诊断 S16-D1：Cat A 天线口与 Cat B 层口载荷的编解码失真随位宽的变化（只读复用 cand3/codec3/oran 编解码）。

对一个状态（默认 4400、−70 dBm、链 n = 8）的选码样本（1 slot）：
- Cat B 载荷：层符号网格（64QAM 数据 + DMRS），cand3.ucodec(q, 1.0) 逐 PRB 往返（与 7-2x 打分同一路径）；
- Cat A 载荷：天线 IQ x = W s（c = 1），cand3.ucodec(q, P_max) 逐天线、逐 PRB 往返（与 7-1 打分同一路径）。
数据 RE 上做线性分解 x̂ = g·x + d（g = ⟨x̂, x⟩/⟨x, x⟩），报告 SDR = |g|²·P_x / P_d（dB）、g 与功率比 P_x̂/P_x。
"""

import os

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'

import argparse                      # noqa: E402
import json                          # noqa: E402

import numpy as np                   # noqa: E402

import common_dfh as cd              # noqa: E402

WIDTHS = tuple(range(9, 2, -1))


def decompose(x, xh):
    x, xh = x.ravel(), xh.ravel()
    px = float(np.vdot(x, x).real)
    g = complex(np.vdot(x, xh) / px)
    d = xh - g * x
    pd = float(np.vdot(d, d).real)
    return dict(sdr_db=10 * np.log10(abs(g) ** 2 * px / pd) if pd > 0 else float('inf'), g_abs=abs(g),
                power_ratio=float(np.vdot(xh, xh).real) / px)


def run_diag(a, run):
    cd.single_thread()
    cd.set_dims(64)
    import cand3 as C
    import env2
    import model_dfh as MD
    import sweep16 as SW
    info = json.loads((cd.RESULTS_DIR / a.d05_src / 'd05' / f'{a.d}.json').read_text())
    nz = info['noises'][str(a.noise)]
    su = SW.make_su(info, nz)
    V = MD.Views(su, MD.margin_table())
    st = V.state(nz['chain'][a.n])
    Sg = st.layer_grid('sel')[0]                                  # [U, 14, 12·B]
    ds = st.data_syms
    out = []
    for fam in ('bfp', 'bs', 'mu'):
        for w in WIDTHS:
            q = (fam, w)
            # Cat B：层符号
            r_ = C.ucodec(q, 1.0).roundtrip(Sg.reshape(4 * Sg.shape[1], -1), 12)
            sh = r_['x_hat'].reshape(Sg.shape)
            rb = decompose(Sg[:, ds, :], sh[:, ds, :])
            # Cat A：天线 IQ（每个 PRB 用其 PRG 的 ZF 权值，c = 1）
            xs, xhs = [], []
            for b in range(st.B):
                g = b // 2
                act = list(st.act_ant(g))
                x = np.einsum('ju,usk->sjk', st.W[g], Sg[:, :, 12 * b:12 * b + 12])[:, act, :]     # [14, A, 12]
                rr = C.ucodec(q, env2.P_MAX).roundtrip(x.transpose(1, 0, 2).reshape(len(act), -1), 12)
                xh = rr['x_hat'].reshape(len(act), 14, 12).transpose(1, 0, 2)
                xs.append(x[ds])
                xhs.append(xh[ds])
            ra = decompose(np.concatenate([v.ravel() for v in xs]), np.concatenate([v.ravel() for v in xhs]))
            out.append(dict(fmt=MD.name(q), fam=fam, width=w, catB_sdr_db=rb['sdr_db'], catB_g=rb['g_abs'],
                            catB_power_ratio=rb['power_ratio'], catA_sdr_db=ra['sdr_db'], catA_g=ra['g_abs'],
                            catA_power_ratio=ra['power_ratio']))
            run.log(MD.name(q), f"B SDR {rb['sdr_db']:.2f} dB g {rb['g_abs']:.4f}", f"A SDR {ra['sdr_db']:.2f} dB g {ra['g_abs']:.4f}")
    mono = {}
    for fam in ('bfp', 'bs', 'mu'):
        for k in ('catA_sdr_db', 'catB_sdr_db'):
            v = [x[k] for x in out if x['fam'] == fam]
            mono[f'{fam}_{k}'] = dict(values=v, monotone=bool(all(v[i] >= v[i + 1] for i in range(len(v) - 1))))
    run.save_json('diag.json', dict(d=a.d, noise=a.noise, n=a.n, rows=out, monotone=mono))
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--d05-src', default='s16_pilot_20261203')
    p.add_argument('--d', type=int, default=4400)
    p.add_argument('--noise', type=int, default=-70)
    p.add_argument('--n', type=int, default=8)
    p.add_argument('--tag', default=None)
    a = p.parse_args()
    cd.set_dims(64)
    run = cd.Run('s16_diag', vars(a), a.tag)
    cd.main_guard(run, lambda r: run_diag(a, r))


if __name__ == '__main__':
    main()
