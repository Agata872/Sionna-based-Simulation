"""M3 编解码接口：只读复用 oran/compression 的真实 roundtrip（CUS v22 附录 A.1–A.5），输出账本可序列化的整数字段。

U-plane（频域，按 PRB 的 12 RE 成块，§8.1.2）：
  - 定点：16 bit，标称功率 P_nom 的 I/Q 分量 RMS 比满量程低 backoff_db（oran.compression.FixedPoint，项目默认 15 dB）。
  - 7-1 的天线流以 P_max 为标称（静态、两端一致）；7-2x 的层符号以 1 为标称。
  - 方法与 udCompMeth：none（0，定点线格式，udIqWidth = w，由 16 bit 右移 16 − w 位）、bfp（1）、block_scaling（2）、
    mu_law（3，w = 3–15）、modulation（4，只用于 7-2x 层符号，逐 RE 星座位宽，scaler 经 SE 4 下发）。
  - 选择性发送（5、7）沿用 BFP 的块参数，只发掩码内的 RE。
SE 11 权值（表 7.7.1.2-3，bfwCompMeth 0–3）：
  - 一块 = 一层在一个 bundle 上的 K 个 TRX 复权值（关闭天线为 0）。
  - 权值须为小数（§12.4.3.3）：发送 W_tx = W / s_w，静态 s_w = √P_max（逐天线功率 ≤ P_max ⇒ 分量 ≤ 1），
    16 bit Q1.15 后再压缩；O-RU 用 Ŵ = s_w · decode(·)。
统计：EVM、削波率（16 bit 定点与压缩位宽两处饱和）、误差与输入相关 |E[e x*]| / √(E|e|² E|x|²)、跨流误差相关矩阵的最大非对角元。
功率（D06，单位平均符号能量下的平均功率）：
  - 7-1：P_j = E|x̂_j|²。
  - 7-2x：P_j = ŵ_j R_ŝ ŵ_jᴴ，R_ŝ 为重构层符号的完整相关矩阵。
  - 两者都用独立估计样本（码流同 slot 的编码器，样本数与种子记录在结果中）。
  - 超过 P_max 时，在编码前对该 PRG 的 W（或天线 IQ）共同乘 c < 1 并重新编码，核算实际增益与功率；
    不在接收端补系数。
"""

import math

import numpy as np
import torch

import common3  # noqa: F401  （把仓库根目录加入 sys.path）
from oran.compression import (FixedPoint, ModulationCompressor, decode_scaler, encode_scaler, from_blocks,
                              make_compressor, qam_unit, qam_width, to_blocks)

METH = {'none': 0, 'bfp': 1, 'block_scaling': 2, 'mu_law': 3, 'modulation': 4, 'bfp_sel': 5, 'bfp_sel_hdr': 7}
NAME = {v: k for k, v in METH.items()}


def _compressor(meth, width):
    name = NAME[meth]
    if name in ('bfp_sel', 'bfp_sel_hdr'):
        name = 'bfp'
    if name == 'none':
        return make_compressor('none', iq_width=width)
    return make_compressor(name, iq_width=width)


class BlockCodec:
    """按块（U-plane 为 12 RE，权值为 K 个 TRX）压缩复信号。meth 为 udCompMeth / bfwCompMeth 码。"""

    def __init__(self, meth, width, nominal_power, backoff_db=15.0, frac_q15=False):
        if meth == 4:
            raise ValueError('调制压缩用 ModCodec')
        self.meth, self.width = int(meth), int(width)
        self.comp = _compressor(meth, width)
        self.frac_q15 = frac_q15
        self.fp = None if frac_q15 else FixedPoint(float(nominal_power), backoff_db)

    def _to_int(self, x):
        t = torch.from_numpy(np.ascontiguousarray(x)).to(torch.complex128)
        if self.frac_q15:
            re = torch.round(t.real * 2 ** 15)
            im = torch.round(t.imag * 2 ** 15)
            clip = int(((re > 32767) | (re < -32768)).sum() + ((im > 32767) | (im < -32768)).sum())
            return torch.complex(re.clamp(-32768, 32767), im.clamp(-32768, 32767)), clip
        q, clip = self.fp.quantize(t)
        return q, clip

    def _from_int(self, xi):
        if self.frac_q15:
            return xi / 2 ** 15
        return self.fp.dequantize(xi)

    def roundtrip(self, x, block):
        """x [..., n·block] 复数 → dict(param [..., n] 或 None, iq [..., n, block, 2] 整数, x_hat, clip16, clipw)。"""
        xi, clip16 = self._to_int(x)
        blocks = to_blocks(xi, block)
        c = self.comp.compress(blocks.to(torch.float64) if blocks.dtype != torch.complex128 else blocks)
        lim = 2 ** (self.width - 1)
        clipw = int(((c.i == lim - 1) | (c.i == -lim)).sum() + ((c.q == lim - 1) | (c.q == -lim)).sum())
        y = self.comp.decompress(c).to(torch.complex128)
        x_hat = self._from_int(from_blocks(y)).numpy()
        param = None if c.param is None else c.param.numpy().astype(np.int64)
        iq = np.stack([c.i.numpy(), c.q.numpy()], -1).astype(np.int64)
        return dict(param=param, iq=iq, x_hat=x_hat, clip16=clip16, clipw=clipw, n_comp=2 * xi.numel())


class ModCodec:
    """7-2x 层符号的调制压缩（附录 A.5）。width_re / unit_re 为逐 RE 的星座位宽与幅度单位（0 = 不承载）。
    scaler_floor=True 时 modCompScaler 向下取整，保证重构幅度不超过理想值（功率不升）。"""

    def __init__(self, backoff_db=15.0, scaler_floor=False):
        self.full_scale = float(np.sqrt(0.5) * 10 ** (backoff_db / 20))
        self.scaler_floor = scaler_floor

    def roundtrip(self, x, width_re, unit_re, w_sec):
        t = torch.from_numpy(np.ascontiguousarray(x)).to(torch.complex128)
        wr = torch.from_numpy(np.asarray(width_re, np.int64))
        ur = torch.from_numpy(np.asarray(unit_re, np.float64))
        ws = torch.from_numpy(np.asarray(w_sec, np.int64))
        i, q, csf, clipped = ModulationCompressor.compress(t, ur, wr, ws)
        s = ModulationCompressor.scaler(ur, wr, self.full_scale)
        if self.scaler_floor:
            m = torch.floor(s * 2 ** 11 * torch.pow(2.0, torch.clamp(torch.ceil(-torch.log2(torch.where(s > 0, s, 1.0))) - 1, 0, 15)))
            del m
            field = encode_scaler(s)
            dec = decode_scaler(field)
            over = dec > s
            field = torch.where(over, field - 1, field)
            dec = decode_scaler(field)
        else:
            field = encode_scaler(s)
            dec = decode_scaler(field)
        y = ModulationCompressor.decompress(i, q, csf, dec, ws, wr > 0)
        x_hat = (self.full_scale * y).numpy()
        iq = np.stack([i.numpy(), q.numpy()], -1).astype(np.int64)
        return dict(iq=iq, x_hat=x_hat, clipped=clipped, scaler_field=field.numpy(), csf=csf.numpy())


def stats(x, x_hat):
    """x, x_hat：[n_stream, n] 复数。"""
    e = x_hat - x
    ex, ee = np.sum(np.abs(x) ** 2), np.sum(np.abs(e) ** 2)
    rho = [abs(np.vdot(x[k], e[k])) / math.sqrt(max(np.vdot(x[k], x[k]).real * np.vdot(e[k], e[k]).real, 1e-300))
           for k in range(x.shape[0])]
    if x.shape[0] > 1 and ee > 0:
        C = e @ e.conj().T
        d = np.sqrt(np.real(np.diag(C)))
        R = np.abs(C) / np.maximum(np.outer(d, d), 1e-300)
        off = float(np.max(R - np.diag(np.diag(R))))
    else:
        off = 0.0
    return dict(evm=float(math.sqrt(ee / ex)) if ex > 0 else 0.0, sqnr_db=float(10 * np.log10(ex / ee)) if ee > 0 else float('inf'),
                rho_err_input_max=float(max(rho)), cross_err_corr_max=off)


# ---------------------------------------------------------------- 符号、DMRS 与层网格

def qam_symbols(rng, qm, shape):
    m = int(round(math.sqrt(2 ** qm)))
    u = qam_unit(qm)
    a = 2 * rng.integers(0, m, size=shape) - (m - 1)
    b = 2 * rng.integers(0, m, size=shape) - (m - 1)
    return u * (a + 1j * b)


def dmrs_symbol(rng, n_prb, n_layers):
    """一个 DMRS 符号的 Type 1 DMRS（TS 38.211 §7.4.1.1.2 的映射）：端口 p = layer，CDM 组 g = p // 2，
    k = 4n + 2k′ + g（k′ = 0, 1），a_k = w_f(k′)·r(2n + k′)，w_f = (+1, +1)（偶端口）或 (+1, −1)（奇端口）。
    同组两端口共用同一基础序列 r（每组每符号一条）；r 取随机 QPSK，代替 §7.4.1.1.1 的 Gold 序列生成器（报告中列为简化）。
    返回 X [n_layers, n_prb·12] 与占用掩码 [n_layers, n_prb, 12]。"""
    n_sc = n_prb * 12
    X = np.zeros((n_layers, n_sc), complex)
    on = np.zeros((n_layers, n_sc), bool)
    base = {}
    for p in range(n_layers):
        g = p // 2
        if g not in base:
            m = n_sc // 2
            base[g] = (2 * rng.integers(0, 2, size=m) - 1 + 1j * (2 * rng.integers(0, 2, size=m) - 1)) / math.sqrt(2)
        k = np.arange(n_sc // 2) * 2 + g                    # 组 g 的梳状 RE；序号 i = 2n + k′
        kp = np.arange(n_sc // 2) % 2
        wf = np.where((p % 2 == 1) & (kp == 1), -1.0, 1.0)
        X[p, k] = wf * base[g]
        on[p, k] = True
    return X, on.reshape(n_layers, n_prb, 12)


def dmrs_occ_check(X, on):
    """同组两端口在每个配对单元（k′ = 0, 1 的两个 RE）上的内积的最大模（应为 0）。"""
    worst = 0.0
    n_layers = X.shape[0]
    for p in range(0, n_layers - 1, 2):
        idx = np.flatnonzero(on[p].reshape(-1))
        for i in range(0, len(idx) - 1, 2):
            pair = idx[i:i + 2]
            worst = max(worst, abs(np.vdot(X[p, pair], X[p + 1, pair])))
    return worst


def layer_grid(rng, n_layers, n_prb, tmpl, qm):
    """层资源网格 S [L, n_sym, n_prb·12]：数据 RE 为 QAM(qm)，DMRS 符号为 Type 1 DMRS（另一 CDM 组为 0）。
    返回 (S, 逐 RE 星座位宽 [L, n_sym, n_sc], 幅度单位, 数据 RE 掩码 [n_sym, n_sc], DMRS 占用 [L, n_prb, 12])。"""
    n_sc = n_prb * 12
    S = np.zeros((n_layers, tmpl.n_symbols, n_sc), complex)
    width = np.zeros((n_layers, tmpl.n_symbols, n_sc), np.int64)
    unit = np.zeros((n_layers, tmpl.n_symbols, n_sc))
    data = np.zeros((tmpl.n_symbols, n_sc), bool)
    occ = np.zeros((n_layers, n_prb, 12), bool)
    for sym in tmpl.pdsch:
        if sym in tmpl.dmrs:
            X, on = dmrs_symbol(rng, n_prb, n_layers)
            for l in range(n_layers):
                S[l, sym] = X[l]
                width[l, sym] = np.where(on[l].reshape(-1), 1, 0)
                unit[l, sym] = np.where(on[l].reshape(-1), qam_unit(2), 0.0)
                occ[l] = on[l]
        else:
            S[:, sym] = qam_symbols(rng, qm, (n_layers, n_sc))
            width[:, sym] = qam_width(qm)
            unit[:, sym] = qam_unit(qm)
            data[sym] = True
    return S, width, unit, data, occ
