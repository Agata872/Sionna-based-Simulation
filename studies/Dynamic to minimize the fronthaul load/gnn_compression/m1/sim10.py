"""M1：[10]（Girycki 等，IEEE TWC 23(5), 2024）单天线 AP、逐 PRB 场景的布局、信道与噪声。

原文参数（references/twc.pdf 第 8 页图 5 参数表）：密集城区微小区，64 AP，间距 40 m，320 m × 277 m，
AP 功率 10 dBm（10 mW），AP 天线增益 5 dBi，载频 4 GHz，子载波 15 kHz，2 MHz（10 RB），10 UE，
满缓冲，1 TTI，静止，完整 CSI，Shannon。式 (10)：P_max = AP 功率 / RB 数 = 1 mW/PRB。

原文缺失项沿用 studies/dynamic_split/cfsim.py 的有标注假设（只读，公式复制到此处，原文件未改）：
  - 六角格坐标 x = 10 + 40·c + 20·(r mod 2)，y = 17.32 + 34.64·r（cfsim.py:70–78），这里按列数、行数推广；
  - ITU-R M.2135-1 UMi 路损，二维距离，站高 10 m、UE 高 1.5 m，二维距离 ≥ 10 m（cfsim.py:96–104、112–116）；
  - UMi LOS 概率，对数正态阴影 LOS 3 dB / NLOS 4 dB，链路间独立（cfsim.py:116–122）；
  - 每链路指数 PDP 抽头模型：16 抽头、25 ns 间隔，时延扩展 LOS 49 ns / NLOS 100 ns，LOS 加 K = 9 dB 直射分量，
    每个 PRB 中心取一个频响、PRB 内平坦（cfsim.py:124–135）。
  与 cfsim 的差别：天线增益 5 dBi（cfsim 2.15 dBi），子载波 15 kHz、PRB 数按场景（cfsim 30 kHz、50 PRB），
  功率不进信道（权值里乘 P_max）。

噪声（[10] §V-F 与式 (6)）：每 UE 一个对数正态值，σ = 4.8 dB，按理论分布的线性均值归一化到标称值
  （σ_u² = 均值 · exp(s z − s²/2)，s = 4.8 ln10 / 10，与 cfsim.noise_per_ue 同式），同一 UE 的各 PRB 共用。
  原文的噪声是图 5 中 68 个外部干扰 AP 的接收功率；独立抽样丢失了它与 UE 位置的相关性（登记为偏离）。

随机数：根种子 ROOT = 20261128。场景 (N, U, B) 的布局 d 有四个独立子流
  default_rng([ROOT, N, U, B, d, k])，k = 0 UE 位置，1 LOS 与阴影，2 小尺度，3 噪声。
  所有算法、噪声档和功率口径复用同一组底层随机样本（配对）。
布局编号冻结：0–1499 训练，1500–1999 验证，2000–2499 测试。
"""

import numpy as np

ROOT = 20261128
SPLITS = {'train': range(0, 1500), 'val': range(1500, 2000), 'test': range(2000, 2500)}

FC_GHZ = 4.0
H_BS, H_UT = 10.0, 1.5
ANT_GAIN_DBI = 5.0            # [10] 图 5
SCS_HZ = 15e3                 # [10] 图 5
SPACING_M = 40.0
ROW_PITCH_M = 34.64
P_AP_MW = 10.0                # [10] 图 5：AP 功率 10 dBm
NOISE_SIGMA_DB = 4.8          # [10] §V-F

# 各 AP 数的六角格（列数, 行数）。64 = 原文 8 × 8；8 = 图 9 小网络的 4 × 2 局部格（任务书指定）；16、32 为外推。
GRIDS = {8: (4, 2), 16: (4, 4), 32: (8, 4), 64: (8, 8)}


def grid_shape(n_ap):
    if n_ap not in GRIDS:
        raise ValueError(f'未登记的 AP 数 {n_ap}')
    return GRIDS[n_ap]


def ap_positions(n_ap):
    """AP 坐标 [N, 2]（m），编号 n = r·cols + c（行优先）。"""
    cols, rows = grid_shape(n_ap)
    r, c = np.divmod(np.arange(n_ap), cols)
    return np.stack([10.0 + SPACING_M * c + 20.0 * (r % 2), 17.32 + ROW_PITCH_M * r], axis=1)


def area(n_ap):
    """UE 均匀撒点的矩形区域 (宽, 高)，64 AP 时为 (320, 277.12)。"""
    cols, rows = grid_shape(n_ap)
    return SPACING_M * cols, ROW_PITCH_M * rows


def pathloss_m2135_db(d2d, los):
    """ITU-R M.2135-1 UMi（与 cfsim._pathloss_m2135_db 同式），d 为二维距离 (m)。"""
    fc = FC_GHZ
    d_bp = 4 * (H_BS - 1) * (H_UT - 1) * fc * 1e9 / 3e8
    pl_los = np.where(d2d <= d_bp, 22.0 * np.log10(d2d) + 28.0 + 20 * np.log10(fc),
                      40 * np.log10(d2d) + 7.8 - 18 * np.log10(H_BS - 1) - 18 * np.log10(H_UT - 1)
                      + 2 * np.log10(fc))
    pl_nlos = 36.7 * np.log10(d2d) + 22.7 + 26 * np.log10(fc)
    return np.where(los, pl_los, pl_nlos)


def los_probability(d2d):
    """UMi LOS 概率（与 cfsim.drop 同式）。"""
    return np.where(d2d <= 18, 1.0, 18 / d2d + np.exp(-d2d / 36) * (1 - 18 / d2d))


def prb_freqs(n_prb, scs_hz=SCS_HZ):
    """各 PRB 中心相对载波下沿的频率 (Hz)：(12 b + 6)·SCS（与 cfsim 同式）。"""
    return (np.arange(n_prb) * 12 + 6) * scs_hz


def seed(n_ap, n_ue, n_prb, d, k):
    return np.random.default_rng([ROOT, n_ap, n_ue, n_prb, d, k])


def drop(n_ap, n_ue, n_prb, d, scs_hz=SCS_HZ, ant_gain_dbi=ANT_GAIN_DBI):
    """布局 d 的一次撒点。返回 dict：
    h [B, U, N]（复增益，单位 sqrt(mW 增益)，接收功率 = P·|h|²），beta [U, N]，los [U, N]，
    ue [U, 2]，ap [N, 2]，z [U]（噪声的标准正态数，见 noise_mw）。"""
    ap = ap_positions(n_ap)
    w, hgt = area(n_ap)
    ue = seed(n_ap, n_ue, n_prb, d, 0).uniform((0, 0), (w, hgt), size=(n_ue, 2))
    d2d = np.maximum(np.linalg.norm(ue[:, None] - ap[None], axis=-1), 10.0)
    rng_ls = seed(n_ap, n_ue, n_prb, d, 1)
    los = rng_ls.random(d2d.shape) < los_probability(d2d)
    sf = rng_ls.standard_normal(d2d.shape) * np.where(los, 3.0, 4.0)
    beta = 10 ** ((ant_gain_dbi - pathloss_m2135_db(d2d, los) - sf) / 10)
    rng_ss = seed(n_ap, n_ue, n_prb, d, 2)
    tau = np.arange(16) * 25e-9
    ds = np.where(los, 49e-9, 100e-9)[..., None]
    pdp = np.exp(-tau / ds)
    pdp /= pdp.sum(-1, keepdims=True)
    k_lin = np.where(los, 10 ** 0.9, 0.0)[..., None]
    taps = (rng_ss.standard_normal(pdp.shape) + 1j * rng_ss.standard_normal(pdp.shape)) * np.sqrt(pdp / 2)
    taps = taps * np.sqrt(1 / (1 + k_lin))
    taps[..., 0] += np.sqrt(k_lin[..., 0] / (1 + k_lin[..., 0])) * np.exp(2j * np.pi * rng_ss.random(d2d.shape))
    f = prb_freqs(n_prb, scs_hz)
    g = np.einsum('unt,bt->bun', taps, np.exp(-2j * np.pi * f[:, None] * tau[None]))
    h = np.sqrt(beta)[None] * g
    z = seed(n_ap, n_ue, n_prb, d, 3).standard_normal(n_ue)
    return dict(h=h, beta=beta, los=los, ue=ue, ap=ap, z=z)


def noise_mw(z, mean_dbm, sigma_db=NOISE_SIGMA_DB):
    """每 UE 噪声功率 (mW)：对数正态，线性均值 = 10^(mean_dbm/10)。同一 z 在各噪声档复用（配对）。"""
    s = sigma_db * np.log(10) / 10
    return 10 ** (mean_dbm / 10) * np.exp(s * np.asarray(z) - s ** 2 / 2)


def p_max_mw(n_prb_carrier):
    """式 (10)：每 AP 每 PRB 的功率上限 = AP 功率 / 载波 RB 数。"""
    return P_AP_MW / n_prb_carrier
