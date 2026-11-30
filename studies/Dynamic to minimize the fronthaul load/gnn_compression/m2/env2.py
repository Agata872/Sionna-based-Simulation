"""M2 场景：共址多天线 O-RU 的布局、大尺度、四径频选小尺度与 CSI 误差。

大尺度沿用 E8（Validation/same_total.py，只读导入其路损与 LOS 公式）：ITU-R M.2135-1 UMi（2D 距离）、UMi LOS 概率、
  对数正态阴影 LOS 3 dB / NLOS 4 dB、天线增益 2.15 dBi、站高 10 m、UE 高 1.5 m、2D 距离 ≥ 10 m；
  天线在 40 m 六角格点上（编号同 cfsim/E8：j → block, i = divmod(j, 2·n_col)；col, sub = divmod(i, 2)；row = 2·block + sub），
  RU r 由编号连续的 K 根天线组成，共址于其格点质心，β[u, r] 由 RU 内天线共享（扩展稿式 (channel)）。
  M = 16：4 × 4 格（n_col = 4），与 E8 相同；M = 32：n_col = 8、4 行（320 m × 138.56 m）；M = 64：n_col = 8、8 行（cfsim）。
  种子约定：M = 16 时 UE 位置用 default_rng([seed, d, 0])、LOS/阴影用 default_rng([seed, d, 1, K])，与 same_total.drop 相同
  （验收逐位核对 β）；M ≠ 16 时在末尾追加 M。
小尺度：四径 PDP [0.5, 0.3, 0.15, 0.05]、时延 [0, 0.1, 0.3, 0.8] µs，PRB 间隔 360 kHz（30 kHz × 12）；
  来源：Validation/cross_prb_zf/claude_holdout.py 文档（四径参数同 validate.py:27–28）。各天线、各 UE 独立 CN(0, 1) 抽头。
  H[b, u, a] = sqrt(β[u, ru(a)]) Σ_l sqrt(PDP_l) g1[l, u, a] exp(−2jπ b · 360 kHz · τ_l)；E 同式用独立的 g2（同频率相关结构）。
  g1、g2 来自 default_rng([seed, d, 2, M])，依次取 g1 实部、虚部、g2 实部、虚部，形状 (L, U, M)；与 K 无关，所以各 K 配对。
CSI（扩展稿式 (csi)）：Ĥ = (1 − ε) H + sqrt(ε (1 − ε)) E，NMSE = ε。
噪声（E8 口径）：各 UE 相同，σ² = 10^(dBm/10) mW。功率：P_max = 10 mW/天线/PRB。
PRG：分配从公共资源块 0 开始，PRG 为连续的 P' 个 PRB（与 CRB 网格对齐）；PRG 内用第一个 PRB 的 Ĥ 产生一个 W。
布局编号：根种子 20261129；训练 0–299，验证 300–499，测试 500–699；登记的追加训练流 10000–10699。
"""

import sys
from pathlib import Path

import numpy as np

VALIDATION = Path(__file__).resolve().parents[2] / 'Validation'
sys.path.insert(0, str(VALIDATION))
import same_total as st                                   # noqa: E402  E8：路损、LOS 概率（只读）

ROOT = 20261129
SPLITS = {'train': range(0, 300), 'val': range(300, 500), 'test': range(500, 700), 'train_extra': range(10000, 10700)}
P_MAX = 10.0
PDP = np.array([0.5, 0.3, 0.15, 0.05])
DELAY_S = np.array([0.0, 0.1, 0.3, 0.8]) * 1e-6
PRB_HZ = 360e3
N_COL = {16: 4, 32: 8, 64: 8}


def antenna_positions(M):
    n_col = N_COL[M]
    pos = np.zeros((M, 2))
    for j in range(M):
        block, i = divmod(j, 2 * n_col)
        col, sub = divmod(i, 2)
        row = 2 * block + sub
        pos[j] = (10.0 + st.SPACING_M * col + 20.0 * (row % 2), 17.32 + st.ROW_PITCH_M * row)
    return pos


def area(M):
    return N_COL[M] * st.SPACING_M, (M // N_COL[M]) * st.ROW_PITCH_M


def ru_sites(M, K):
    return antenna_positions(M).reshape(M // K, K, 2).mean(1)


def ru_of(M, K):
    return np.arange(M) // K


def large_scale(d, M, K, U, seed=ROOT):
    """β [U, N]（站点级）、LOS [U, N]、UE 位置 [U, 2]。"""
    tail = () if M == 16 else (M,)
    ue = np.random.default_rng([seed, d, 0, *tail]).uniform((0, 0), area(M), size=(U, 2))
    beta, los = st.large_scale(np.random.default_rng([seed, d, 1, K, *tail]), ue, ru_sites(M, K))
    return beta, los, ue


def small_scale(d, M, U, B, seed=ROOT):
    """g1、g2 的频响 [B, U, M]（未乘 β）。"""
    rng = np.random.default_rng([seed, d, 2, M])
    taps = []
    for _ in range(2):
        re = rng.standard_normal((len(PDP), U, M))
        im = rng.standard_normal((len(PDP), U, M))
        taps.append((re + 1j * im) / np.sqrt(2))
    phase = np.exp(-2j * np.pi * np.arange(B)[:, None] * PRB_HZ * DELAY_S[None])     # [B, L]
    return [np.einsum('bl,lum->bum', phase * np.sqrt(PDP)[None], g) for g in taps]


def drop(d, M, K, U, B, eps, seed=ROOT):
    """→ dict(H [B, U, M] 真信道, Hh [B, U, M] 估计, beta [U, N], los, ue)。"""
    beta, los, ue = large_scale(d, M, K, U, seed)
    f1, f2 = small_scale(d, M, U, B, seed)
    amp = np.sqrt(np.repeat(beta, K, axis=1))[None]
    H, E = amp * f1, amp * f2
    Hh = (1 - eps) * H + np.sqrt(eps * (1 - eps)) * E
    return dict(H=H, Hh=Hh, beta=beta, los=los, ue=ue)


def prgs(B, P):
    """PRG 划分（CRB 网格对齐，分配从 PRB 0 开始）：P = 1 为逐 PRB。"""
    return [list(range(s, min(s + P, B))) for s in range(0, B, P)]


def noise_mw(dbm):
    return 10 ** (dbm / 10)
