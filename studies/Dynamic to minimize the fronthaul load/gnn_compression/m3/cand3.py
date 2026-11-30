"""M3-02 候选打分层（plan §3.1；任务书 tasks/brief_M3_02.md）：固定激活与 W 下，逐 PRB IQ 配置 / 逐 PRG 权值配置的
真实编解码重构、估计侧 SE、逐 PRB 逐天线功率与预缩放。

符号样本（所有策略共用，独立于选码）：选码样本 'sel'（1 个 slot，估计侧打分）、复核样本 'chk'（1 个 slot，估计/真实侧盲评）、
  功率样本 'pow'（N_POW = 16 个 slot，打分时的冻结功率样本）、独立功率流（128 个 slot，基种子 194，盲测复核）。
  种子均由 (用途, 布局, 噪声, 序号) 生成。数据 RE 为 Qm 阶 QAM（主对照 Qm = 6），DMRS 为 codec3.layer_grid 的 Type 1 QPSK。
7-1：天线 j 在 PRB b 上的 IQ x = c_g W_g[j] s（只发激活天线）；按 PRB 的 12 RE 成块真实编解码，标称功率 P_max。
7-2x：层符号逐 PRB 编解码（或调制压缩），各 RU 相同；权值逐 PRG、逐 RU 按 K 个 TRX 成块编解码
  （发 c_g W / √P_max 的 Q1.15 小数），x̂ = Ŵ ŝ。
功率（D06、D22）：逐 PRB、逐天线的比率估计（7-1）或二次型 diag(Ŵ (I + Δ) Ŵᴴ)（7-2x，Δ 为功率样本上逐 PRB 的
  完整层相关矩阵在重构前后的差，即压缩引起的偏差）。
  PRG 候选按 PRG 内最大比值求 c_g，使比值 ≤ 1 − m（m 为验证集冻结的裕度），c_g 改变后重新编码复核（最多 4 次收缩）。
"""

import math
import sys

import numpy as np

import common3 as cm
import codec3 as C3
import se3

sys.path.insert(0, str(cm.STUDY_DIR / 'm2'))
import env2  # noqa: E402
import zf2   # noqa: E402

M, K, U = 16, 4, 4
N_RU = M // K
S_W = math.sqrt(env2.P_MAX)
METH = {'fx': 0, 'bfp': 1, 'bs': 2, 'mu': 3, 'mod': 4}
IQ71 = [('fx', 5), ('fx', 7), ('fx', 9), ('bfp', 5), ('bfp', 7), ('bfp', 9), ('bs', 5), ('bs', 7), ('bs', 9),
        ('mu', 5), ('mu', 7), ('mu', 9), ('bfp', 12), ('fx', 16)]
IQ72 = [('mod', 0), ('bfp', 5), ('bfp', 7), ('bfp', 9), ('bfp', 12), ('fx', 16)]
W72 = [('fx', 16), ('fx', 12), ('fx', 9), ('bfp', 9), ('bfp', 7), ('bfp', 5), ('bs', 9), ('bs', 7), ('mu', 9), ('mu', 7)]
N_POW = 16


def seed(kind, d, noise, i=0):
    code = {'sel': 1, 'chk': 2, 'pow': 3, 'ind': 194}[kind]
    return np.random.default_rng([code, d, abs(int(noise)), i])


def zf_W(Hh0, mask):
    W, _, ok, _ = zf2.zf_weights(Hh0, np.asarray(mask, bool)[None], env2.P_MAX)
    if not ok[0]:
        raise ValueError('掩码秩不足')
    return W[0]


class State:
    """一个 (布局, 噪声, 激活) 的固定输入。masks：每个 PRG 一个 16 位布尔掩码。"""

    def __init__(self, d, noise, masks, T, B=4, prg=2, eps=0.0, qm=6, tmpl=None, D=None):
        import ledger3 as L
        self.d, self.noise, self.T, self.B, self.prg, self.qm = d, noise, T, B, prg, qm
        self.tmpl = tmpl or L.SlotTemplate()
        self.D = D if D is not None else env2.drop(d, M, K, U, B, eps)
        self.groups = env2.prgs(B, prg)
        self.n_prg = len(self.groups)
        self.masks = [np.asarray(m, bool) for m in masks]
        self.W = [zf_W(self.D['Hh'][g[0]], m) for g, m in zip(self.groups, self.masks)]
        self.s2 = env2.noise_mw(noise)
        self.data_syms = [s for s in self.tmpl.pdsch if s not in self.tmpl.dmrs]
        self.grid = {}

    def prg_of(self, b):
        return b // self.prg

    def layer_grid(self, kind, i=0):
        key = (kind, i)
        if key not in self.grid:
            self.grid[key] = C3.layer_grid(seed(kind, self.d, self.noise, i), U, self.B, self.tmpl, self.qm)
        return self.grid[key]

    def act_ant(self, g):
        return np.flatnonzero(self.masks[g])

    def act_ru(self, g):
        return [r for r in range(N_RU) if self.masks[g][r * K:(r + 1) * K].any()]


# ---------------------------------------------------------------- 编解码

_CODEC = {}


def ucodec(q, nominal):
    key = (q, nominal)
    if key not in _CODEC:
        _CODEC[key] = C3.ModCodec() if q[0] == 'mod' else C3.BlockCodec(METH[q[0]], q[1], nominal)
    return _CODEC[key]


def wcodec(w):
    key = ('w',) + tuple(w)
    if key not in _CODEC:
        _CODEC[key] = C3.BlockCodec(METH[w[0]], w[1], 1.0, frac_q15=True)
    return _CODEC[key]


def enc_weights(st, g, w, c):
    """PRG g 的 W 按格式 w、预缩放 c 逐 RU、逐层编码。返回 (Ŵ [M, U], 逐 RU 的编码结果)。"""
    Wh = np.zeros((M, U), complex)
    enc = {}
    for r in st.act_ru(g):
        blk = (c * st.W[g][r * K:(r + 1) * K, :]).T / S_W              # [U, K]
        if w == 'ideal':
            Wh[r * K:(r + 1) * K, :] = blk.T * S_W
            continue
        rr = wcodec(w).roundtrip(blk, K)
        Wh[r * K:(r + 1) * K, :] = rr['x_hat'].reshape(U, K).T * S_W
        enc[r] = rr
    return Wh, enc


def layer_recon(st, q, kind, i=0):
    """层符号的重构 ŝ [U, n_sym, n_sc]（各 RU 相同）及编码结果。"""
    S, width, unit, data, occ = st.layer_grid(kind, i)
    if q == 'ideal':
        return S, None
    if q[0] == 'mod':
        mc = ucodec(q, 1.0)
        out = np.zeros_like(S)
        enc = {}
        for u in range(U):
            r = mc.roundtrip(S[u], width[u], unit[u], width[u].max(axis=1, keepdims=True).clip(min=1))
            out[u] = r['x_hat']
            enc[u] = r
        return out, enc
    cod = ucodec(q, 1.0)
    r = cod.roundtrip(S.reshape(U * S.shape[1], -1), 12)
    return r['x_hat'].reshape(S.shape), r


def ant_iq(st, b, S, c):
    """7-1：PRB b 上各天线的 IQ [n_sym, M, 12]（未激活天线为 0）。"""
    g = st.prg_of(b)
    sl = slice(12 * b, 12 * b + 12)
    return np.einsum('ju,usk->sjk', c * st.W[g], S[:, :, sl])


def ant_recon(st, b, q, S, c):
    """7-1：PRB b 上激活天线的 IQ 按配置 q 编解码。返回 (x̂ [n_sym, M, 12], 编码结果, 理想 x)。"""
    x = ant_iq(st, b, S, c)
    act = st.act_ant(st.prg_of(b))
    if q == 'ideal' or len(act) == 0:
        return x, None, x
    cod = ucodec(q, env2.P_MAX)
    xa = x[:, act, :].transpose(1, 0, 2).reshape(len(act), -1)          # [n_act, n_sym·12]
    r = cod.roundtrip(xa, 12)
    xh = np.zeros_like(x)
    xh[:, act, :] = r['x_hat'].reshape(len(act), x.shape[0], 12).transpose(1, 0, 2)
    return xh, r, x


def se_prb(st, b, xh_data, S_data, which='est'):
    X = (st.D['Hh'] if which == 'est' else st.D['H'])[b]
    return se3.se_prb(X, xh_data, S_data, st.s2)[0]


def data_cols(st, arr_sym_first, b=None):
    """把 [n_sym, ..., 12] 的数据符号拼成 [..., n_data·12]。"""
    return np.concatenate([arr_sym_first[s] for s in st.data_syms], axis=-1)


# ---------------------------------------------------------------- 功率

def power71(st, q, c_by_prg, n=N_POW, kind='pow'):
    """7-1：逐 PRB、逐天线功率比 P̂/P_max [B, M]（比率估计；功率样本为 n 个 slot，逐 PRB 一次批量编解码）。"""
    out, _ = power71_full(st, q, c_by_prg, n, kind)
    return out


def power71_full(st, q, c_by_prg, n=N_POW, kind='pow', prbs=None):
    """同 power71，另返回逐 slot 比值 [n, B, M]（求标准误用）。q 可为单一配置或 RU → 配置的 dict。
    prbs：只计算这些 PRB（M3-03 起用于 50 PRB；其余行为 0/NaN，所算 PRB 的值与全算时相同）。"""
    Ss = np.stack([st.layer_grid(kind, i)[0] for i in range(n)])              # [n, U, n_sym, n_sc]
    ratio = np.zeros((st.B, M))
    per = np.full((n, st.B, M), np.nan)
    for b in (range(st.B) if prbs is None else prbs):
        g = st.prg_of(b)
        c = c_by_prg[g]
        sl = slice(12 * b, 12 * b + 12)
        x = np.einsum('ju,nusk->nsjk', c * st.W[g], Ss[:, :, :, sl])         # [n, n_sym, M, 12]
        act = st.act_ant(g)
        if len(act) == 0:
            continue
        groups = [(q, list(act))] if not isinstance(q, dict) else \
            [(qq, [j for j in act if j // K == r]) for r, qq in q.items()]
        xh = x.copy()
        for qq, ja in groups:
            if not ja or qq == 'ideal':
                continue
            cod = ucodec(qq, env2.P_MAX)
            xa = x[:, :, ja, :].transpose(2, 0, 1, 3).reshape(len(ja) * n, -1)   # [n_act·n, n_sym·12]
            r = cod.roundtrip(xa, 12)
            xh[:, :, ja, :] = r['x_hat'].reshape(len(ja), n, x.shape[1], 12).transpose(1, 2, 0, 3)
        ds = st.data_syms
        num = np.sum(np.abs(xh[:, ds]) ** 2, axis=(1, 3))                      # [n, M]
        den = np.sum(np.abs(x[:, ds]) ** 2, axis=(1, 3))
        ideal = np.sum(np.abs(c * st.W[g]) ** 2, axis=1)
        with np.errstate(invalid='ignore', divide='ignore'):
            tot = np.where(den.sum(0) > 0, num.sum(0) / np.where(den.sum(0) > 0, den.sum(0), 1), 0.0)
            per[:, b] = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan) * ideal[None] / env2.P_MAX
        ratio[b] = ideal * tot / env2.P_MAX
    return ratio, per


def layer_delta(st, q, n=N_POW, kind='pow'):
    """7-2x：逐 PRB 的压缩偏差 Δ = Ĉ_ŝ − Ĉ_s [B, U, U]（同一样本上的重构与原层相关矩阵之差，数据 RE；n 个 slot 批量编解码）。
    功率用 C_ŝ ≈ I + Δ（层符号单位功率、相互独立）：直接用样本 Ĉ_ŝ 时，非对角元的抽样误差（约 1/√样本数）
    远大于压缩噪声；比率思路只留下压缩引起的偏差，与 7-1 的比率估计同一口径。"""
    grids = [st.layer_grid(kind, i) for i in range(n)]
    S = np.stack([g_[0] for g_ in grids])                                    # [n, U, n_sym, n_sc]
    if q == 'ideal':
        return np.zeros((st.B, U, U), complex)
    if q[0] == 'mod':
        mc = ucodec(q, 1.0)
        sh = np.zeros_like(S)
        for i, (S_, width, unit, _, _) in enumerate(grids):
            for u in range(U):
                r = mc.roundtrip(S_[u], width[u], unit[u], width[u].max(axis=1, keepdims=True).clip(min=1))
                sh[i, u] = r['x_hat']
    else:
        cod = ucodec(q, 1.0)
        r = cod.roundtrip(S.reshape(n * U * S.shape[2], -1), 12)
        sh = r['x_hat'].reshape(S.shape)
    D = np.zeros((st.B, U, U), complex)
    ds = st.data_syms
    for b in range(st.B):
        sl = slice(12 * b, 12 * b + 12)
        a = sh[:, :, ds, sl].transpose(1, 0, 2, 3).reshape(U, -1)
        a0 = S[:, :, ds, sl].transpose(1, 0, 2, 3).reshape(U, -1)
        D[b] = (a @ a.conj().T - a0 @ a0.conj().T) / a.shape[1]
    return D


def power72(Wh, delta_b):
    """7-2x：一个 PRB 的逐天线功率比 diag(Ŵ (I + Δ) Ŵᴴ)/P_max [M]。"""
    C = np.eye(U) + delta_b
    return np.real(np.einsum('ju,uv,jv->j', Wh, C, Wh.conj())) / env2.P_MAX
