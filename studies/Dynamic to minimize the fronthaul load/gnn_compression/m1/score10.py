"""M1 评分器（被验收对象；验收脚本 acceptance.py 用独立的明文循环核对它）。

单个 PRB 上 h 为 [U, N]，h[u, n] 是 AP n 到 UE u 的复增益，接收功率 = P·|h|²。
  MRT（[10] 式 (13)(14)，假设 2）：AP n 服务 UE v 时 w_nv = √P_max · conj(h_vn)/|h_vn|，单 UE 用满 P_max。
  ZF（式 (15)(18)）：W̃ = H_Sᴴ (H_S H_Sᴴ)⁻¹，所有行乘 c，c² = P_max / max_n Σ_u |W̃_nu|²。
  有效幅度 A[u, v] = Σ_n h_un w_nv；信号 S_u = |A_uu|²，干扰按独立流求功率 I_u = Σ_{v≠u} |A_uv|²。
  式 (6) 的字面排版把 u′ 也放进模平方内：I_lit_u = |Σ_{v≠u} A_uv|²，只作敏感性核查。
宽带 SE_10（式 (6)–(8)）：UE u 的分配集合 B_u = 其数据流有发射的 PRB（资源掩码 alloc[b, u]），
  SE_10 = Σ_u log₂(1 + Σ_{b∈B_u} S_ub / Σ_{b∈B_u}(I_ub + σ_u²))，B_u 为空时该 UE 记 0（零信号覆盖）。
EuCNC 式 (5) 的逐 PRB 平均只作诊断：SE_prb = (1/B) Σ_b Σ_u log₂(1 + S_ub/(I_ub + σ_u²))。单 PRB 时两者相同。
功率利用率（式 (19)(20)）：κ = Σ_n Σ_b P_nb / (N·B·P_max)，分母含不服务的 AP 与全部 PRB。
"""

import numpy as np

RANK_TOL = 1e-12        # Gram 矩阵最小/最大特征值低于此比值视为秩不足


# ---------------------------------------------------------------- MRT

def mrt_phase(h):
    """conj(h)/|h|；|h| = 0 时定义为 0（零增益的服务目标不发射，见 effective_assign）。"""
    a = np.abs(h)
    return np.where(a > 0, np.conj(h) / np.where(a > 0, a, 1.0), 0.0)


def mrt_gain_table(h, p):
    """h [U, N] → G [N, U, V]：AP n 以相位共轭服务 UE v 时 UE u 收到的复幅度 √p·h_un·conj(h_vn)/|h_vn|。
    h_vn = 0 时该列为 0。"""
    ph = mrt_phase(h)                                             # [V, N]
    return np.sqrt(p) * h.T[:, :, None] * ph.T[:, None, :]


def effective_assign(h, assign):
    """把服务目标增益为零（h_{v n} = 0）的条目视为关断：assign [..., N] → 同形。
    评分、功率与 UE 资源掩码都用它，保证三者一致；随机信道下不会出现零增益，结果不变。"""
    a = np.asarray(assign)
    N = h.shape[1]
    zero = np.abs(h[np.maximum(a, 0), np.arange(N)]) == 0
    return np.where((a >= 0) & ~zero, a, -1)


def mrt_amplitudes(G, assign):
    """assign [C, N]（-1 关断，0..U-1 为服务的 UE）→ A [C, U, V]。零增益目标的列在 G 中为 0，不贡献幅度。"""
    U = G.shape[1]
    onehot = (np.asarray(assign)[:, :, None] == np.arange(U)).astype(float)
    return np.einsum('cnv,nuv->cuv', onehot, G)


def mrt_alloc(assign, U):
    """assign [C, N]（须先经 effective_assign）→ alloc [C, U]：UE 的数据流在该 PRB 上是否有 AP 发射。"""
    return (np.asarray(assign)[:, :, None] == np.arange(U)).any(1)


# ---------------------------------------------------------------- ZF

def zf_scores(h, masks, p, rank_tol=RANK_TOL):
    """h [U, N]，masks [C, N] bool → c2 [C]（不可行为 nan）、q [C, N]（未缩放 W̃ 的行功率，未激活为 0）、ok [C]。
    q_n = ||G⁻¹ h_n||²，G = Σ_{n∈S} h_n h_nᴴ（h_n 为 H 的第 n 列）。"""
    masks = np.asarray(masks, bool)
    U, N = h.shape
    outer = np.einsum('un,vn->nuv', h, np.conj(h))                # h_n h_nᴴ
    G = np.einsum('cn,nuv->cuv', masks.astype(float), outer)
    ev = np.linalg.eigvalsh(G)
    ok = (masks.sum(1) >= U) & (ev[:, 0] > rank_tol * np.maximum(ev[:, -1], 1e-300))
    Ginv = np.linalg.inv(np.where(ok[:, None, None], G, np.eye(U)))
    q = np.sum(np.abs(np.einsum('cuv,vn->cun', Ginv, h)) ** 2, axis=1) * masks
    with np.errstate(divide='ignore', invalid='ignore'):
        c2 = np.where(ok, p / q.max(1), np.nan)
    return c2, q, ok


def zf_weights(h, mask, p, rank_tol=RANK_TOL):
    """单个子集的 ZF 权值 W [N, U]（未激活行为 0）；不可行返回 None。"""
    c2, _, ok = zf_scores(h, np.asarray(mask, bool)[None], p, rank_tol)
    if not ok[0]:
        return None
    S = np.flatnonzero(mask)
    hs = h[:, S]
    W = np.zeros((h.shape[1], h.shape[0]), complex)
    W[S] = np.conj(hs.T) @ np.linalg.inv(hs @ np.conj(hs.T)) * np.sqrt(c2[0])
    return W


def zf_se_from_c2(c2, noise):
    """完美 CSI 下 ZF 的每 PRB 和速率：Σ_u log₂(1 + c²/σ_u²)；c2 为 nan 时返回 -inf。"""
    c2 = np.asarray(c2, float)
    se = np.sum(np.log2(1 + c2[..., None] / np.asarray(noise)), axis=-1)
    return np.where(np.isfinite(c2), se, -np.inf)


# ---------------------------------------------------------------- 通用

def stream_terms(A):
    """A [..., U, V] → S [..., U] = |A_uu|²，I [..., U] = Σ_{v≠u} |A_uv|²。"""
    P = np.abs(A) ** 2
    S = np.einsum('...uu->...u', P)
    return S, P.sum(-1) - S


def literal_interference(A):
    """式 (6) 字面读法：|Σ_{v≠u} A_uv|²。"""
    tot = A.sum(-1)
    diag = np.einsum('...uu->...u', A)
    return np.abs(tot - diag) ** 2


def se_prb(S, I, noise):
    """每 PRB 和速率 Σ_u log₂(1 + S/(I + σ²))，最后一维为 UE。未分配 UE 的 S = 0，贡献 0。"""
    return np.sum(np.log2(1 + S / (I + np.asarray(noise))), axis=-1)


def se10(S, I, noise, alloc):
    """[10] 式 (6)–(8)。S, I, alloc 为 [..., B, U]，noise [U]。"""
    a = np.asarray(alloc, float)
    num = np.sum(a * S, axis=-2)
    den = np.sum(a * (I + np.asarray(noise)), axis=-2)
    with np.errstate(divide='ignore', invalid='ignore'):
        per_ue = np.where(den > 0, np.log2(1 + num / den), 0.0)
    return per_ue.sum(-1)


def evaluate(h, F, actions, p, noise):
    """多 PRB 评估。h [B, U, N]；F = 'mrt' 时 actions 为 assign [B, N]，'zf' 时为 mask [B, N]。
    返回 dict：se10、se_prb（EuCNC 式 (5) 的逐 PRB 平均）、se10_literal、kappa、n_active [B]、served（B_u 非空的 UE 数）、
    S、I、alloc [B, U]、power [B, N]。ZF 不可行的 PRB 不发射，UE 在该 PRB 不计入分配。"""
    B, U, N = h.shape
    S = np.zeros((B, U))
    I = np.zeros((B, U))
    I_lit = np.zeros((B, U))
    alloc = np.zeros((B, U), bool)
    power = np.zeros((B, N))
    n_active = np.zeros(B, int)
    for b in range(B):
        if F == 'mrt':
            a = effective_assign(h[b], np.asarray(actions[b]))
            A = mrt_amplitudes(mrt_gain_table(h[b], p), a[None])[0]
            alloc[b] = mrt_alloc(a[None], U)[0]
            power[b] = np.where(a >= 0, p, 0.0)
            n_active[b] = int((a >= 0).sum())
        else:
            m = np.asarray(actions[b], bool)
            W = zf_weights(h[b], m, p)
            if W is None:
                continue
            A = h[b] @ W
            alloc[b] = True
            power[b] = np.sum(np.abs(W) ** 2, axis=1)
            n_active[b] = int(m.sum())
        S[b], I[b] = stream_terms(A)
        I_lit[b] = literal_interference(A)
    return dict(se10=float(se10(S, I, noise, alloc)), se_prb=float(se_prb(S, I, noise).mean()),
                se10_literal=float(se10(S, I_lit, noise, alloc)), kappa=float(power.sum() / (N * B * p)),
                n_active=n_active, served=int(alloc.any(0).sum()), S=S, I=I, alloc=alloc, power=power)
