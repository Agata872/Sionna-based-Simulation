"""M2 评分器：PRG 内固定权值的 ZF/MRT、按 PRG 打分、精确枚举、状态级 DP（被验收对象）。

ZF（扩展稿式 (zf)(norm)，D06）：激活集 S，PRG 参考 PRB（第一个 PRB）的估计 Ĥ0 产生
  W̃ = Ĥ0_Sᴴ (Ĥ0_S Ĥ0_Sᴴ)⁻¹（未激活行为 0），q_j = Σ_u |W̃_ju|²，W = c W̃，c² = P_max / max_j q_j（逐天线上限；
  总预算 Σ_j p_j ≤ |S| P_max 由逐天线上限蕴含）。秩判据：Gram 特征值比 ≤ 1e-12 为不可行。
MRT（原稿式 (mrt) + D06）：RU n 服务 v_n = argmax_u ‖ĥ_{u n}‖²（全组 K 根天线、PRG 参考 PRB 的估计信道），
  激活天线上 w = sqrt(P_max) ĥ*_{v n, S} / max_{k∈S} |ĥ_{v n k}|（方向不变，最强激活端口恰为 P_max）。
  每个 PRB 须覆盖全部 U 个 UE（每 UE 至少一个活跃 RU 服务），否则该激活不合法。
打分：PRB b 上 A_b = X_b W（X = Ĥ 为估计侧，X = H 为真实侧），S_u = |A_uu|²，I_u = Σ_{v≠u}|A_uv|²，
  r_b = Σ_u log2(1 + S_u/(I_u + σ²))；PRG 的值 = Σ_{b∈PRG} r_b；状态 SE = Σ_b r_b / B（PRB 平均 Shannon，D05）。
状态级 DP：每个 PRG g 的选项（成本 c_g = n_g·m，值 v_g），最小化 Σ c_g 使 Σ v_g ≥ B·T。成本为整数，精确。
"""

import itertools

import numpy as np

RANK_TOL = 1e-12


def all_masks(M, U):
    keys = np.arange(1, 1 << M, dtype=np.int64)
    bits = ((keys[:, None] >> np.arange(M)) & 1).astype(bool)
    keep = bits.sum(1) >= U
    return bits[keep], keys[keep]


def is_ru_level(masks, K):
    per = masks.reshape(len(masks), -1, K).sum(2)
    return np.all((per == 0) | (per == K), axis=1)


def masks_to_keys(masks):
    return (masks.astype(np.int64) << np.arange(masks.shape[1], dtype=np.int64)).sum(1)


# ---------------------------------------------------------------- ZF

def zf_weights(H0, masks, P, rank_tol=RANK_TOL):
    """H0 [U, M]，masks [C, M] → W [C, M, U]，c2 [C]（不可行 nan），ok [C]，q [C, M]（未缩放行功率）。"""
    masks = np.asarray(masks, bool)
    U = H0.shape[0]
    outer = np.einsum('uj,vj->juv', H0, np.conj(H0))
    G = np.einsum('cj,juv->cuv', masks.astype(float), outer)
    ev = np.linalg.eigvalsh(G)
    ok = (masks.sum(1) >= U) & (ev[:, 0] > rank_tol * np.maximum(ev[:, -1], 1e-300))
    Ginv = np.linalg.inv(np.where(ok[:, None, None], G, np.eye(U)))
    Wt = masks[:, :, None] * np.einsum('uj,cuv->cjv', np.conj(H0), Ginv)
    q = np.sum(np.abs(Wt) ** 2, axis=2)
    with np.errstate(divide='ignore', invalid='ignore'):
        c2 = np.where(ok, P / q.max(1), np.nan)
    W = Wt * np.sqrt(np.where(ok, c2, 0.0))[:, None, None]
    return W, c2, ok, q


# ---------------------------------------------------------------- MRT

def mrt_mapping(H0, K):
    """每个 RU 服务的 UE：argmax_u ‖ĥ_{u n}‖²（全组天线）。H0 [U, M] → [N]。"""
    U, M = H0.shape
    return np.argmax((np.abs(H0) ** 2).reshape(U, M // K, K).sum(2), axis=0)


def mrt_weights(H0, masks, K, P):
    """→ W [C, M, U]，legal [C]（每 UE 至少一个活跃 RU 服务）。"""
    masks = np.asarray(masks, bool)
    U, M = H0.shape
    N = M // K
    v = mrt_mapping(H0, K)
    hv = H0[np.repeat(v, K), np.arange(M)]                        # 每根天线所在 RU 服务 UE 的信道 [M]
    a = np.abs(hv)
    act_a = masks * a[None]                                       # [C, M]
    amax = act_a.reshape(len(masks), N, K).max(2)                 # 每 RU 激活端口的最大幅度 [C, N]
    scale = np.where(amax > 0, np.sqrt(P) / np.where(amax > 0, amax, 1.0), 0.0)
    wv = masks * np.conj(hv)[None] * np.repeat(scale, K, axis=1)  # [C, M]
    W = np.zeros((len(masks), M, U), complex)
    W[:, np.arange(M), np.repeat(v, K)] = wv
    ru_on = masks.reshape(len(masks), N, K).any(2)                # [C, N]
    served = np.zeros((len(masks), U), bool)
    for n in range(N):
        served[:, v[n]] |= ru_on[:, n]
    return W, served.all(1)


# ---------------------------------------------------------------- 打分

def terms(X, W):
    """X [n_g, U, M]（PRG 内各 PRB 的信道），W [C, M, U] → S, I [C, n_g, U]。"""
    A = np.einsum('buj,cjv->cbuv', X, W)
    Pw = np.abs(A) ** 2
    S = np.einsum('cbuu->cbu', Pw)
    return S, Pw.sum(-1) - S


def prg_value(S, I, sigma2):
    """PRG 内 Σ_b Σ_u log2(1 + S/(I + σ²)) → [C]。"""
    return np.sum(np.log2(1 + S / (I + sigma2)), axis=(1, 2))


def eval_masks(Hh_g, H_g, masks, P, sigma2s, F='zf', K=None):
    """一个 PRG 上一组掩码的估计侧与真实侧值。返回 est [len(sigma2s), C]、true [同]、ok [C]、power [C, M]。"""
    if F == 'zf':
        W, c2, ok, _ = zf_weights(Hh_g[0], masks, P)
    else:
        W, ok = mrt_weights(Hh_g[0], masks, K, P)
    Se, Ie = terms(Hh_g, W)
    St, It = terms(H_g, W)
    est = np.stack([np.where(ok, prg_value(Se, Ie, s2), -np.inf) for s2 in sigma2s])
    tru = np.stack([np.where(ok, prg_value(St, It, s2), -np.inf) for s2 in sigma2s])
    return est, tru, ok, np.sum(np.abs(W) ** 2, axis=2)


def best_per_size(values, sizes, M):
    """values [K, C]，sizes [C] → best [K, M+1]（无候选为 -inf）、arg [K, M+1]（-1）。"""
    Kn = values.shape[0]
    best = np.full((Kn, M + 1), -np.inf)
    arg = np.full((Kn, M + 1), -1, dtype=np.int64)
    for m in np.unique(sizes):
        idx = np.flatnonzero(sizes == m)
        j = idx[np.argmax(values[:, idx], axis=1)]
        v = values[np.arange(Kn), j]
        ok = np.isfinite(v)
        best[ok, m] = v[ok]
        arg[ok, m] = j[ok]
    return best, arg


# ---------------------------------------------------------------- 状态级 DP

def dp_min_cost(options, target):
    """options：每个 PRG 一个 [(cost:int, value:float, tag), ...]；最小化 Σcost 使 Σvalue ≥ target。
    返回 (min_cost, [每 PRG 选中的 tag]) 或 (None, None)（候选无法达标）。"""
    best = {0: (0.0, [])}
    for opts in options:
        nxt = {}
        for c0, (v0, tags) in best.items():
            for c, v, tag in opts:
                if not np.isfinite(v):
                    continue
                cc, vv = c0 + c, v0 + v
                if cc not in nxt or vv > nxt[cc][0]:
                    nxt[cc] = (vv, tags + [tag])
        best = nxt
    feas = sorted(c for c, (v, _) in best.items() if v >= target - 1e-9)
    if not feas:
        return None, None
    return feas[0], best[feas[0]][1]


def brute_min_cost(options, target):
    """独立核对：全部组合穷举。"""
    best = None
    for combo in itertools.product(*options):
        if not all(np.isfinite(o[1]) for o in combo):
            continue
        if sum(o[1] for o in combo) >= target - 1e-9:
            c = sum(o[0] for o in combo)
            best = c if best is None or c < best else best
    return best


def milp_min_cost(options, target):
    """独立核对：scipy.optimize.milp 的多选背包。"""
    from scipy.optimize import Bounds, LinearConstraint, milp
    flat = [(g, c, v) for g, opts in enumerate(options) for c, v, _ in opts if np.isfinite(v)]
    n = len(flat)
    cost = np.array([c for _, c, _ in flat], float)
    val = np.array([v for _, _, v in flat])
    A_eq = np.zeros((len(options), n))
    for i, (g, _, _) in enumerate(flat):
        A_eq[g, i] = 1
    cons = [LinearConstraint(A_eq, 1, 1), LinearConstraint(val[None], target - 1e-9, np.inf)]
    r = milp(cost, constraints=cons, integrality=np.ones(n), bounds=Bounds(0, 1))
    return None if r.x is None else int(round(r.fun))
