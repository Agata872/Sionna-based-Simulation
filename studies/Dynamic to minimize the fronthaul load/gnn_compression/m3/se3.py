"""M3 的有效增益 SE（plan §2.2、§3；任务书 M3-01“编解码与独立验收”）。

一个 PRB b 的数据 RE（n 个），O-RU 实际发射 x̂（7-1 为重构的天线 IQ，7-2x 为 Ŵ ŝ），层符号 s（U 层，单位功率、相互独立）：
  y = X_b x̂（X = Ĥ 为估计侧、X = H 为真实侧；两侧发射信号相同），噪声 σ² 解析计入；
  G = (Y Sᴴ)(S Sᴴ)⁻¹，用完整层输入相关矩阵；残差 d = Y − G S，D_u = Σ_RE |d_u|² / (n − U)（按投影掉 U 维做自由度修正；
  残差来自非线性编解码，并非线性模型中的无偏估计）；
  SINR_u = |G_uu|² / (Σ_{v≠u} |G_uv|² + D_u + σ²)，r_b = Σ_u log2(1 + SINR_u)；状态 SE = Σ_b r_b / B（PRB 平均，D05）。
理想前传时 x̂ = W s，于是 G = X_b W、D = 0，退化为 M2 的 zf2.terms / prg_value。
se_indep：另一条显式实现，逐 RE 循环组 y、按定义累加正规方程，逐 UE 求 SINR，供交叉核对。
"""

import numpy as np


def se_prb(Xb, xhat, S, s2):
    """Xb [U, M]，xhat [M, n]，S [U, n]（同一组数据 RE）→ (r_b, dict(G, D, sinr))。"""
    Y = Xb @ xhat
    U, n = S.shape
    G = (Y @ S.conj().T) @ np.linalg.inv(S @ S.conj().T)
    d = Y - G @ S
    D = np.sum(np.abs(d) ** 2, axis=1) / max(n - U, 1)
    P = np.abs(G) ** 2
    sig = np.diag(P)
    inter = P.sum(1) - sig
    sinr = sig / (inter + D + s2)
    return float(np.sum(np.log2(1 + sinr))), dict(G=G, D=D, sinr=sinr)


def se_state(X, xhat, S, s2):
    """X [B, U, M]，xhat [B, M, n]，S [B, U, n] → 每 PRB 平均 SE 与逐 PRB 值。"""
    r = [se_prb(X[b], xhat[b], S[b], s2)[0] for b in range(X.shape[0])]
    return float(np.mean(r)), r


def se_indep(X, xhat, S, s2):
    """独立显式实现：逐 RE 循环。返回每 PRB 平均 SE。"""
    B, U, M = X.shape
    tot = 0.0
    for b in range(B):
        n = S.shape[2]
        A = np.zeros((U, U), complex)                  # Σ y s*
        R = np.zeros((U, U), complex)                  # Σ s s*
        ys = []
        for t in range(n):
            y = np.array([sum(X[b, u, j] * xhat[b, j, t] for j in range(M)) for u in range(U)])
            ys.append(y)
            for u in range(U):
                for v in range(U):
                    A[u, v] += y[u] * np.conj(S[b, v, t])
                    R[u, v] += S[b, u, t] * np.conj(S[b, v, t])
        G = np.linalg.solve(R.T, A.T).T                 # G R = A
        r = 0.0
        for u in range(U):
            res = sum(abs(ys[t][u] - sum(G[u, v] * S[b, v, t] for v in range(U))) ** 2 for t in range(n))
            Du = res / max(n - U, 1)
            sig = abs(G[u, u]) ** 2
            inter = sum(abs(G[u, v]) ** 2 for v in range(U) if v != u)
            r += np.log2(1 + sig / (inter + Du + s2))
        tot += r
    return tot / B
