"""M2 GNN：天线–UE 二部图 + 同 RU 汇聚，两轮共享参数，输出逐天线激活优先级（plan §2.3）。

特征（一个 PRG：Ĥ_g [n_g, U, M]、K、P、σ²；只用估计信道；全部为幅度类量，对逐 UE/逐天线相位旋转不变，对重编号等变，
P 与 σ² 只经 SNR 进入）：
  边 (j, u)：e1 SNR_ju(dB)；e2 相对该 UE 最强天线；e3 相对该天线最强 UE；e4 全开 ZF 权值幅度 |W̃_ju|² 相对该 UE 列最大；
            e5 PRG 内频率变化 mean_{b≥1} |ĥ_b − ĥ_0|² / |ĥ_0|²（dB，单 PRB 为 0 dB 下限）。
  天线 j：a1/a2 全开 ZF 行功率 q_j 相对最大/均值；a3 杠杆值 ĥ_jᴴ G⁻¹ ĥ_j；a4 PRG 总功率相对全局最大；a5 相对本 RU 最大；
          a6 K/8；a7 该天线各边 e5 的均值。
  UE u：u1 全开 ZF 的 SNR c²/σ²(dB)；u2 最强链路 SNR(dB)。
模型：E ← E + f([E, A_j, U_u])；A ← A + g([A, mean/max_u E])；A ← A + r([A, RU 内均值 A])；U ← U + h([U, mean/max_j E])。
  mix=False 为无消息传递对照：UE 状态与 RU 汇聚都不进入输出（每根天线只用自己的边与输入特征）。
"""

import numpy as np
import torch
from torch import nn

import methods2 as mt
import zf2

FE, FA, FU = 5, 7, 2
FLOOR = -300.0


def _db(x):
    x = np.asarray(x, float)
    return np.where(x > 0, 10 * np.log10(np.where(x > 0, x, 1.0)), FLOOR)


def _ratio(a, b):
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def features(Hh_g, K, P, s2):
    H0 = Hh_g[0]
    U, M = H0.shape
    pw0 = np.abs(H0) ** 2
    pwg = (np.abs(Hh_g) ** 2).sum((0, 1))
    snr = _db(P * pw0 / s2)
    G = H0 @ np.conj(H0.T)
    ev = np.linalg.eigvalsh(G)
    ok = ev[0] > 1e-12 * max(ev[-1], 1e-300)
    if ok:
        Gi = np.linalg.inv(G)
        Wt = np.conj(H0.T) @ Gi                                   # [M, U]
        q = np.sum(np.abs(Wt) ** 2, 1)
        lev = np.real(np.einsum('uj,uv,vj->j', np.conj(H0), Gi, H0))
        c2 = P / q.max()
    else:
        Wt, q, lev, c2 = np.zeros((M, U)), np.ones(M), np.zeros(M), 0.0
    if Hh_g.shape[0] > 1:
        var = np.mean(np.abs(Hh_g[1:] - H0[None]) ** 2, 0)          # [U, M]
        e5 = np.clip(_db(_ratio(var, pw0)) / 20, -5, 2)
    else:
        e5 = np.full((U, M), -5.0)
    e1 = (snr - 20) / 20
    e2 = _db(_ratio(pw0, pw0.max(1, keepdims=True))) / 20
    e3 = _db(_ratio(pw0, pw0.max(0, keepdims=True))) / 20
    w2 = np.abs(Wt.T) ** 2                                        # [U, M]
    e4 = np.clip(_db(_ratio(w2, w2.max(1, keepdims=True))) / 20, -5, 1)
    e = np.stack([e1, e2, e3, e4, e5], -1).transpose(1, 0, 2)      # [M, U, FE]
    ru_max = pwg.reshape(M // K, K).max(1).repeat(K)
    a = np.stack([np.clip(_db(_ratio(q, q.max())) / 20, -5, 1), np.clip(_db(_ratio(q, q.mean())) / 20, -5, 2),
                  np.clip(lev, 0, 1), np.clip(_db(_ratio(pwg, pwg.max())) / 20, -5, 1),
                  np.clip(_db(_ratio(pwg, ru_max)) / 20, -5, 1), np.full(M, K / 8), e5.mean(0)], -1)
    u = np.stack([(np.clip(_db(np.full(U, c2 / s2)), -100, 200) - 20) / 20, (_db(P * pw0.max(1) / s2) - 20) / 20], -1)
    return e.astype(np.float32), a.astype(np.float32), u.astype(np.float32)


def batch(feats):
    return tuple(torch.from_numpy(np.stack([f[i] for f in feats])) for i in range(3))


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


class BiGNN2(nn.Module):
    def __init__(self, d=64, rounds=2, mix=True):
        super().__init__()
        self.d, self.rounds, self.mix = d, rounds, mix
        self.enc_e = mlp(FE, d, d)
        self.enc_a = mlp(FA + 2 * d, d, d)
        self.enc_u = mlp(FU + 2 * d, d, d)
        self.upd_e = mlp(3 * d, d, d)
        self.upd_a = mlp(3 * d, d, d)
        self.upd_r = mlp(2 * d, d, d)
        self.upd_u = mlp(3 * d, d, d)
        self.head = mlp(d, d, 1)

    def forward(self, e, a, u, K):
        B, M, U, _ = e.shape
        E = self.enc_e(e)
        A = self.enc_a(torch.cat([a, E.mean(2), E.amax(2)], -1))
        Uh = self.enc_u(torch.cat([u, E.mean(1), E.amax(1)], -1)) if self.mix else E.new_zeros(B, U, self.d)
        for _ in range(self.rounds):
            E = E + self.upd_e(torch.cat([E, A[:, :, None].expand(-1, -1, U, -1), Uh[:, None].expand(-1, M, -1, -1)], -1))
            A = A + self.upd_a(torch.cat([A, E.mean(2), E.amax(2)], -1))
            if self.mix:
                R = A.reshape(B, M // K, K, self.d).mean(2).repeat_interleave(K, dim=1)
                A = A + self.upd_r(torch.cat([A, R], -1))
                Uh = Uh + self.upd_u(torch.cat([Uh, E.mean(1), E.amax(1)], -1))
        return self.head(A).squeeze(-1)


def used_params(m):
    skip = () if m.mix else ('enc_u', 'upd_u', 'upd_r')
    return sum(p.numel() for n, p in m.named_parameters() if not n.startswith(skip))


def matched_d(target):
    return min(range(48, 160), key=lambda d: abs(used_params(BiGNN2(d, 2, False)) - target))


def decode_state(model, Hh, H, groups, K, U, P, s2, target, F='zf'):
    """一个网络状态：各 PRG 打分 → 前缀加替换候选 → 共同打分 → 状态级 DP。
    返回 dict(found, cost, masks, est, true, evals)；找不到时 found = False。"""
    M = Hh.shape[2]
    feats = [features(Hh[g], K, P, s2) for g in groups]
    with torch.no_grad():
        logits = model(*batch(feats), K).numpy()
    opts, evals, scorers = [], 0, []
    for gi, g in enumerate(groups):
        sc = mt.PRGScorer(Hh[g], H[g], P, s2, F, K)
        opts.append(mt.options_from(sc, mt.prefix_swap(logits[gi], U, M), len(g)))
        evals += sc.evals
        scorers.append(sc)
    cost, tags = mt.solve_state(opts, target)
    if cost is None:
        return dict(found=False, evals=evals)
    chosen = [opts[gi][t] for gi, t in enumerate(tags)]
    est = sum(o[1] for o in chosen)
    tru = sum(float(scorers[gi].true(o[2][None])[0]) for gi, o in enumerate(chosen))
    return dict(found=True, cost=cost, masks=[int(zf2.masks_to_keys(o[2][None])[0]) for o in chosen], est=est, true=tru,
                evals=evals)
