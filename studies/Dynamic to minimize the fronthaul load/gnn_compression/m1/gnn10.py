"""M1 GNN v0：纯 PyTorch 的 AP–UE 二部图，两轮共享权重的消息传递（plan §2.3）。

输入特征（单个 PRB，h [U, N]，P，σ² [U]）。只经 SNR 依赖 P 与 σ²（同比缩放严格不变），
对每 UE、每 AP 的相位旋转不变，对 UE、AP 重编号等变：
  边 (n, u)：e1 SNR(dB)；e2 相对该 AP 最强 UE 的功率比(dB)；e3 相对该 UE 最强 AP 的功率比(dB)；
            e4 是否为最强映射边 u = v_n；e5/e6 cos/sin θ_nu；e7 log 幅度比 |g_nu|²/|Σ_{m: v_m=v_n} g_mu|²。
            g_nu = h_un·conj(h_{v_n n})/|h_{v_n n}| 是 AP n 服务 v_n 时 UE u 收到的复幅度（每单位 √P），
            θ_nu 是它相对同一数据流全开总幅度的相位；对 u = v_n 即信号相干叠加，θ = 0。
  AP n：a1、a2 全开 ZF 行功率 q_n 相对最大值、相对均值(dB)；a3 最强/次强功率比(dB)；a4 映射到同一 UE 的 AP 比例。
  UE u：u1 最强 SNR(dB)；u2 映射到它的 AP 比例。
结构：编码后做 rounds 轮共享权重的更新（边 ← [边, AP, UE]；AP ← [AP, 均值/最大值(边)]；UE ← [UE, 均值/最大值(边)]）。
  mix=False 为无消息传递对照：UE 状态不进任何输出，边更新只用本 AP 的状态，即每个 AP 只看自己的边（同一组输入特征）。
输出：逐 AP 激活 logit [B, N]；开放域每 AP 的 {关断, UE_1..U} logit [B, N, U+1]。
"""

import numpy as np
import torch
from torch import nn

import algos10 as al
import score10 as sc

FE, FA, FU = 7, 4, 2


FLOOR_DB = -300.0


def _db(x):
    """10·log10(x)；x ≤ 0（零信道）时取 FLOOR_DB。x > 0 时与直接取对数逐位相同。"""
    x = np.asarray(x, float)
    return np.where(x > 0, 10 * np.log10(np.where(x > 0, x, 1.0)), FLOOR_DB)


def _ratio(a, b):
    """a / b；b = 0 时取 0（随后经 _db 得到 FLOOR_DB）。"""
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def features(h, p, noise):
    """单个状态 → (e [N, U, FE], a [N, FA], u [U, FU])，float32。零信道（合法输入）时特征仍为有限数值。"""
    pw = np.abs(h) ** 2
    U, N = pw.shape
    snr_db = _db(p * pw / np.asarray(noise)[:, None])
    v = np.argmax(pw, axis=0)
    ap_max, ue_max = pw.max(0), pw.max(1)
    e1 = (snr_db - 20) / 20
    e2 = _db(_ratio(pw, ap_max[None])) / 20
    e3 = _db(_ratio(pw, ue_max[:, None])) / 20
    e4 = (np.arange(U)[:, None] == v[None]).astype(float)
    href = h[v, np.arange(N)]
    g = h * sc.mrt_phase(href)[None]
    onehot = (v[:, None] == np.arange(U)).astype(float)
    agg = g @ onehot                                              # [U, U]：agg[u, k] = Σ_{n: v_n = k} g[u, n]
    ref = agg[:, v]
    theta = np.angle(g) - np.angle(ref)
    e7 = np.clip(_db(np.abs(g) ** 2 / (np.abs(ref) ** 2 + 1e-300)) / 20, -3, 1)
    e = np.stack([e1, e2, e3, e4, np.cos(theta), np.sin(theta), e7], axis=-1).transpose(1, 0, 2)
    _, q, ok = sc.zf_scores(h, np.ones((1, N), bool), p)
    if ok[0]:
        a1 = _db(_ratio(q[0], q[0].max())) / 20
        a2 = _db(_ratio(q[0], q[0].mean())) / 20
    else:
        a1 = a2 = np.zeros(N)
    srt = np.sort(pw, axis=0)
    a3 = _db(srt[-1] / np.maximum(srt[-2], 1e-300)) / 20 if U > 1 else np.zeros(N)
    cnt = np.bincount(v, minlength=U)
    a = np.stack([a1, a2, np.minimum(a3, 3.0), cnt[v] / N], axis=-1)
    u1 = (_db(p * ue_max / np.asarray(noise)) - 20) / 20
    uu = np.stack([u1, cnt / N], axis=-1)
    return e.astype(np.float32), a.astype(np.float32), uu.astype(np.float32)


def batch_features(states, p):
    """states：[(h [U, N], noise [U]), ...]（同一 N、U）→ 三个张量。"""
    fs = [features(h, p, nz) for h, nz in states]
    return tuple(torch.from_numpy(np.stack([f[i] for f in fs])) for i in range(3))


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


class BiGNN(nn.Module):
    def __init__(self, d=64, rounds=2, mix=True):
        super().__init__()
        self.d, self.rounds, self.mix = d, rounds, mix
        self.enc_e = mlp(FE, d, d)
        self.enc_a = mlp(FA + 2 * d, d, d)
        self.enc_u = mlp(FU + 2 * d, d, d)
        self.upd_e = mlp(3 * d, d, d)
        self.upd_a = mlp(3 * d, d, d)
        self.upd_u = mlp(3 * d, d, d)
        self.head_act = mlp(d, d, 1)
        self.head_edge = mlp(3 * d, d, 1)
        self.head_off = mlp(d, d, 1)

    def forward(self, e, a, u):
        B, N, U, _ = e.shape
        E = self.enc_e(e)
        A = self.enc_a(torch.cat([a, E.mean(2), E.amax(2)], -1))
        Uh = self.enc_u(torch.cat([u, E.mean(1), E.amax(1)], -1)) if self.mix else E.new_zeros(B, U, self.d)
        for _ in range(self.rounds):
            E = E + self.upd_e(torch.cat([E, A[:, :, None].expand(-1, -1, U, -1),
                                          Uh[:, None].expand(-1, N, -1, -1)], -1))
            A = A + self.upd_a(torch.cat([A, E.mean(2), E.amax(2)], -1))
            if self.mix:
                Uh = Uh + self.upd_u(torch.cat([Uh, E.mean(1), E.amax(1)], -1))
        act = self.head_act(A).squeeze(-1)
        edge = self.head_edge(torch.cat([E, A[:, :, None].expand(-1, -1, U, -1),
                                         Uh[:, None].expand(-1, N, -1, -1)], -1)).squeeze(-1)
        return act, torch.cat([self.head_off(A), edge], -1)


def used_params(model):
    """实际参与输出的参数量（mix=False 时 UE 编码与更新不参与）。"""
    skip = () if model.mix else ('enc_u', 'upd_u')
    return sum(p.numel() for n, p in model.named_parameters() if not n.startswith(skip))


def matched_d(target, rounds=2):
    """无消息传递对照的宽度：使其实际参数量最接近 GNN（d = 64）的总参数量。"""
    best = min(range(48, 129), key=lambda d: abs(used_params(BiGNN(d, rounds, mix=False)) - target))
    return best


def loss_fn(act, open_logits, y_act, y_open=None):
    loss = nn.functional.binary_cross_entropy_with_logits(act, y_act)
    if y_open is not None:
        loss = loss - (y_open * torch.log_softmax(open_logits, -1)).sum(-1).mean()
    return loss


# ---------------------------------------------------------------- 解码（同一评分器，预算显式）

def decode_mrt(h, p, noise, act, open_logits):
    """返回 dict：prefix（主域前缀，预算 N）、thresh（主域阈值 0.5，预算 1）、
    open_argmax（开放域逐 AP argmax，预算 1）、open_prefix（开放域按开概率取前缀，预算 N），各为 assign [N]。"""
    v = al.strongest_map(h)
    s = 1 / (1 + np.exp(-act))
    out = dict(prefix=al.mrt_prefix_search(h, p, noise, s)[0], thresh=np.where(s > 0.5, v, -1))
    lo = open_logits - open_logits.max(-1, keepdims=True)
    pr = np.exp(lo) / np.exp(lo).sum(-1, keepdims=True)
    out['open_argmax'] = np.argmax(pr, -1) - 1
    best_ue = np.argmax(pr[:, 1:], -1)
    order = np.argsort(-(1 - pr[:, 0]), kind='stable')
    N = h.shape[1]
    cands = np.full((N, N), -1)
    for k in range(N):
        cands[k, order[:k + 1]] = best_ue[order[:k + 1]]
    se = al.mrt_se_batch(h, p, cands, [noise])[0]
    out['open_prefix'] = cands[int(np.argmax(se))]
    return out


def decode_zf(h, p, noise, act):
    s = 1 / (1 + np.exp(-act))
    return dict(prefix=al.zf_prefix_search(h, p, noise, s)[0], thresh=s > 0.5)
