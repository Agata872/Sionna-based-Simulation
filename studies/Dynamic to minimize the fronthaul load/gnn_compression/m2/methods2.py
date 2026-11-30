"""M2 候选生成、强基线与统一打分接口。

打分接口 PRGScorer：给定掩码批，返回该 PRG 的估计侧值（策略只能用它）；真实侧值另取，只用于盲评。
  小尺度（M = 16）可用整表（全部 |S| ≥ U 掩码的估计/真实值，按位掩码查表）；大尺度按需计算并缓存。
  evals = 该 PRG 上被打分的不同掩码数（候选预算）。
基线（均只用 Ĥ；每个 PRG 产生"各成本的候选值"，再由状态级 DP 选解）：
  all_on        全部天线；
  ru_level      整 RU 掩码（2^N 个）中各成本的最大值（N ≤ 16 时完整）；
  ru_count      RU 内按 Σ_b Σ_u |ĥ|² 降序，枚举各 RU 激活数向量 k ∈ {0..K}^N（Σk ≥ U）——E6/E7 的强排序；
  ru_beam       规模用：各 RU 激活数的固定宽度 16 束搜索（从全开起每步把某个 RU 的激活数减 1，按估计值保留前 16）；
  greedy_back   逐步 SE 增益（后向）：从全开起每步删去使估计值最高的一根天线，记录整条链；
  prefix_swap   给定逐天线分数：长度 U..M 的前缀，加最靠近门限的有限替换（入 m−1↔出 m、入 m−1↔出 m+1、入 m−2↔出 m），
                每个 PRG 预算 ≤ 4 (M − U + 1)；GNN、无消息传递对照与等预算排序（功率、全开 ZF 行功率 q）共用。
"""

import itertools

import numpy as np

import zf2


class PRGScorer:
    def __init__(self, Hh_g, H_g, P, sigma2, F='zf', K=None, table=None):
        self.Hh_g, self.H_g, self.P, self.sigma2, self.F, self.K = Hh_g, H_g, P, sigma2, F, K
        self.table = table                       # (key→行号数组, est [C], true [C]) 或 None
        self.cache = {}
        M = Hh_g.shape[2]
        self.M = M
        self.pow2 = (1 << np.arange(M, dtype=np.int64))

    def keys(self, masks):
        return (np.asarray(masks, np.int64) * self.pow2).sum(1)

    def _fill(self, masks, keys):
        new = [i for i, k in enumerate(keys) if k not in self.cache]
        if not new:
            return
        sub = np.asarray(masks)[new]
        if self.table is not None:
            row, est, tru = self.table
            r = row[keys[new]]
            for i, k in enumerate(keys[new]):
                self.cache[int(k)] = (float(est[r[i]]) if r[i] >= 0 else -np.inf,
                                      float(tru[r[i]]) if r[i] >= 0 else -np.inf)
        else:
            e, t, _, _ = zf2.eval_masks(self.Hh_g, self.H_g, sub, self.P, [self.sigma2], self.F, self.K)
            for i, k in enumerate(keys[new]):
                self.cache[int(k)] = (float(e[0, i]), float(t[0, i]))

    def est(self, masks):
        keys = self.keys(masks)
        self._fill(masks, keys)
        return np.array([self.cache[int(k)][0] for k in keys])

    def true(self, masks):
        keys = self.keys(masks)
        self._fill(masks, keys)
        return np.array([self.cache[int(k)][1] for k in keys])

    @property
    def evals(self):
        return len(self.cache)


def options_from(scorer, masks, n_g):
    """候选掩码 → 各成本（n_g·|S|）的最好估计值选项 [(cost, value, mask)]。"""
    masks = np.asarray(masks, bool)
    if len(masks) == 0:
        return []
    est = scorer.est(masks)
    sizes = masks.sum(1)
    out = []
    for m in np.unique(sizes):
        idx = np.flatnonzero(sizes == m)
        j = idx[np.argmax(est[idx])]
        if np.isfinite(est[j]):
            out.append((int(n_g * m), float(est[j]), masks[j]))
    return out


def all_on(M):
    return np.ones((1, M), bool)


def ru_level_masks(M, K, U):
    N = M // K
    if N > 16:
        raise ValueError('整 RU 掩码超过 2^16，须改用预置候选')
    sel = ((np.arange(1, 1 << N)[:, None] >> np.arange(N)) & 1).astype(bool)
    masks = np.repeat(sel, K, axis=1)
    return masks[masks.sum(1) >= U]


def ru_power_order(Hh_g, K):
    """每个 RU 内按 Σ_b Σ_u |ĥ|² 降序的天线次序 [N, K]（全局编号）。"""
    p = (np.abs(Hh_g) ** 2).sum((0, 1))
    M = len(p)
    blocks = p.reshape(M // K, K)
    return np.argsort(-blocks, axis=1, kind='stable') + (np.arange(M // K) * K)[:, None]


def counts_to_masks(counts, order, M):
    counts = np.atleast_2d(counts)
    masks = np.zeros((len(counts), M), bool)
    for n in range(order.shape[0]):
        for k in range(order.shape[1]):
            masks[counts[:, n] > k, order[n, k]] = True
    return masks


def ru_count_full(Hh_g, K, U):
    M = Hh_g.shape[2]
    N = M // K
    counts = np.array(list(itertools.product(range(K + 1), repeat=N)))
    counts = counts[counts.sum(1) >= U]
    return counts_to_masks(counts, ru_power_order(Hh_g, K), M)


def ru_beam(scorer, Hh_g, K, U, width=16):
    """从全开起每层把某个 RU 的激活数减 1，按估计值保留前 width 个计数向量；返回全部探索过的掩码。"""
    M = Hh_g.shape[2]
    N = M // K
    order = ru_power_order(Hh_g, K)
    level = [tuple([K] * N)]
    seen = {level[0]}
    explored = [np.array(level[0])]
    while True:
        cand = set()
        for c in level:
            for n in range(N):
                if c[n] > 0:
                    nc = list(c)
                    nc[n] -= 1
                    if sum(nc) >= U:
                        cand.add(tuple(nc))
        cand = [c for c in cand if c not in seen]
        if not cand:
            break
        cand_arr = np.array(sorted(cand))
        val = scorer.est(counts_to_masks(cand_arr, order, M))
        keep = cand_arr[np.argsort(-val, kind='stable')[:width]]
        level = [tuple(c) for c in keep]
        seen.update(level)
        explored.extend(list(keep))
    return counts_to_masks(np.array(explored), order, M)


def greedy_back(scorer, M, U):
    """后向逐步 SE 增益：返回链上各掩码（全开 … |S| = U）。"""
    cur = np.ones(M, bool)
    chain = [cur.copy()]
    scorer.est(cur[None])
    while cur.sum() > U:
        act = np.flatnonzero(cur)
        cand = np.repeat(cur[None], len(act), 0)
        cand[np.arange(len(act)), act] = False
        v = scorer.est(cand)
        j = int(np.argmax(v))
        if not np.isfinite(v[j]):
            break
        cur = cand[j]
        chain.append(cur.copy())
    return np.array(chain)


def prefix_swap(scores, U, M):
    order = np.argsort(-np.asarray(scores), kind='stable')
    out = []
    for m in range(U, M + 1):
        base = np.zeros(M, bool)
        base[order[:m]] = True
        out.append(base)
        for i_in, i_out in ((m - 1, m), (m - 1, m + 1), (m - 2, m)):
            if 0 <= i_in < m <= i_out < M:
                s = base.copy()
                s[order[i_in]] = False
                s[order[i_out]] = True
                out.append(s)
    out = np.array(out)
    _, idx = np.unique(zf2.masks_to_keys(out), return_index=True)
    return out[np.sort(idx)]


def score_power(Hh_g):
    return (np.abs(Hh_g) ** 2).sum((0, 1))


def score_q(Hh_g, P):
    _, _, ok, q = zf2.zf_weights(Hh_g[0], np.ones((1, Hh_g.shape[2]), bool), P)
    return -q[0] if ok[0] else score_power(Hh_g)


def solve_state(option_lists, target):
    """状态级 DP：返回 (成本, 选中掩码列表) 或 (None, None)。"""
    return zf2.dp_min_cost([[(c, v, i) for i, (c, v, _) in enumerate(opts)] for opts in option_lists], target) \
        if option_lists else (None, None)
