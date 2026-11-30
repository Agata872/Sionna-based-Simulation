"""M1 的候选域、穷举与基线。全部按单个 PRB 决策（[10] 假设 1），h 为 [U, N]，noise 为 [U]。

MRT 候选域：
  主域（[10] 假设 2 + 3，算法 1 的域）：每个 AP 只能服务它的最强 UE v_n = argmax_u |h_un|²（该 PRB 的接收功率），
    动作是 AP 子集，2^N 个。
  开放域（假设 2）：每个 AP 关断或服务任一个 UE，(1+U)^N 个。
ZF 候选域：|S| ≥ U 且满秩的 AP 子集。
基线：
  alg1          [10] 算法 1（P_offset = 200）。第二轮的"最强 AP"门限：interp='mapped' 取映射到同一 UE 的 AP 之最（主解释），
                'global' 取该 UE 所有 AP 的最大值（studies/dynamic_split/heuristics10.py:65 的解释）。
  zf_order/alg2 [10] 算法 2：第 i 轮取各 UE 的第 i 强 AP，轮内按功率降序，已选的跳过；RAP 取去重序列的前缀。
  zf_gain_only  EuCNC §III-C 的增益筛选变体（heuristics10.zf_path 的规则）：前 U 个直接加入，之后能提高 SE 才加入。
  mrt_slr_prefix  简单排序：按信号/泄漏比 |h_{v_n n}|² / Σ_{u≠v_n}|h_un|² 降序，评估全部 N 个前缀取最好（预算 N）。
  mrt_greedy    SE 增量前向贪心（每步试所有剩余 AP，取 SE 最大者，不再提高即停）。
  zf_q_prefix   ZF 简单排序：按全开 ZF 的行功率 q_n 升序，评估长度 U..N 的前缀（预算 N−U+1）。
  zf_backward   ZF 后向贪心：从全开起每步去掉一个 AP，取 c² 最大者，不再提高即停。
  round_robin   [10] 图 10 脚注 1：每个 UE 由宽带最强 AP 服务，一个 AP 服务多个 UE 时按 PRB 轮流平分。
每个函数返回动作和评估次数（候选打分次数）。
"""

import itertools

import numpy as np

import score10 as sc

P_OFFSET = 200.0
MAX_ENUM = 1 << 16


def all_masks(N):
    if (1 << N) > MAX_ENUM:
        raise ValueError(f'N = {N} 的子集数超出穷举上限')
    return ((np.arange(1 << N)[:, None] >> np.arange(N)) & 1).astype(bool)


def strongest_map(h):
    return np.argmax(np.abs(h) ** 2, axis=0)


# ---------------------------------------------------------------- 批量打分

def mrt_se_batch(h, p, assign, noises):
    """assign [C, N] → se [K, C]（K 个噪声向量）。"""
    A = sc.mrt_amplitudes(sc.mrt_gain_table(h, p), assign)
    S, I = sc.stream_terms(A)
    return np.stack([sc.se_prb(S, I, nz) for nz in noises])


def zf_se_batch(h, p, masks, noises):
    c2, _, _ = sc.zf_scores(h, masks, p)
    return np.stack([sc.zf_se_from_c2(c2, nz) for nz in noises])


# ---------------------------------------------------------------- 穷举

def exhaustive_mrt_main(h, p, noises):
    """主域穷举。返回 masks [2^N, N]、assign [2^N, N]、se [K, 2^N]。"""
    masks = all_masks(h.shape[1])
    assign = np.where(masks, strongest_map(h)[None], -1)
    return masks, assign, mrt_se_batch(h, p, assign, noises)


def open_assignments(N, U):
    if (U + 1) ** N > MAX_ENUM:
        raise ValueError(f'开放域 (1+U)^N = {(U + 1) ** N} 超出穷举上限')
    return np.array(list(itertools.product(range(-1, U), repeat=N)), dtype=int)


def exhaustive_mrt_open(h, p, noises):
    assign = open_assignments(h.shape[1], h.shape[0])
    return assign, mrt_se_batch(h, p, assign, noises)


def exhaustive_zf(h, p, noises):
    masks = all_masks(h.shape[1])
    masks = masks[masks.sum(1) >= h.shape[0]]
    return masks, zf_se_batch(h, p, masks, noises)


# ---------------------------------------------------------------- MRT 基线

def alg1(h, p, noise, interp='mapped', p_offset=P_OFFSET):
    pw = np.abs(h) ** 2
    U, N = pw.shape
    v = np.argmax(pw, axis=0)
    srt = np.sort(pw, axis=0)
    ratio = srt[-1] / np.maximum(srt[-2], 1e-300) if U > 1 else np.ones(N)
    order = np.argsort(-ratio, kind='stable')
    if interp == 'mapped':
        strongest = np.array([pw[u, v == u].max() if np.any(v == u) else np.inf for u in range(U)])
    elif interp == 'global':
        strongest = pw.max(axis=1)
    else:
        raise ValueError(interp)
    G = sc.mrt_gain_table(h, p)
    A = np.zeros((U, U), complex)
    sel = np.zeros(N, bool)
    has = np.zeros(U, bool)
    for n in order:                                             # 循环 1（零增益的 AP 不能服务，跳过）
        if pw[v[n], n] > 0 and not has[v[n]]:
            has[v[n]] = True
            sel[n] = True
            A[:, v[n]] += G[n, :, v[n]]
    evals = 1
    cur = sc.se_prb(*sc.stream_terms(A), noise)
    for n in order:                                             # 循环 2
        if sel[n] or pw[v[n], n] == 0 or pw[v[n], n] * p_offset < strongest[v[n]]:
            continue
        At = A.copy()
        At[:, v[n]] += G[n, :, v[n]]
        se = sc.se_prb(*sc.stream_terms(At), noise)
        evals += 1
        if se > cur:
            A, cur, sel[n] = At, se, True
    return np.where(sel, v, -1), evals


def mrt_all_on(h):
    return strongest_map(h), 0


def prefix_candidates(order, N):
    """按 order 的前缀（长度 1..N）→ masks [N, N]。"""
    masks = np.zeros((N, N), bool)
    for k in range(N):
        masks[k, order[:k + 1]] = True
    return masks


def mrt_prefix_search(h, p, noise, scores):
    """按分数降序取前缀（主域），返回最好的 assign 与评估次数 N。"""
    N = h.shape[1]
    masks = prefix_candidates(np.argsort(-np.asarray(scores), kind='stable'), N)
    assign = np.where(masks, strongest_map(h)[None], -1)
    se = mrt_se_batch(h, p, assign, [noise])[0]
    return assign[int(np.argmax(se))], N


def slr_scores(h):
    pw = np.abs(h) ** 2
    v = np.argmax(pw, axis=0)
    sig = pw[v, np.arange(pw.shape[1])]
    return sig / np.maximum(pw.sum(0) - sig, 1e-300)


def mrt_slr_prefix(h, p, noise):
    return mrt_prefix_search(h, p, noise, slr_scores(h))


def mrt_greedy(h, p, noise):
    U, N = h.shape
    v = strongest_map(h)
    G = sc.mrt_gain_table(h, p)
    A = np.zeros((U, U), complex)
    sel = np.zeros(N, bool)
    cur, evals = 0.0, 0
    while True:
        cand = np.flatnonzero(~sel)
        if len(cand) == 0:
            break
        At = np.repeat(A[None], len(cand), 0)
        At[np.arange(len(cand)), :, v[cand]] += G[cand, :, v[cand]]
        se = sc.se_prb(*sc.stream_terms(At), noise)
        evals += len(cand)
        j = int(np.argmax(se))
        if se[j] <= cur:
            break
        cur, A = se[j], At[j]
        sel[cand[j]] = True
    return np.where(sel, v, -1), evals


def round_robin(hB):
    """hB [B, U, N] → assign [B, N]。UE 的最强 AP 按各 PRB 平均的 |h|² 取。"""
    B, U, N = hB.shape
    best = np.argmax(np.mean(np.abs(hB) ** 2, axis=0), axis=1)
    assign = -np.ones((B, N), int)
    for n in np.unique(best):
        ues = np.flatnonzero(best == n)
        for b in range(B):
            assign[b, n] = ues[b % len(ues)]
    return assign


# ---------------------------------------------------------------- ZF 基线

def zf_order(h):
    pw = np.abs(h) ** 2
    U, N = pw.shape
    rank = np.argsort(-pw, axis=1, kind='stable')
    order, seen = [], set()
    for i in range(N):
        cand = sorted([(pw[u, rank[u, i]], int(rank[u, i])) for u in range(U)], key=lambda t: -t[0])
        for _, n in cand:
            if n not in seen:
                seen.add(n)
                order.append(n)
    return np.array(order)


def alg2(h, rap):
    m = np.zeros(h.shape[1], bool)
    m[zf_order(h)[:rap]] = True
    return m, 0


def zf_rap_curve(h, p, noise):
    """算法 2 全部前缀（长度 U..N）的 SE [N-U+1]。"""
    U, N = h.shape
    masks = prefix_candidates(zf_order(h), N)[U - 1:]
    return zf_se_batch(h, p, masks, [noise])[0]


def zf_all_on(N):
    return np.ones(N, bool), 0


def zf_gain_only(h, p, noise):
    U, N = h.shape
    serving, cur, evals = [], -np.inf, 0
    for n in zf_order(h):
        trial = serving + [int(n)]
        if len(trial) < U:
            serving = trial
            continue
        m = np.zeros(N, bool)
        m[trial] = True
        se = zf_se_batch(h, p, m[None], [noise])[0, 0]
        evals += 1
        if len(serving) < U or se > cur:
            serving, cur = trial, se
    m = np.zeros(N, bool)
    m[serving] = True
    return m, evals


def zf_prefix_search(h, p, noise, scores):
    """按分数降序，评估长度 U..N 的前缀（预算 N−U+1），返回最好的可行 mask。"""
    U, N = h.shape
    masks = prefix_candidates(np.argsort(-np.asarray(scores), kind='stable'), N)[U - 1:]
    se = zf_se_batch(h, p, masks, [noise])[0]
    return masks[int(np.argmax(se))], len(masks)


def zf_q_prefix(h, p, noise):
    _, q, ok = sc.zf_scores(h, np.ones((1, h.shape[1]), bool), p)
    if not ok[0]:
        return zf_all_on(h.shape[1])[0], 1
    return zf_prefix_search(h, p, noise, -q[0])


def zf_backward(h, p, noise):
    U, N = h.shape
    m = np.ones(N, bool)
    cur = zf_se_batch(h, p, m[None], [noise])[0, 0]
    evals = 1
    while m.sum() > U:
        act = np.flatnonzero(m)
        cand = np.repeat(m[None], len(act), 0)
        cand[np.arange(len(act)), act] = False
        se = zf_se_batch(h, p, cand, [noise])[0]
        evals += len(act)
        j = int(np.argmax(se))
        if not se[j] > cur:
            break
        cur, m = se[j], cand[j]
    return m, evals
