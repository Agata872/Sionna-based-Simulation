"""M4 状态输入（plan §7.1–7.2；任务书 tasks/brief_M4_01.md）。

一个状态 = (布局 d, 噪声)：B = 4、PRG = 2、M = 16、K = 4、U = 4、完美 CSI（ε = 0，Ĥ ≡ H）。
- D05 共同目标：每个 PRG 在整 RU 掩码域（15 个）上取 ZF 与 MRT 的最大理想估计值，跨 PRG 求和；MRT 须每个 PRG 都合法；
  T = 0.98·max_F（Σ_g 最大值）/B。与 m3/act50.layout_job 的定义逐项相同（只算一个噪声档）。
- 候选库（每个 PRG，选码前、只用估计 CSI 的理想前传 PRG 值 v̂_g）：
  1) 全开后向贪心链：每步删去使 v̂_g 最大的一根天线，并列取整数掩码最小者，记录 |S| = 16 … U 的每个节点；
  2) 每个链节点（|S| < 16）的一次交换（换出一根激活、换入一根未激活）中 v̂_g 最大的不同掩码，并列取整数掩码最小者；
  3) 全部合法整 RU 掩码。
  三者并集、去重，按整数掩码升序排列（固定掩码顺序）。全开与链尾（最小 n）恒在库中。
- 激活 a = (a_0, a_1)，n(a) = Σ_g |g|·|a_g|（天线-PRB），理想前传 SE = (v̂_0 + v̂_1)/B。
  n0 = 库内理想前传达 T 的最小 n；a0 = 其中理想 SE 最大者，并列取 (key_0, key_1) 字典序最小。
- 覆盖：库内无理想达标激活时，在完整天线域（每 PRG 64,839 个掩码）上求 Σ_g max v̂_g，
  ≥ B·T 记为“候选库不可行”，否则“完整域不可行”。
"""

import numpy as np

import common4 as cm  # noqa: F401  （设置 sys.path）
import env2
import methods2 as mt
import run_exact2 as RE
import zf2

M, K, U, B, PRG = 16, 4, 4, 4, 2
N_RU = M // K
KAPPA = 0.98
TOL = 1e-9
POW2 = (1 << np.arange(M)).astype(np.int64)


def keys_of(masks):
    return (np.asarray(masks, np.int64) * POW2).sum(-1)


def mask_of(key):
    return ((int(key) >> np.arange(M)) & 1).astype(bool)


def d05(D, groups, s2):
    ru_masks = mt.ru_level_masks(M, K, U)
    ref_zf = ref_zf_true = 0.0
    ref_m = []
    mrt_ok = []
    for g in groups:
        e, t, _, _ = zf2.eval_masks(D['Hh'][g], D['H'][g], ru_masks, env2.P_MAX, [s2], 'zf', K)
        j = int(np.argmax(e[0]))
        ref_zf += float(e[0][j])
        ref_zf_true += float(t[0][j])
        em, tm, okm, _ = zf2.eval_masks(D['Hh'][g], D['H'][g], ru_masks, env2.P_MAX, [s2], 'mrt', K)
        mrt_ok.append(bool(np.any(okm)))
        jm = int(np.argmax(em[0]))
        ref_m.append((float(em[0][jm]), float(tm[0][jm])))
    mrt_legal = all(mrt_ok)
    ref_mrt = sum(x[0] for x in ref_m) if mrt_legal else None
    F_ref = 'mrt' if (mrt_legal and ref_mrt > ref_zf) else 'zf'
    target = KAPPA * (ref_mrt if F_ref == 'mrt' else ref_zf)
    return dict(T=target / B, F_ref=F_ref, mrt_legal=mrt_legal, se_ref_zf=ref_zf / B,
                se_ref_mrt=None if ref_mrt is None else ref_mrt / B,
                ref_d05_true=(sum(x[1] for x in ref_m) if F_ref == 'mrt' else ref_zf_true) / B,
                zf_ru_reaches_T=bool(ref_zf / B >= target / B - TOL))


class PRGValue:
    """一个 PRG 的理想前传估计值 v̂_g（与真实侧值），按整数掩码缓存。"""

    def __init__(self, D, g, s2):
        self.Hh, self.H, self.s2 = D['Hh'][g], D['H'][g], s2
        self.cache = {}

    def __call__(self, masks, which='est'):
        masks = np.atleast_2d(np.asarray(masks, bool))
        keys = keys_of(masks)
        new = [i for i, k in enumerate(keys) if int(k) not in self.cache]
        if new:
            e, t, ok, _ = zf2.eval_masks(self.Hh, self.H, masks[new], env2.P_MAX, [self.s2], 'zf', K)
            for a, i in enumerate(new):
                self.cache[int(keys[i])] = (float(e[0, a]), float(t[0, a]))
        idx = 0 if which == 'est' else 1
        return np.array([self.cache[int(k)][idx] for k in keys])


def best_of(masks, vals):
    """v 最大、并列取整数掩码最小者的下标；全为 -inf 时返回 None。"""
    if not np.isfinite(vals).any():
        return None
    top = np.flatnonzero(vals == vals.max())
    return int(top[np.argmin(keys_of(masks[top]))])


def greedy_chain(vf):
    cur = np.ones(M, bool)
    chain = [cur.copy()]
    while cur.sum() > U:
        act = np.flatnonzero(cur)
        cand = np.repeat(cur[None], len(act), 0)
        cand[np.arange(len(act)), act] = False
        j = best_of(cand, vf(cand))
        if j is None:
            break
        cur = cand[j]
        chain.append(cur.copy())
    return chain


def best_swap(node, vf):
    act, ina = np.flatnonzero(node), np.flatnonzero(~node)
    if len(ina) == 0:
        return None
    cand = np.repeat(node[None], len(act) * len(ina), 0)
    r = np.arange(len(cand))
    cand[r, np.repeat(act, len(ina))] = False
    cand[r, np.tile(ina, len(act))] = True
    j = best_of(cand, vf(cand))
    return None if j is None else cand[j]


def build_library(vf):
    chain = greedy_chain(vf)
    src = {}
    for m in chain:
        src.setdefault(int(keys_of(m)), set()).add('chain')
    swaps = []
    for m in chain[1:]:
        s = best_swap(m, vf)
        if s is not None:
            swaps.append(s)
            src.setdefault(int(keys_of(s)), set()).add('swap')
    ru = mt.ru_level_masks(M, K, U)
    v_ru = vf(ru)
    for m, v in zip(ru, v_ru):
        if np.isfinite(v):
            src.setdefault(int(keys_of(m)), set()).add('ru')
    keys = np.array(sorted(src), np.int64)
    masks = np.array([mask_of(k) for k in keys])
    v = vf(masks)
    keep = np.isfinite(v)
    keys, masks, v = keys[keep], masks[keep], v[keep]
    return dict(keys=keys, masks=masks, sizes=masks.sum(1).astype(int), v=v, v_true=vf(masks, 'true'),
                src=[sorted(src[int(k)]) for k in keys], chain=[int(x) for x in keys_of(np.array(chain))],
                swaps=[int(x) for x in keys_of(np.array(swaps))] if swaps else [])


def setup(d, noise, allowed=None, libs=None):
    """allowed：[L0, L1] 布尔矩阵，限定激活域（验收用的小域）；libs：外部给定的候选库（验收）。"""
    D = env2.drop(d, M, K, U, B, 0.0)
    groups = env2.prgs(B, PRG)
    s2 = env2.noise_mw(noise)
    ref = d05(D, groups, s2)
    T = ref['T']
    vfs = [PRGValue(D, g, s2) for g in groups]
    lib = libs if libs is not None else [build_library(vf) for vf in vfs]
    s0, s1 = lib[0]['sizes'], lib[1]['sizes']
    n = 2 * (s0[:, None] + s1[None, :])
    Rid = (lib[0]['v'][:, None] + lib[1]['v'][None, :]) / B
    if allowed is None:
        allowed = np.ones(n.shape, bool)
    feas = (Rid >= T - TOL) & allowed
    out = dict(d=d, noise=noise, D=D, groups=groups, s2=s2, T=T, ref=ref, lib=lib, n=n, Rid=Rid, allowed=allowed,
               ideal_feasible=feas, vfs=vfs)
    if feas.any():
        n0 = int(n[feas].min())
        tie = feas & (n == n0)
        cand = np.argwhere(tie)                       # 已按 (i, j) 字典序
        r = Rid[tie]
        best = np.flatnonzero(r == r.max())
        i0, j0 = (int(x) for x in cand[best[0]])
        out.update(coverage='ok', n0=n0, a0=(i0, j0), n_tie=int(tie.sum()))
    else:
        masks, _, _ = RE.mask_table(M, U)
        ub = 0.0
        for g in groups:
            e, _, _, _ = zf2.eval_masks(D['Hh'][g], D['H'][g], masks, env2.P_MAX, [s2], 'zf', K)
            ub += float(np.max(e[0]))
        lib_max = float(Rid[allowed].max()) if allowed.any() else -np.inf
        out.update(coverage='library_infeasible' if ub / B >= T - TOL else 'full_infeasible', n0=None, a0=None,
                   n_tie=0, ub_full_domain=ub / B, lib_max=lib_max)
    return out


def m2_greedy_cost(su):
    """对照：M2/M3 主激活（methods2.greedy_back 链 + 状态级 DP）的最少天线-PRB 数（同一 T）。"""
    D, s2 = su['D'], su['s2']
    opts = []
    for g in su['groups']:
        sc = mt.PRGScorer(D['Hh'][g], D['H'][g], env2.P_MAX, s2, 'zf', K)
        opts.append(mt.options_from(sc, mt.greedy_back(sc, M, U), len(g)))
    cost, tags = mt.solve_state(opts, B * su['T'])
    if cost is None:
        return None, None
    return int(cost), [int(keys_of(opts[g][t][2])) for g, t in enumerate(tags)]


def ru_code71(m0, m1, r):
    """7-1：RU r 的天线 PRG 归属码 Σ_k (m0 + 2·m1)·4^k ∈ [0, 255]（k 为 RU 内序号）。"""
    sl = slice(r * K, (r + 1) * K)
    p = m0[..., sl].astype(int) + 2 * m1[..., sl].astype(int)
    return (p * (4 ** np.arange(K))).sum(-1)


def ru_code72(m0, m1, r):
    """7-2x：RU r 在两个 PRG 是否有激活天线的码 a0 + 2·a1 ∈ [0, 3]（SE 11 按全 TRX 计，账单只取决于 RU 级图样）。"""
    sl = slice(r * K, (r + 1) * K)
    return m0[..., sl].any(-1).astype(int) + 2 * m1[..., sl].any(-1).astype(int)
