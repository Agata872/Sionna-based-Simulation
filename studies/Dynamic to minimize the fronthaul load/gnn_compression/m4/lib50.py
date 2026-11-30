"""M4-02 宽带（B = 50、PRG = 2，25 个 PRG）的状态输入与有限状态级激活库（任务书 tasks/brief_M4_02.md）。

- 信道、D05 共同 T：与 lib4.d05 相同的定义（整 RU 掩码域上 ZF 与 MRT 的最大理想估计值，MRT 须每个 PRG 都合法），
  T = 0.98·max_F（Σ_g 最大值）/B，B = 50。
- 每个 PRG 的掩码库：lib4.build_library（全开后向贪心链、每个链节点同数最佳一次交换、全部合法整 RU 掩码）。
- 状态级激活由每个 PRG 各取一个库掩码组成；n = Σ_g 2·|a_g|（天线-PRB），理想 SE = Σ_g v̂_g / B，RU-PRG 数 = Σ_g 活跃 RU 数。
  状态级的库是有限集合（不是库积的全部组合），由以下整数 DP 生成：
  1) n0：理想 SE ≥ T 的最小 n（按总天线-PRB 卷积的 DP，F[c] = 总代价恰为 c 时的最大理想 SE）；a0 = F[n0] 的解（最高理想 SE）；
  2) 对 Δ ∈ {0, 0.25, 0.5, 1, 2, 4, ∞}：预算 n ≤ n0 + ⌊BΔ⌋（∞ 不限）内理想 SE 最大的激活（max_{c ≤ 预算} F[c]）；
  3) 同一预算内理想 SE ≥ T 时 RU-PRG 数最少的激活（再取最少天线、最高理想 SE）：按（总天线-PRB, 总 RU-PRG）的二维 DP；
  4) 全开。去重，按 (n, 各 PRG 整数掩码元组) 排序，记录每个激活的生成来源。
  DP 的并列（理想 SE 完全相等）按 PRG 库内的整数掩码升序取先到者。各臂的最优与证书只在这个有限状态级库上成立。
- 覆盖：库内（DP 的全局最大）理想 SE < T 时，用完整天线域（每 PRG 64,839 个掩码）的理想最大值区分“候选库不可行”与“完整域不可行”。
"""

import math

import numpy as np

import common4 as cm  # noqa: F401
import env2
import lib4 as Lb
import methods2 as mt
import run_exact2 as RE
import zf2

M, K, U, PRG = 16, 4, 4, 2
N_RU = M // K
KAPPA = 0.98
TOL = 1e-9
B50 = 50
BUDGETS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, math.inf)
NEG = -np.inf


def dname(x):
    return 'inf' if math.isinf(x) else ('%g' % x)


def d05(D, groups, s2, B):
    r = Lb.d05(D, groups, s2)                       # lib4.d05 的 T 按 B = 4 归一，这里改用实际 B
    tot = r['T'] * Lb.B
    out = dict(r)
    out['T'] = tot / B
    out['se_ref_zf'] = r['se_ref_zf'] * Lb.B / B
    out['se_ref_mrt'] = None if r['se_ref_mrt'] is None else r['se_ref_mrt'] * Lb.B / B
    out['ref_d05_true'] = r['ref_d05_true'] * Lb.B / B
    out['zf_ru_reaches_T'] = bool(out['se_ref_zf'] >= out['T'] - TOL)
    return out


def ru_count(mask):
    return int(np.asarray(mask, bool).reshape(N_RU, K).any(1).sum())


def dp1(libs):
    """F[c]：总天线-PRB 恰为 c 时的最大理想 Σv；choice[g][c]：PRG g 的库下标（重建用）。"""
    G = len(libs)
    cmax = sum(int(2 * l['sizes'].max()) for l in libs)
    F = np.full(cmax + 1, NEG)
    F[0] = 0.0
    choice = []
    for l in libs:
        newF = np.full(cmax + 1, NEG)
        arg = np.full(cmax + 1, -1, np.int32)
        for o in range(len(l['keys'])):
            c, v = int(2 * l['sizes'][o]), float(l['v'][o])
            cand = np.full(cmax + 1, NEG)
            cand[c:] = F[:cmax + 1 - c] + v
            better = cand > newF
            newF[better] = cand[better]
            arg[better] = o
        F = newF
        choice.append(arg)
    return F, choice


def rebuild1(libs, choice, c):
    out = []
    for g in range(len(libs) - 1, -1, -1):
        o = int(choice[g][c])
        out.append(o)
        c -= int(2 * libs[g]['sizes'][o])
    assert c == 0
    return out[::-1]


def dp2(libs):
    """H[c, u]：总天线-PRB c、总 RU-PRG u 时的最大理想 Σv；choice[g][c, u]。"""
    cmax = sum(int(2 * l['sizes'].max()) for l in libs)
    umax = N_RU * len(libs)
    H = np.full((cmax + 1, umax + 1), NEG)
    H[0, 0] = 0.0
    choice = []
    for l in libs:
        newH = np.full_like(H, NEG)
        arg = np.full(H.shape, -1, np.int16)
        for o in range(len(l['keys'])):
            c, u, v = int(2 * l['sizes'][o]), ru_count(l['masks'][o]), float(l['v'][o])
            cand = np.full_like(H, NEG)
            cand[c:, u:] = H[:cmax + 1 - c, :umax + 1 - u] + v
            better = cand > newH
            newH[better] = cand[better]
            arg[better] = o
        H = newH
        choice.append(arg)
    return H, choice


def rebuild2(libs, choice, c, u):
    out = []
    for g in range(len(libs) - 1, -1, -1):
        o = int(choice[g][c, u])
        out.append(o)
        c -= int(2 * libs[g]['sizes'][o])
        u -= ru_count(libs[g]['masks'][o])
    assert c == 0 and u == 0
    return out[::-1]


def setup50(d, noise, B=B50, budgets=BUDGETS, extra=None):
    """extra：附加的状态级激活（每个为各 PRG 的库下标列表），只用于验收的小库。"""
    D = env2.drop(d, M, K, U, B, 0.0)
    groups = env2.prgs(B, PRG)
    s2 = env2.noise_mw(noise)
    ref = d05(D, groups, s2, B)
    T = ref['T']
    vfs = [Lb.PRGValue(D, g, s2) for g in groups]
    libs = [Lb.build_library(vf) for vf in vfs]
    F, ch1 = dp1(libs)
    thr = B * (T - TOL)
    out = dict(d=d, noise=noise, B=B, D=D, groups=groups, s2=s2, T=T, ref=ref, libs=libs, vfs=vfs)
    feas_c = np.flatnonzero(F >= thr)
    acts = {}

    def add(idx, src):
        key = tuple(int(libs[g]['keys'][o]) for g, o in enumerate(idx))
        if key not in acts:
            acts[key] = dict(idx=list(map(int, idx)), sources=[])
        acts[key]['sources'].append(src)
    if len(feas_c) == 0:
        masks, _, _ = RE.mask_table(M, U)
        ub = 0.0
        for g in groups:
            e, _, _, _ = zf2.eval_masks(D['Hh'][g], D['H'][g], masks, env2.P_MAX, [s2], 'zf', K)
            ub += float(np.max(e[0]))
        out.update(coverage='library_infeasible' if ub / B >= T - TOL else 'full_infeasible', n0=None, a0=None,
                   ub_full_domain=ub / B, lib_max=float(F[np.isfinite(F)].max()) / B, acts=[])
        return out
    n0 = int(feas_c[0])
    a0_idx = rebuild1(libs, ch1, n0)
    add(a0_idx, 'a0')
    H, ch2 = dp2(libs)
    cs = np.arange(len(F))
    for dl in budgets:
        nb = len(F) - 1 if math.isinf(dl) else min(len(F) - 1, n0 + math.floor(B * dl + 1e-12))
        ok = np.isfinite(F) & (cs <= nb)
        c_best = int(cs[ok][np.argmax(F[ok])])
        add(rebuild1(libs, ch1, c_best), f'maxse_D{dname(dl)}')
        reach = (H >= thr)
        reach[nb + 1:, :] = False
        if reach.any():
            cu = np.argwhere(reach)                                  # (c, u)
            umin = cu[:, 1].min()
            cand = cu[cu[:, 1] == umin]
            cmin = cand[:, 0].min()
            add(rebuild2(libs, ch2, int(cmin), int(umin)), f'minru_D{dname(dl)}')
    add([int(np.flatnonzero(l['keys'] == (1 << M) - 1)[0]) for l in libs], 'full')
    if extra:
        for e in extra:
            add(e, 'extra')
    lst = []
    for key, a in acts.items():
        idx = a['idx']
        n = sum(int(2 * libs[g]['sizes'][o]) for g, o in enumerate(idx))
        rid = sum(float(libs[g]['v'][o]) for g, o in enumerate(idx)) / B
        ru = sum(ru_count(libs[g]['masks'][o]) for g, o in enumerate(idx))
        lst.append(dict(keys=list(key), idx=idx, n=n, rid=rid, ru_prg=ru, sources=a['sources']))
    lst.sort(key=lambda a: (a['n'], tuple(a['keys'])))
    a0_key = tuple(int(libs[g]['keys'][o]) for g, o in enumerate(a0_idx))
    i0 = [k for k, a in enumerate(lst) if tuple(a['keys']) == a0_key][0]
    out.update(coverage='ok', n0=n0, a0=i0, acts=lst, F_max=float(F[np.isfinite(F)].max()) / B,
               a0_rid=lst[i0]['rid'])
    return out


def prg_masks(su, a):
    """状态级激活 a 的各 PRG 布尔掩码列表。"""
    return [su['libs'][g]['masks'][o] for g, o in enumerate(su['acts'][a]['idx'])]
