"""DFH-20261202-02 搜索层（有限候选域；只能在库内声明最优或无解）。

1) BFP9 参考（select_reference）：每 PRG 的库为按 RU 数 n = 1…N 的理想 ZF 最佳子集（model_dfh.setup 的 lib）。
   候选 = 理想 SE 前沿（总 RU-PRG 预算的精确 DP）∪ 真实 BFP9 选码样本 SE 前沿 ∪ 段数感知 DP 的最便宜 POOL 层 ∪ 全开；
   在选码侧可行（SE ≥ T·(1 + δ)、各 PRG 功率可行）者中取线路字节最少，并列取 RU-PRG 最少、再取 SE 大；
   然后单 PRG 换库内选项的局部搜索（真实账单，严格改进才接受）。冻结得到的每 PRG 子集为 S0。
2) 固定掩码扫描（fixed_scan）：S0 上每个格式的选码侧 SE/T、功率、完整账单。
3) 嵌套加 RU（augment）：每个 PRG 只在 S0 上增加 RU；按新增 RU 数 e 保留理想值最大的超集。对给定 qmap（统一或逐 PRB）
   求选码侧可行的候选：新增 RU-PRG 数的精确 DP 前沿 ∪ 段数感知 DP 池 ∪ 全开，按线路字节取最少，再做嵌套域内的单 PRG 局部搜索。
4) 同预算换掩码（same_budget）：不嵌套，每 PRG 在 lib 的 n0−1、n0、n0+1 个 RU 中选，总 RU-PRG 等于 S0 时能否达标（诊断，分开报告）。
5) 逐 PRB 格式（perprb）：在给定激活上，起点为族内最佳统一格式 w0，每 PRB 的格式取 {w0+1, w0, w0−1, w0−2} ∩ [3, 9]；
   每个 PRG 的选项为两 PRB 的格式对（重算该 PRG 的 c、功率与 SE）。候选由按 14 字节为单位的分段感知 DP 生成
   （净荷 + 同一 eAxC 相邻 PRB 格式变化的段头；7-2x 另计 PRG 中途开始的段在下一 PRG 边界的拆分），
   最终以完整账单判定，统一起点保留在候选中，再做单 PRG 换格式对的贪心细化。
"""

import itertools

import numpy as np

import model_dfh as MD

TOL = MD.TOL
NEG = MD.NEG
PRG = MD.PRG
K = MD.K
POOL = 24
FRONTIER_MAX = 60
UNIT = 16.0


def ru_prg(subs):
    return int(sum(MD.popcount(s) for s in subs))


# ---------------------------------------------------------------- DP 工具

def dp_exact(costs, vals):
    """多选背包的精确前沿：costs[g] 整数数组，vals[g] 浮点数组（−inf = 不可选）。F[c] = 总代价恰为 c 时的最大 Σv。"""
    Cmax = int(sum(int(np.max(c)) for c in costs))
    F = np.full(Cmax + 1, NEG)
    F[0] = 0.0
    args = []
    for cg, vg in zip(costs, vals):
        newF = np.full(Cmax + 1, NEG)
        arg = np.full(Cmax + 1, -1, np.int32)
        for o, (c, v) in enumerate(zip(cg, vg)):
            if not np.isfinite(v):
                continue
            c = int(c)
            cand = np.full(Cmax + 1, NEG)
            cand[c:] = F[:Cmax + 1 - c] + v
            better = cand > newF
            newF[better] = cand[better]
            arg[better] = o
        F = newF
        args.append(arg)
    return F, args


def dp_back(costs, args, c):
    out = []
    for g in range(len(args) - 1, -1, -1):
        o = int(args[g][c])
        assert o >= 0
        out.append(o)
        c -= int(costs[g][o])
    assert c == 0
    return out[::-1]


def dp_trans(n_opts, vals, step_cost, first_cost):
    """带转移代价的 DP：选项 o 在 PRG g 的代价 = first_cost(g, o)（g = 0）或 step_cost(g, p, o)（p 为上一 PRG 的选项）。
    返回 F [n_last, Cmax+1]（末选项 o、总代价恰为 c 的最大 Σv）与回溯表。"""
    G = len(n_opts)
    cmax_g = []
    for g in range(G):
        if g == 0:
            cmax_g.append(max(first_cost(0, o) for o in range(n_opts[0])))
        else:
            cmax_g.append(max(step_cost(g, p, o) for p in range(n_opts[g - 1]) for o in range(n_opts[g])))
    Cmax = int(sum(cmax_g))
    F = np.full((n_opts[0], Cmax + 1), NEG)
    for o in range(n_opts[0]):
        if np.isfinite(vals[0][o]):
            F[o, int(first_cost(0, o))] = vals[0][o]
    args = [None]
    for g in range(1, G):
        Fn = np.full((n_opts[g], Cmax + 1), NEG)
        arg = np.full((n_opts[g], Cmax + 1), -1, np.int16)
        for o in range(n_opts[g]):
            if not np.isfinite(vals[g][o]):
                continue
            best = Fn[o]
            ao = arg[o]
            for p in range(n_opts[g - 1]):
                c = int(step_cost(g, p, o))
                cand = F[p, :Cmax + 1 - c]
                seg = best[c:]
                better = cand > seg
                seg[better] = cand[better]
                ao[c:][better] = p
            fin = np.isfinite(best)
            best[fin] += vals[g][o]
        F = Fn
        args.append(arg)
    return F, args


def dp_trans_back(F, args, o, c, step_cost, first_cost):
    G = len(args)
    out = [0] * G
    for g in range(G - 1, -1, -1):
        out[g] = int(o)
        if g == 0:
            c -= int(first_cost(0, o))
            break
        p = int(args[g][o, c])
        assert p >= 0
        c -= int(step_cost(g, p, o))
        o = p
    assert c == 0, '回溯代价不一致'
    return out


def dp_trans_pool(F, args, vstar, pool, step_cost, first_cost):
    """总代价从小到大，取 max_o F[o, c] ≥ vstar 的前 pool 层，各回溯 SE 最大的末选项。"""
    fin = F.max(0)
    lv = np.flatnonzero(fin >= vstar)
    out = []
    for c in lv[:pool]:
        o = int(np.argmax(F[:, c]))
        out.append(dp_trans_back(F, args, o, int(c), step_cost, first_cost))
    return out


# ---------------------------------------------------------------- 账单斜率（段数感知 DP 的线性化）

def slopes(split, q, B, G):
    def f(pat):
        fb, n = MD.ru_bill(split, tuple(pat), (tuple(q),) * (PRG * sum(pat)), B)
        return fb + MD.PREAMBLE_IFG * n
    a = (f([1] * G) - f([1] + [0] * (G - 1))) / max(G - 1, 1)
    h = (G + 1) // 2
    alt = [1 if g % 2 == 0 else 0 for g in range(G)]
    con = [1] * h + [0] * (G - h)
    runs = sum(alt)
    b = max(0.0, (f(alt) - f(con)) / max(runs - 1, 1))
    return a, b


def run_dp_pool(V, split, opts, real, qslope, vstar, pool):
    """opts[g]：PRG g 的子集列表；real[g]：对应的选码侧 SE（−inf = 不可行）。代价 ca·|s| + cb·|s 中不在上一 PRG 的 RU|。"""
    su = V.su
    a, b = slopes(split, qslope, su['B'], su['G'])
    ca, cb = max(1, int(round(a / UNIT))), int(round(b / UNIT))

    def first(g, o):
        return (ca + cb) * MD.popcount(opts[0][o])

    def step(g, p, o):
        s, sp = opts[g][o], opts[g - 1][p]
        return ca * MD.popcount(s) + cb * MD.popcount(s & ~sp)
    F, args = dp_trans([len(x) for x in opts], real, step, first)
    return dp_trans_pool(F, args, vstar, pool, step, first), dict(ca=ca, cb=cb, a=a, b=b)


# ---------------------------------------------------------------- 候选评价与局部搜索

def eval_cands(V, split, cands, qmap):
    su = V.su
    rows = []
    for key, src in cands.items():
        ev = V.evaluate(split, list(key), qmap)
        if not V.feasible(split, ev, qmap):
            continue
        bl = MD.bill(split, list(key), qmap, su['B'], su['N'])
        rows.append(((bl['wire'], ru_prg(key), -ev['se'], key), key, src, ev, bl))
    rows.sort(key=lambda x: x[0])
    return rows


def local_search(V, split, subs, qmap, opts, max_sweeps=6):
    """单 PRG 换库内选项（真实线路字节，严格改进才接受；并列比较 RU-PRG 数、再比较 SE）。"""
    su = V.su
    cur = list(subs)
    ev = V.evaluate(split, cur, qmap)
    bl = MD.bill(split, cur, qmap, su['B'], su['N'])
    key = (bl['wire'], ru_prg(cur), -ev['se'])
    moves = 0
    for _ in range(max_sweeps):
        improved = False
        for g in range(su['G']):
            best = None
            for s in opts[g]:
                if s == cur[g]:
                    continue
                cand = cur.copy()
                cand[g] = s
                e2 = V.evaluate(split, cand, qmap)
                if not V.feasible(split, e2, qmap):
                    continue
                b2 = MD.bill(split, cand, qmap, su['B'], su['N'])
                k2 = (b2['wire'], ru_prg(cand), -e2['se'])
                if k2 < key and (best is None or k2 < best[0]):
                    best = (k2, s, e2, b2)
            if best:
                key = best[0]
                cur[g] = best[1]
                ev, bl = best[2], best[3]
                moves += 1
                improved = True
        if not improved:
            break
    return cur, ev, bl, moves


def pack(V, split, subs, qmap, ev, bl, **kw):
    su = V.su
    return dict(subs=[int(s) for s in subs], qmap=[MD.name(q) for q in qmap], se=ev['se'], se_over_T=ev['se'] / su['T'],
                ok=ev['ok'], c=ev['c'], r=ev['r'], v=ev['v'], r_max=max(ev['r']), target=V.target(split, qmap),
                feasible=V.feasible(split, ev, qmap), ru_prg=ru_prg(subs), ant_prb=2 * K * ru_prg(subs),
                wire=bl['wire'], frame=bl['frame'], frames=bl['frames'], peak_wire=bl['peak_wire'],
                per_ru=bl['per_ru'], **kw)


# ---------------------------------------------------------------- 1) 参考激活

def select_reference(V, split, q, pool=POOL):
    su = V.su
    G, N, B = su['G'], su['N'], su['B']
    qmap = MD.uniform(q, B)
    vstar = B * (V.target(split, qmap) - TOL)
    opts = [[int(su['lib'][g, n]) for n in range(1, N + 1) if su['lib'][g, n] > 0] for g in range(G)]
    loc = [[V.local(split, g, s, (q, q)) for s in opts[g]] for g in range(G)]
    real = [np.array([x[3] if x[1] else NEG for x in loc[g]]) for g in range(G)]
    ideal = [np.array([MD.vz_of(su, g, s) for s in opts[g]]) for g in range(G)]
    costs = [np.array([MD.popcount(s) for s in opts[g]]) for g in range(G)]
    cands = {}

    def add(idx, src):
        cands.setdefault(tuple(opts[g][i] for g, i in enumerate(idx)), set()).add(src)
    F1, a1 = dp_exact(costs, ideal)
    for c in np.flatnonzero(F1 >= B * (su['T'] - TOL))[:FRONTIER_MAX]:
        add(dp_back(costs, a1, int(c)), 'ideal_frontier')
    F2, a2 = dp_exact(costs, real)
    for c in np.flatnonzero(F2 >= vstar)[:FRONTIER_MAX]:
        add(dp_back(costs, a2, int(c)), 'real_frontier')
    pool_idx, sl = run_dp_pool(V, split, opts, real, q, vstar, pool)
    for idx in pool_idx:
        add(idx, 'run_dp')
    full = (1 << N) - 1
    if all(full in opts[g] for g in range(G)):
        add([opts[g].index(full) for g in range(G)], 'full')
    rows = eval_cands(V, split, cands, qmap)
    info = dict(n_cands=len(cands), n_feasible=len(rows), slopes=sl, q=MD.name(q),
                ideal_min_budget=int(np.flatnonzero(F1 >= B * (su['T'] - TOL))[0]) if np.any(F1 >= B * (su['T'] - TOL)) else None,
                real_max_se=float(F2[np.isfinite(F2)].max() / B) if np.isfinite(F2).any() else None)
    if not rows:
        return dict(found=False, **info)
    _, key, src, ev, bl = rows[0]
    sub, ev, bl, moves = local_search(V, split, list(key), qmap, opts)
    return dict(found=True, **pack(V, split, sub, qmap, ev, bl), sources=sorted(src), ls_moves=moves,
                pool_best_wire=rows[0][4]['wire'], **info)


# ---------------------------------------------------------------- 2) 固定掩码扫描

def fixed_scan(V, split, S0, fmts):
    su = V.su
    out = {}
    for q in fmts:
        qmap = MD.uniform(q, su['B'])
        ev = V.evaluate(split, S0, qmap)
        bl = MD.bill(split, S0, qmap, su['B'], su['N'])
        out[MD.name(q)] = pack(V, split, S0, qmap, ev, bl)
    return out


def reversals(scan, fam):
    """族内相邻位宽的可行性反转：w 可行而 w+1 不可行（选码侧）。"""
    out = []
    for w in range(3, 9):
        lo, hi = scan.get(f'{fam}{w}'), scan.get(f'{fam}{w + 1}')
        if lo and hi and lo['feasible'] and not hi['feasible']:
            out.append(w)
    return out


# ---------------------------------------------------------------- 3) 嵌套加 RU

_SUP = {}


def sup_opts(V, S0):
    key = (V.su['d'], V.su['noise'], V.su['M'], tuple(S0))
    if key not in _SUP:
        _SUP[key] = [MD.supersets(V.su, g, S0[g]) for g in range(V.su['G'])]
    return _SUP[key]


def augment(V, split, S0, qmap, pool=POOL):
    su = V.su
    G, N, B = su['G'], su['N'], su['B']
    vstar = B * (V.target(split, qmap) - TOL)
    so = sup_opts(V, S0)
    opts = [[s for _, s in so[g]] for g in range(G)]
    costs = [np.array([e for e, _ in so[g]]) for g in range(G)]
    loc = [[V.local(split, g, s, (qmap[2 * g], qmap[2 * g + 1])) for s in opts[g]] for g in range(G)]
    real = [np.array([x[3] if x[1] else NEG for x in loc[g]]) for g in range(G)]
    F, args = dp_exact(costs, real)
    feas = np.flatnonzero(F >= vstar)
    full_v = sum(loc[g][-1][3] for g in range(G)) / B
    full_ok = all(loc[g][-1][1] for g in range(G))
    info = dict(max_se_lib=float(F[np.isfinite(F)].max() / B) if np.isfinite(F).any() else None, full_se=full_v,
                full_ok=full_ok, full_subs=[opts[g][-1] for g in range(G)])
    if not len(feas):
        return dict(found=False, **info)
    e_min = int(feas[0])
    cands = {}

    def add(idx, src):
        cands.setdefault(tuple(opts[g][i] for g, i in enumerate(idx)), set()).add(src)
    for c in feas[:FRONTIER_MAX]:
        add(dp_back(costs, args, int(c)), 'extra_frontier')
    cnt = {q: list(qmap).count(q) for q in qmap}
    qs_slope = min(cnt, key=lambda q: (-cnt[q], MD.name(q)))       # 最常用格式；并列按名称（与进程哈希无关）
    pool_idx, sl = run_dp_pool(V, split, opts, real, qs_slope, vstar, pool)
    for idx in pool_idx:
        add(idx, 'run_dp')
    add([len(opts[g]) - 1 for g in range(G)], 'full')
    rows = eval_cands(V, split, cands, qmap)
    if not rows:
        return dict(found=False, e_min_dp=e_min, **info)
    _, key, src, ev, bl = rows[0]
    sub, ev, bl, moves = local_search(V, split, list(key), qmap, opts)
    assert all((int(s) & int(b0)) == int(b0) for s, b0 in zip(sub, S0)), '加 RU 结果不是 S0 的超集'
    E_ = ru_prg(sub) - ru_prg(S0)
    return dict(found=True, **pack(V, split, sub, qmap, ev, bl), extra_ru_prg=E_, extra_ant_prb=2 * K * E_, e_min_dp=e_min,
                sources=sorted(src), n_cands=len(cands), n_feasible=len(rows), ls_moves=moves, slopes=sl, **info)


# ---------------------------------------------------------------- 4) 同预算换掩码（诊断）

def same_budget(V, split, S0, qmap):
    su = V.su
    G, N, B = su['G'], su['N'], su['B']
    vstar = B * (V.target(split, qmap) - TOL)
    u0 = ru_prg(S0)
    opts = []
    for g in range(G):
        n0 = MD.popcount(S0[g])
        o = [int(S0[g])]
        for n in (n0 - 1, n0, n0 + 1):
            if 1 <= n <= N and su['lib'][g, n] > 0 and int(su['lib'][g, n]) not in o:
                o.append(int(su['lib'][g, n]))
        opts.append(o)
    costs = [np.array([MD.popcount(s) for s in o]) for o in opts]
    loc = [[V.local(split, g, s, (qmap[2 * g], qmap[2 * g + 1])) for s in opts[g]] for g in range(G)]
    real = [np.array([x[3] if x[1] else NEG for x in loc[g]]) for g in range(G)]
    F, args = dp_exact(costs, real)
    if u0 >= len(F) or not np.isfinite(F[u0]):
        return dict(recovers=False, best_se=None)
    sub = [opts[g][i] for g, i in enumerate(dp_back(costs, args, u0))]
    ev = V.evaluate(split, sub, qmap)
    bl = MD.bill(split, sub, qmap, B, N)
    return dict(recovers=bool(V.feasible(split, ev, qmap)), best_se=ev['se'], best_se_over_T=ev['se'] / su['T'],
                subs=[int(s) for s in sub], changed_prg=int(sum(1 for a, b in zip(sub, S0) if a != b)), wire=bl['wire'],
                frame=bl['frame'])


# ---------------------------------------------------------------- 5) 逐 PRB 格式

def neighbor_set(q0):
    fam, w0 = q0
    return [(fam, w) for w in (w0 + 1, w0, w0 - 1, w0 - 2) if 3 <= w <= 9]


def perprb(V, split, S, q0, pool=POOL, sweeps=4):
    """在固定激活 S 上逐 PRB 选格式（族内，起点 q0 统一）。→ dict（best 为完整账单最少的可行解；uniform 为起点）。"""
    su = V.su
    G, N, B = su['G'], su['N'], su['B']
    Wset = neighbor_set(q0)
    pairs = list(itertools.product(Wset, repeat=2))
    n_loc0 = V.n_local
    loc = [[V.local(split, g, S[g], pr) for pr in pairs] for g in range(G)]
    real = [np.array([x[3] if x[1] else NEG for x in loc[g]]) for g in range(G)]
    nr = [MD.popcount(s) for s in S]
    common = [0] + [MD.popcount(int(S[g]) & int(S[g - 1])) for g in range(1, G)]

    def pay(q):
        return 1 + 3 * q[1]                                       # 每 eAxC、每 PRB 的 14 字节单位（udCompParam 1 字节 + 3w）

    def own(g, o):
        qa, qb = pairs[o]
        c = 4 * nr[g] * (pay(qa) + pay(qb))
        if qa != qb:
            c += 4 * nr[g] * 6
        return c

    def first(g, o):
        return own(0, o)

    def step(g, p, o):
        c = own(g, o)
        pa, pb = pairs[p]
        qa, qb = pairs[o]
        if pb != qa:
            c += 4 * common[g] * 6
        elif split == '7-2x' and pa != pb:
            c += 4 * common[g] * 6                               # PRG 中途开始的段在 PRG 边界拆分
        return c
    # SE 裕度取 qmap 所用格式的最大 δ（exp3.Score.dse 口径），DP 无法跟踪，故按“允许的最低位宽 L”分层：
    # 只允许位宽 ≥ L 的格式对，门限用该子集的最大 δ；各层的候选取并集，最终逐个按实际所用格式的 δ 判定。
    i0 = pairs.index((q0, q0))
    cands = {tuple([i0] * G): {'uniform'}}
    for Lw in sorted({q[1] for q in Wset}):
        sub = [q for q in Wset if q[1] >= Lw]
        vstar = B * (su['T'] * (1 + MD.delta_of(V.mt, split, sub)) - TOL)
        real_L = [np.array([real[g][o] if (pairs[o][0] in sub and pairs[o][1] in sub) else NEG
                            for o in range(len(pairs))]) for g in range(G)]
        F, args = dp_trans([len(pairs)] * G, real_L, step, first)
        for idx in dp_trans_pool(F, args, vstar, pool, step, first):
            cands.setdefault(tuple(idx), set()).add(f'dp_L{Lw}')
    rows = []
    for idx, src in cands.items():
        qmap = [q for o in idx for q in pairs[o]]
        ev = V.evaluate(split, S, qmap)
        if not V.feasible(split, ev, qmap):
            continue
        bl = MD.bill(split, S, qmap, B, N)
        rows.append(((bl['wire'], -ev['se'], idx), list(idx), src, ev, bl))
    rows.sort(key=lambda x: x[0])
    uni = [r for r in rows if r[1] == [i0] * G]
    if not rows:
        return dict(found=False, wset=[MD.name(q) for q in Wset])
    key0, cur, src, ev, bl = rows[0]
    key = key0[:2]
    moves = 0
    for _ in range(sweeps):
        improved = False
        for g in range(G):
            best = None
            for o in range(len(pairs)):
                if o == cur[g]:
                    continue
                cand = cur.copy()
                cand[g] = o
                qmap = [q for oo in cand for q in pairs[oo]]
                e2 = V.evaluate(split, S, qmap)
                if not V.feasible(split, e2, qmap):
                    continue
                b2 = MD.bill(split, S, qmap, B, N)
                k2 = (b2['wire'], -e2['se'])
                if k2 < key and (best is None or k2 < best[0]):
                    best = (k2, o, e2, b2)
            if best:
                key = best[0]
                cur[g] = best[1]
                ev, bl = best[2], best[3]
                moves += 1
                improved = True
        if not improved:
            break
    qmap = [q for o in cur for q in pairs[o]]
    out = dict(found=True, wset=[MD.name(q) for q in Wset], n_cands=len(cands), n_feasible=len(rows),
               n_local_new=V.n_local - n_loc0, greedy_moves=moves, src_best=sorted(src),
               best=pack(V, split, S, qmap, ev, bl), n_formats_used=len(set(qmap)),
               mixed=bool(len(set(qmap)) > 1))
    if uni:
        u = uni[0]
        out['uniform'] = pack(V, split, S, [q for o in u[1] for q in pairs[o]], u[3], u[4])
    return out


def replay(V, split, S, qmap):
    su = V.su
    ev = V.evaluate(split, S, qmap)
    bl = MD.bill(split, S, qmap, su['B'], su['N'])
    return pack(V, split, S, qmap, ev, bl)
