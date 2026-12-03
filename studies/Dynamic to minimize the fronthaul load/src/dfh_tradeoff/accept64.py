"""DFH-20261203-02 验收（plan.md 同名节“过门槛才转全量”；登记见主题根 experiments.md 的 P64-A1）。

布局只用先导 4400（不用正式布局）。各项判据：
C1 维度与站点：K = 1 时 64 个 O-RU 各在自己的格点（位置互异，= 天线位置），β 逐站点独立；UE 位置与小尺度与 K = 4 的 M = 64 布局逐位相同
   （H/√β 相同）；C.State 的 act_ru = act_ant；Ĥ ≡ H。
C2 64 位掩码：全开 = 2^64 − 1 → 64 根天线、十六进制往返、bit 63 ↔ 天线 63、随机掩码往返；记录旧代码 np.int64 路径的失效（反例）。
C3 链独立重推：4400 三档噪声、50 PRB，独立实现（SVD 伪逆 ZF、显式逐天线归一与 SINR、Python 整数掩码并列规则）逐步重推删除顺序，
   顺序逐项相同，理想值相对差 ≤ 1e-10；嵌套、每档恰 N 根、N = 64 全开；逐 PRB 掩码差异数；每步最大/次大最小相对间隔与精确并列数。
C4 接收端：理想发射 x̂ = W s 时 se3.se_prb 与 zf2 闭式值相对差 ≤ 1e-8（两切分的接收端同一公式）；压缩重构上 se_prb 与逐 RE 显式实现
   se3.se_indep 相对差 ≤ 1e-8（Cat A、Cat B 各若干 PRB）。
C5 重构手算：Cat A 天线 IQ 由 c W s 直接编解码与 recon_slot 逐位相同、未激活天线为 0；Cat B 权值 fx16 整数 = round(c W/√P·2^15)、
   重构误差 ≤ √P·2^-16（每分量）、无削波、未激活为 0、每 bundle 1 个 TRX；x̂ = Ŵ ŝ 与 recon_slot 逐位相同。
C6 功率独立重算：Cat A 逐 slot、逐天线显式循环的比率估计与 power71_full 逐 PRB 最大比相对差 ≤ 1e-12；Cat B 显式 Δ 与二次型 ≤ 1e-12；
   eval_point 的最大比与 exp3.indep_power 逐位相同；另报原始经验均值。
C7 局部/整状态：逐 PRB 的 score4.local71/72 与整状态直算（exp50.cs_init + exp3.Score.exact，全部 PRB 一起）c 与可行性逐位相同、SE 相对差 ≤ 1e-8。
C8 账本：fast64 与 ledger3 完整序列化 + parse3（n_trx = 1）逐帧反解析，两切分、多格式、N ∈ {4, 24, 64}：错误项 0、快慢 0 B；
   与 ledger3 size_only 构造 0 B；缓存与不缓存相同；每 RU eAxC 数（7-1 为 1、7-2x 为 4）；记录 fast3 原版对 Cat B 的差值（反例）。
C9 共用条件：两切分、全部格式与 N 共用同一信道、链掩码、符号网格（同一对象）与 ZF 权值；eval_point 两次独立上下文逐位相同。
C10 Cat B K = 1 合理性：调制压缩（64QAM 3 bit 无损）与理想前传 ZF 的 SE 相对差 ≤ 1e-3（只差 fx16 权值与 c_b）。
"""

import os

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'

import argparse                                                   # noqa: E402
import math                                                       # noqa: E402
import time                                                       # noqa: E402

import numpy as np                                                # noqa: E402

import common_dfh as cd                                           # noqa: E402

D0, NOISE0 = 4400, -70


def rel(a, b):
    a, b = float(a), float(b)
    return abs(a - b) / max(abs(b), 1e-300)


# ---------------------------------------------------------------- 独立实现（不调用 zf2 / se3）

def zf_value_indep(H, idx, P, s2):
    Hs = H[:, idx]
    Wt = np.linalg.pinv(Hs)                                       # SVD 伪逆 [n, U]
    q = np.sum(np.abs(Wt) ** 2, axis=1)
    c = math.sqrt(P / q.max())
    A = Hs @ (c * Wt)
    tot = 0.0
    for u in range(A.shape[0]):
        sig = abs(A[u, u]) ** 2
        inter = sum(abs(A[u, v]) ** 2 for v in range(A.shape[1]) if v != u)
        tot += math.log2(1 + sig / (inter + s2))
    return tot


def chain_indep(H, P, s2, M, n_min):
    cur = (1 << M) - 1
    order, vals = [], {M: zf_value_indep(H, list(range(M)), P, s2)}
    for n in range(M, n_min, -1):
        best, best_int, best_r = None, None, None
        for r in range(M):
            if not (cur >> r) & 1:
                continue
            nxt = cur & ~(1 << r)
            idx = [j for j in range(M) if (nxt >> j) & 1]
            v = zf_value_indep(H, idx, P, s2)
            if best is None or v > best or (v == best and nxt < best_int):
                best, best_int, best_r = v, nxt, r
        cur = best_int
        order.append(best_r)
        vals[n - 1] = best
    return order, vals


# ---------------------------------------------------------------- 各项

def c1(M6, res):
    import env2
    import cand3 as C
    D1 = env2.drop(D0, 64, 1, 4, 50, 0.0)
    D4 = env2.drop(D0, 64, 4, 4, 50, 0.0)
    sites = env2.ru_sites(64, 1)
    pos = env2.antenna_positions(64)
    b1 = np.repeat(D1['beta'], 1, axis=1)
    b4 = np.repeat(D4['beta'], 4, axis=1)
    f1 = D1['H'] / np.sqrt(b1)[None]
    f4 = D4['H'] / np.sqrt(b4)[None]
    grp_distinct = [len(set(np.round(D1['beta'][u, 4 * g:4 * g + 4], 300).tolist())) for u in range(4) for g in range(16)]
    ue_same = bool(np.array_equal(D1['ue'], D4['ue']))
    st = M6.Ctx(D0, NOISE0, M6.chain_layout(D0, noises=(NOISE0,))['noises'][str(NOISE0)]).state(16)
    act_ok = all(list(st.act_ru(b)) == list(st.act_ant(b)) for b in range(st.B))
    out = dict(dims=M6.dims(), n_sites=int(len(sites)), sites_distinct=int(len({tuple(np.round(s, 9)) for s in sites})),
               sites_equal_antennas=bool(np.array_equal(sites, pos)), beta_shape=list(D1['beta'].shape),
               beta_groups_all_distinct=bool(min(grp_distinct) == 4), ue_same_as_K4=ue_same,
               small_scale_rel_max=float(np.max(np.abs(f1 - f4)) / np.max(np.abs(f4))),
               hh_equals_h=bool(np.array_equal(D1['Hh'], D1['H'])), act_ru_equals_act_ant=act_ok,
               n_prg=st.n_prg, groups_single=bool(all(len(g) == 1 for g in st.groups)), state_N_RU=C.N_RU)
    out['ok'] = bool(out['n_sites'] == 64 and out['sites_distinct'] == 64 and out['sites_equal_antennas'] and ue_same and
                     out['beta_groups_all_distinct'] and out['small_scale_rel_max'] < 1e-14 and out['hh_equals_h'] and act_ok
                     and out['n_prg'] == 50 and out['groups_single'])
    res['C1_dims_sites'] = out


def c2(M6, res):
    import zf2
    full = M6.full_mask()
    b = M6.int_to_bool(full)
    h = M6.to_hex(full)
    rng = np.random.default_rng(7)
    rt = 0
    for _ in range(1000):
        m = rng.random(64) < 0.5
        k = M6.bool_to_int(m)
        rt += int(np.array_equal(M6.int_to_bool(M6.from_hex(M6.to_hex(k))), m))
    old = {}
    try:
        np.arange(1, 1 << 64, dtype=np.int64)
        old['arange_int64_2^64'] = 'no error'
    except Exception as e:                                       # noqa: BLE001
        old['arange_int64_2^64'] = repr(e)[:120]
    try:
        old['zf2.masks_to_keys(全开 64)'] = int(zf2.masks_to_keys(np.ones((1, 64), bool))[0])
    except Exception as e:                                       # noqa: BLE001
        old['zf2.masks_to_keys(全开 64)'] = repr(e)[:120]
    try:
        old['np.int64(2^64-1)'] = int(np.int64(full))
    except Exception as e:                                       # noqa: BLE001
        old['np.int64(2^64-1)'] = repr(e)[:120]
    b63 = M6.int_to_bool(1 << 63)
    out = dict(full_int=str(full), full_hex=h, full_all_on=bool(b.all() and len(b) == 64), bit63_antenna=int(np.flatnonzero(b63)[0]),
               roundtrip_ok=rt, roundtrip_n=1000, hex_len=len(h), old_code_failures=old)
    out['ok'] = bool(out['full_all_on'] and h == 'f' * 16 and out['bit63_antenna'] == 63 and rt == 1000 and
                     M6.from_hex(h) == full)
    res['C2_mask64'] = out


def c3(M6, res, noises):
    import env2
    D = env2.drop(D0, 64, 1, 4, 50, 0.0)
    out = dict(noises={})
    ok_all = True
    ch = M6.chain_layout(D0, noises=noises)
    for noise in noises:
        cn = ch['noises'][str(noise)]
        s2 = env2.noise_mw(noise)
        mism, vmax, n_ok, nested, popc = [], 0.0, 0, True, True
        for b in range(50):
            order, vals = chain_indep(D['H'][b], env2.P_MAX, s2, 64, min(M6.NS))
            p = cn['prbs'][b]
            if order != p['order']:
                mism.append(b)
            vmax = max(vmax, max(rel(p['vals_all'][n - min(M6.NS)], vals[n]) for n in range(min(M6.NS), 65)))
            prev = None
            for N in sorted(M6.NS):
                k = M6.from_hex(p['masks'][str(N)])
                popc &= bin(k).count('1') == N
                if prev is not None:
                    nested &= (prev & k) == prev
                prev = k
            n_ok += int(M6.from_hex(p['masks']['64']) == M6.full_mask())
        distinct = {str(N): len(set(cn['masks'][str(N)])) for N in M6.NS}
        o = dict(order_mismatch_prbs=mism, val_rel_max=vmax, nested=bool(nested), popcount_exact=bool(popc),
                 full_at_64=n_ok, distinct_masks_over_prbs=distinct, gap_min=cn['gap_min'], ties_max=cn['ties_max'],
                 ideal_se=cn['ideal_se'], ideal_peak_n_hist={str(k): int(v) for k, v in
                                                            zip(*np.unique(cn['ideal_peak_n'], return_counts=True))})
        o['ok'] = bool(not mism and vmax <= 1e-10 and nested and popc and n_ok == 50 and cn['ties_max'] == 1)
        ok_all &= o['ok']
        out['noises'][str(noise)] = o
    out['ok'] = bool(ok_all)
    res['C3_chain_independent'] = out
    return ch


def c4(M6, res, ctx, mt):
    import cand3 as C
    import se3
    import zf2
    import env2
    out = dict(ideal=[], indep=[])
    ok = True
    for N in (4, 16, 64):
        st = ctx.state(N)
        Sg = st.layer_grid('chk')[0]
        for b in (0, 17, 49):
            x = C.ant_iq(st, b, Sg, 1.0)
            xd = C.data_cols(st, x)
            Sd = C.data_cols(st, Sg[:, :, 12 * b:12 * b + 12].transpose(1, 0, 2))
            v = se3.se_prb(st.D['H'][b], xd, Sd, st.s2)[0]
            e, _, _, _ = zf2.eval_masks(st.D['Hh'][b:b + 1], st.D['H'][b:b + 1], st.masks[b][None], env2.P_MAX, [st.s2], 'zf', 1)
            r = rel(v, e[0, 0])
            out['ideal'].append(dict(N=N, b=b, se_prb=v, zf_closed=float(e[0, 0]), rel=r))
            ok &= r <= 1e-8
    for split, q in (('7-1', ('bfp', 5)), ('7-1', ('mu', 3)), ('7-2x', ('bs', 4)), ('7-2x', ('bfp', 6))):
        p_sc = ctx.score(split, 8, mt['mg'][split])
        st = p_sc.st
        c, _, _, _ = M6.frozen(p_sc, split, q)
        sol = M6.sol_of(split, q, c)
        y, enc, xh_b = M6.se_chk(p_sc, sol)
        Sg = st.layer_grid('chk')[0]
        for b in (3, 30):
            Sd = C.data_cols(st, Sg[:, :, 12 * b:12 * b + 12].transpose(1, 0, 2))
            xd = C.data_cols(st, xh_b[b])
            vi = se3.se_indep(st.D['H'][b:b + 1], xd[None], Sd[None], st.s2)
            r = rel(y[b], vi)
            out['indep'].append(dict(split=split, fmt=str(q), N=8, b=b, se_prb=y[b], se_indep=float(vi), rel=r))
            ok &= r <= 1e-8
    out['ok'] = bool(ok)
    res['C4_receiver'] = out


def c5(M6, res, ctx, mt):
    import cand3 as C
    import env2
    out = {}
    N = 16
    # Cat A
    sc = ctx.score('7-1', N, mt['mg']['7-1'])
    st = sc.st
    q = ('bfp', 5)
    c, _, _, _ = M6.frozen(sc, '7-1', q)
    sol = M6.sol_of('7-1', q, c)
    _, enc, xh_b = M6.se_chk(sc, sol)
    Sg = st.layer_grid('chk')[0]
    diffA, zero_ok, int_ok = 0.0, True, True
    for b in (0, 25, 49):
        x = np.einsum('ju,usk->sjk', c[b] * st.W[b], Sg[:, :, 12 * b:12 * b + 12])
        act = np.flatnonzero(st.masks[b])
        cod = C.ucodec(q, env2.P_MAX)
        rr = cod.roundtrip(x[:, act, :].transpose(1, 0, 2).reshape(len(act), -1), 12)
        xh = rr['x_hat'].reshape(len(act), x.shape[0], 12).transpose(1, 0, 2)
        diffA = max(diffA, float(np.max(np.abs(xh - xh_b[b][:, act, :]))))
        zero_ok &= bool(np.all(xh_b[b][:, ~st.masks[b], :] == 0))
        for a, j in enumerate(act[:3]):
            int_ok &= bool(np.array_equal(rr['iq'][a], enc[(j, b)][1]))
    out['catA'] = dict(fmt=str(q), N=N, max_abs_diff=diffA, inactive_zero=zero_ok, iq_int_equal=int_ok)
    # Cat B
    sc = ctx.score('7-2x', N, mt['mg']['7-2x'])
    st = sc.st
    q = ('bfp', 7)
    c, _, _, _ = M6.frozen(sc, '7-2x', q)
    sol = M6.sol_of('7-2x', q, c)
    _, enc, xh_b = M6.se_chk(sc, sol)
    sP = math.sqrt(env2.P_MAX)
    werr, int_ok, clip, zero_ok, trx_ok, diffB = 0.0, True, 0, True, True, 0.0
    sh, _ = C.layer_recon(st, q, 'chk')
    for b in (0, 25, 49):
        Wh, e = sc.weights(b, M6.W72, c[b])
        W = c[b] * st.W[b]
        act = np.flatnonzero(st.masks[b])
        werr = max(werr, float(np.max(np.maximum(np.abs((Wh - W).real), np.abs((Wh - W).imag)))) / sP)
        zero_ok &= bool(np.all(Wh[~st.masks[b]] == 0))
        for r in act:
            blk = W[r][None, :] / sP                                 # [1, U]
            want = np.stack([np.round(blk.real * 2 ** 15), np.round(blk.imag * 2 ** 15)], -1)[0]   # [U, 2]
            got = e[r]['iq']                                          # [U, 1, 1, 2]
            trx_ok &= tuple(got.shape) == (4, 1, 1, 2)
            int_ok &= bool(np.array_equal(got[:, 0, 0, :], want.astype(np.int64)))
            clip += int(e[r]['clip16'])
            int_ok &= bool(np.array_equal(enc['bfw'][(b, r)]['iq'], got))
        xh = np.einsum('ju,usk->sjk', Wh, sh[:, :, 12 * b:12 * b + 12])
        diffB = max(diffB, float(np.max(np.abs(xh - xh_b[b]))))
    out['catB'] = dict(fmt=str(q), N=N, weight_err_max_over_sqrtP=werr, bound=2 ** -16, int_equal=int_ok, clip16=clip,
                       inactive_zero=zero_ok, one_trx_per_bundle=trx_ok, recon_max_abs_diff=diffB)
    out['ok'] = bool(diffA == 0 and out['catA']['inactive_zero'] and out['catA']['iq_int_equal'] and werr <= 2 ** -16 * 1.0000001
                     and int_ok and clip == 0 and zero_ok and trx_ok and diffB == 0)
    res['C5_hand_recon'] = out


def c6(M6, res, ctx, mt):
    import cand3 as C
    import exp3 as E
    import env2
    out = {}
    N = 8
    n = M6.N_IND
    # Cat A：逐 slot、逐天线显式循环
    split, q = '7-1', ('bs', 4)
    sc = ctx.score(split, N, mt['mg'][split])
    st = sc.st
    c, _, _, _ = M6.frozen(sc, split, q)
    sol = M6.sol_of(split, q, c)
    pm, _ = M6.indep_power_prb(ctx, sc, sol)
    w_e3, _, _ = E.indep_power(sc, sol, n)
    cod = C.ucodec(q, env2.P_MAX)
    relA, raw_max = 0.0, 0.0
    for b in (2, 21, 44):
        act = np.flatnonzero(st.masks[b])
        num = np.zeros(len(act))
        den = np.zeros(len(act))
        raw = np.zeros(len(act))
        for i in range(n):
            S_ = st.layer_grid('ind', i)[0][:, :, 12 * b:12 * b + 12]
            for a, j in enumerate(act):
                xj = np.einsum('u,usk->sk', c[b] * st.W[b][j], S_)              # [n_sym, 12]
                xh = cod.roundtrip(xj.reshape(1, -1), 12)['x_hat'].reshape(xj.shape)
                ds = st.data_syms
                num[a] += np.sum(np.abs(xh[ds]) ** 2)
                den[a] += np.sum(np.abs(xj[ds]) ** 2)
                raw[a] += np.sum(np.abs(xh[ds]) ** 2) / (len(ds) * 12)
        ideal = np.sum(np.abs(c[b] * st.W[b][act]) ** 2, axis=1)
        ratio = ideal * (num / den) / env2.P_MAX
        relA = max(relA, rel(ratio.max(), pm[b]))
        raw_max = max(raw_max, float((raw / n / env2.P_MAX).max()))
    out['catA'] = dict(fmt=str(q), N=N, rel_max=relA, eval_max=float(max(pm)), exp3_indep_power=float(w_e3),
                       bitwise_equal_exp3=bool(float(max(pm)) == float(w_e3)), raw_empirical_mean_max=raw_max)
    # Cat B：显式 Δ 与二次型
    split, q = '7-2x', ('mu', 6)
    sc = ctx.score(split, N, mt['mg'][split])
    st = sc.st
    c, _, _, _ = M6.frozen(sc, split, q)
    sol = M6.sol_of(split, q, c)
    pm, _ = M6.indep_power_prb(ctx, sc, sol)
    w_e3, _, _ = E.indep_power(sc, sol, n)
    relB = 0.0
    ds = st.data_syms
    acc = {b: [np.zeros((4, 4), complex), np.zeros((4, 4), complex), 0] for b in (5, 33)}
    for i in range(n):
        S_ = st.layer_grid('ind', i)[0]
        cod = C.ucodec(q, 1.0)
        sh = cod.roundtrip(S_.reshape(4 * S_.shape[1], -1), 12)['x_hat'].reshape(S_.shape)
        for b in acc:
            a = sh[:, ds, 12 * b:12 * b + 12].reshape(4, -1)
            a0 = S_[:, ds, 12 * b:12 * b + 12].reshape(4, -1)
            acc[b][0] += a @ a.conj().T
            acc[b][1] += a0 @ a0.conj().T
            acc[b][2] += a.shape[1]
    for b, (A1, A0, cnt) in acc.items():
        Dl = (A1 - A0) / cnt
        Wh, _ = sc.weights(b, M6.W72, c[b])
        P = np.array([np.real(Wh[j] @ (np.eye(4) + Dl) @ Wh[j].conj()) for j in range(64)]) / env2.P_MAX
        relB = max(relB, rel(P.max(), pm[b]))
    out['catB'] = dict(fmt=str(q), N=N, rel_max=relB, eval_max=float(max(pm)), exp3_indep_power=float(w_e3),
                       bitwise_equal_exp3=bool(float(max(pm)) == float(w_e3)))
    out['ok'] = bool(relA <= 1e-12 and relB <= 1e-12 and out['catA']['bitwise_equal_exp3'] and
                     out['catB']['bitwise_equal_exp3'])
    res['C6_power_independent'] = out


def c7(M6, res, ctx, mt):
    import exp50 as X
    out = []
    ok = True
    for split, q, N in (('7-1', ('bfp', 9), 64), ('7-1', ('mu', 4), 8), ('7-1', ('bs', 3), 24),
                        ('7-2x', ('bfp', 3), 64), ('7-2x', ('mu', 8), 8), ('7-2x', M6.MOD, 24)):
        sc_loc = ctx.score(split, N, mt['mg'][split])
        c, fok, fr, se_sel = M6.frozen(sc_loc, split, q)
        # 整状态直算：新 Score（不共享局部缓存），exp50.cs_init + exp3.Score.exact
        import exp3 as E
        sc = E.Score(ctx.state(N), split, mt['mg'][split], {})
        qmap = [q] * 50
        wmap = None if split == '7-1' else [M6.W72] * 50
        cs0 = X.cs_init(sc, qmap, wmap)
        cs, se, okx, rs = sc.exact(qmap, wmap, cs0)
        r = rel(np.mean(se_sel), se)
        o = dict(split=split, fmt=str(q), N=N, c_equal=bool(list(map(float, cs)) == c), ok_equal=bool(all(fok) == okx),
                 r_equal=bool(list(map(float, rs)) == fr), se_local=float(np.mean(se_sel)), se_direct=float(se), rel=r)
        ok &= o['c_equal'] and o['ok_equal'] and r <= 1e-8
        out.append(o)
    res['C7_local_vs_direct'] = dict(items=out, ok=bool(ok))


def c8(M6, res, ctx, mt):
    import exp3 as E
    import fast3
    items = []
    ok = True
    old_diff = []
    for split, q, N in (('7-1', ('bfp', 9), 4), ('7-1', ('bs', 5), 24), ('7-1', ('mu', 3), 64),
                        ('7-2x', ('bfp', 9), 4), ('7-2x', ('mu', 4), 24), ('7-2x', M6.MOD, 64), ('7-2x', ('bs', 6), 8)):
        sc = ctx.score(split, N, mt['mg'][split])
        st = sc.st
        c, _, _, _ = M6.frozen(sc, split, q)
        sol = M6.sol_of(split, q, c)
        _, enc, _ = M6.se_chk(sc, sol)
        s = M6.serialize64(sc, sol, enc)
        bl = M6.bill64(st, split, q)
        led = E.Ledger(st, split, E.P0)
        size_only = 0
        for r in range(64):
            size_only += led.ru_bytes(r, sol['qmap'], sol['wmap'], method='ledger')[0]
        uncached = [M6.ru_bill64(st, split, r, q, led, cache=False) for r in range(64)]
        n_eaxc = {len(led.streams(r, sol['qmap'], sol['wmap'])) for r in range(64) if any(st.masks[b][r] for b in range(50))}
        bfw_shape = None
        if split == '7-2x':
            sts = led.streams(int(np.flatnonzero(st.masks[0])[0]), sol['qmap'], sol['wmap'], bfw_enc=enc['bfw'])
            bfw_shape = list(np.asarray(sts[0].bfw[0]['w']).shape)
            # 旧 fast3（SE 11 写死 4 个 TRX）的差值（反例记录）
            old = 0
            for r in range(64):
                if not any(st.masks[b][r] for b in range(50)):
                    continue
                es = M6.fast_eaxcs(led, r, sol['qmap'], sol['wmap'])
                old += sum(fast3.ru_frames(es, st.B, st.prg, st.tmpl, E.P0, split))
            old_diff.append(dict(fmt=str(q), N=N, fast3_frame=old, true_frame=bl['frame'], diff=old - bl['frame']))
        o = dict(split=split, fmt=str(q), N=N, ser_ok=s['ok'], bad=s['bad'], wire_full=s['total']['wire'], wire_fast=bl['wire'],
                 frame_full=s['total']['frame'], frame_fast=bl['frame'], frames_full=s['total']['frames'], frames_fast=bl['frames'],
                 frame_size_only=size_only, cache_equal=bool(uncached == [M6.ru_bill64(st, split, r, q) for r in range(64)]),
                 n_eaxc_per_ru=sorted(n_eaxc), bfw_shape=bfw_shape, n_eaxc_total=s['total']['n_eaxc'], n_ru=s['total']['n_ru'],
                 bfw_resent=s['checks']['bfw_resent'], c_wire=s['total']['c_wire'], u_wire=s['total']['u_wire'])
        o['ok'] = bool(s['ok'] and o['wire_full'] == o['wire_fast'] and o['frame_full'] == o['frame_fast'] and
                       o['frames_full'] == o['frames_fast'] and size_only == o['frame_fast'] and o['cache_equal'] and
                       o['n_eaxc_per_ru'] == ([1] if split == '7-1' else [4]) and
                       (bfw_shape is None or bfw_shape == [1, 2]))
        ok &= o['ok']
        items.append(o)
    res['C8_ledger'] = dict(items=items, fast3_original_catB=old_diff, ok=bool(ok))


def c9(M6, res, ctx, mt, chain):
    import env2
    ok = True
    sts = [ctx.state(N) for N in M6.NS]
    same_grid = all(st.grid is ctx.grid for st in sts)
    same_D = all(st.D is ctx.D for st in sts)
    scA = ctx.score('7-1', 16, mt['mg']['7-1'])
    scB = ctx.score('7-2x', 16, mt['mg']['7-2x'])
    same_state = scA.st is scB.st
    same_sel = scA.S is scB.S and all(ctx.score('7-1', N, mt['mg']['7-1']).S is scA.S for N in M6.NS)
    same_W = all(np.array_equal(scA.st.W[b], scB.st.W[b]) for b in range(50))
    shared72 = all(ctx.score('7-2x', N, mt['mg']['7-2x']).shat is ctx.shared72['shat'] for N in M6.NS)
    ok &= same_grid and same_D and same_state and same_sel and same_W and shared72
    # 两个独立上下文逐位相同
    rep = []
    for split, q, N in (('7-1', ('mu', 5), 24), ('7-2x', ('bfp', 4), 48)):
        c1_ = M6.Ctx(D0, NOISE0, chain['noises'][str(NOISE0)])
        c2_ = M6.Ctx(D0, NOISE0, chain['noises'][str(NOISE0)], D=env2.drop(D0, 64, 1, 4, 50, 0.0))
        p1 = M6.eval_point(c1_, split, q, N, mt)
        p2 = M6.eval_point(c2_, split, q, N, mt)
        eq = p1['prb'] == p2['prb'] and p1['wire'] == p2['wire']
        rep.append(dict(split=split, fmt=str(q), N=N, bitwise_equal=bool(eq), se=p1['se']))
        ok &= eq
    res['C9_shared_inputs'] = dict(same_grid=same_grid, same_D=same_D, same_state_two_splits=same_state,
                                   same_sel_symbols=same_sel, same_W=same_W, catB_shared_layer_recon=shared72,
                                   reproducible=rep, ok=bool(ok))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tag', default=None)
    a = p.parse_args()
    cd.single_thread()
    import model64 as M6
    M6.set_dims64()
    import model_dfh as MD
    run = cd.Run('p64_accept', vars(a), a.tag)

    def body(run):
        res = {}
        mt = MD.margin_table()
        tm = {}
        t = time.perf_counter()
        c2(M6, res)
        tm['C2'] = time.perf_counter() - t
        t = time.perf_counter()
        chain = c3(M6, res, M6.NOISES)
        tm['C3'] = time.perf_counter() - t
        run.save_json('chain_4400.json', chain)
        run.log('C3', res['C3_chain_independent']['ok'], f"{tm['C3']:.1f}s")
        ctx = M6.Ctx(D0, NOISE0, chain['noises'][str(NOISE0)])
        for name, fn in (('C1', lambda: c1(M6, res)), ('C4', lambda: c4(M6, res, ctx, mt)),
                         ('C5', lambda: c5(M6, res, ctx, mt)), ('C6', lambda: c6(M6, res, ctx, mt)),
                         ('C7', lambda: c7(M6, res, ctx, mt)), ('C8', lambda: c8(M6, res, ctx, mt)),
                         ('C9', lambda: c9(M6, res, ctx, mt, chain))):
            t = time.perf_counter()
            fn()
            tm[name] = time.perf_counter() - t
            key = [k for k in res if k.startswith(name + '_')][0]
            run.log(name, res[key]['ok'], f'{tm[name]:.1f}s')
        # C10：Cat B 调制压缩与理想前传 ZF
        t = time.perf_counter()
        items = []
        ok10 = True
        for N in (4, 24, 64):
            pt = M6.eval_point(ctx, '7-2x', M6.MOD, N, mt)
            ideal = chain['noises'][str(NOISE0)]['ideal_se'][str(N)]
            r = rel(pt['se'], ideal)
            items.append(dict(N=N, se_mod=pt['se'], se_ideal_zf=ideal, rel=r, c_min=pt['c_min'], status=pt['status'],
                              indep_pmax=pt['indep_pmax']))
            ok10 &= r <= 1e-3
        res['C10_catB_mod_vs_ideal'] = dict(items=items, ok=bool(ok10))
        tm['C10'] = time.perf_counter() - t
        run.log('C10', ok10, f"{tm['C10']:.1f}s")
        res['timing'] = tm
        res['all_ok'] = bool(all(v['ok'] for k, v in res.items() if isinstance(v, dict) and 'ok' in v))
        run.save_json('accept.json', res)
        run.log('all_ok', res['all_ok'])
        return res['all_ok']
    cd.main_guard(run, body)


if __name__ == '__main__':
    main()
