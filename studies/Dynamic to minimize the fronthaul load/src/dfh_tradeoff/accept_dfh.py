"""DFH-20261202-02 验收（不读盲测或校准布局；先导布局 4200–4202 与其 B = 6 小实例）。

A1  维度适配与形状：M = 32（本进程）与 M = 16（子进程）下的 W、功率比、天线 IQ、账本 RU 数与 eAxC。
A2  独立 D05：SVD 伪逆逐子集 ZF、显式 MRT 覆盖与权值、逐 UE 循环 SINR；对照 model_dfh.setup 与 Codex 表（8 位小数）。
A3  手算天线口 IQ（x = c W s 逐元素循环）、BFP 指数/尾数（附录 A.1 逐块手算）、层口 IQ 与 O-RU 重构 x̂ = Ŵ ŝ、
    SE 11 fx16 权值的 Q1.15 手算解码。
A4  异宽相邻 PRB：混合 qmap 的完整序列化/反解析核对，U-plane 与 C-plane 帧长按段手算。
A5  Cat B 拆段后的权值可重构性：bundle 不跨 PRG、beamId、首次带权值、复用已定义、O-RU 查表权值与编码一致。
A6  固定掩码与嵌套：加 RU 结果为 S0 超集、新增数核算、超集库为各 e 的理想最大、固定扫描用 S0、回放同一 qmap。
A7  最小实例有限候选穷举（4200/−50 dBm，B = 6，3 个 PRG）：DP 前沿、参考、加 RU、逐 PRB 与完整账单穷举对照。
A8  真实 SE 重算：局部相加与整状态直算（exp3.Score.exact）、逐 PRB 混合格式；se3.se_indep 显式循环对照。
A9  128 个独立 slot 的功率抽查：显式循环重算历史估计量（7-1 比率、7-2x 差分）并对照 exp3.indep_power；另报原始经验均值。
A10 快慢账本 0 B：随机合法激活与逐 PRB 格式（含混族、mod），fast3、ledger3 size_only、完整序列化与 model_dfh.bill 缓存。
A11 逐 PRB 混合打分在统一格式时与 score4.local71/72 逐位相同。
A12 4 RU 回归（子进程，M = 16）：WS-01 保存局部表 (c, ok, r, v) 逐位相同；D05 T 与 WS 行一致。
A13 Codex 合法重发实例（4199/−70 dBm，8 RU 全开，B = 8，BFP7 中夹 BFP6，c = 0.95）与核对器变异检验。
"""

import os

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'

import argparse                      # noqa: E402
import itertools                     # noqa: E402
import json                          # noqa: E402
import math                          # noqa: E402
import subprocess                    # noqa: E402
import sys                           # noqa: E402
import time                          # noqa: E402

import numpy as np                   # noqa: E402

import common_dfh as cd              # noqa: E402

RES = {}


def rec(name, ok, **kw):
    RES[name] = dict(ok=bool(ok), **kw)
    print(f'[{"PASS" if ok else "FAIL"}] {name}', json.dumps(kw, ensure_ascii=False, default=cd.jd)[:400], flush=True)


# ---------------------------------------------------------------- A2 独立 D05

def d05_indep(d, noise, M=32, B=50, kappa=0.98):
    import env2
    D = env2.drop(d, M, 4, 4, B, 0.0)
    H = D['Hh']
    s2 = 10 ** (noise / 10)
    N, U, P = M // 4, 4, env2.P_MAX
    zf_tot, mrt_tot, legal = 0.0, 0.0, True

    def val(W, ants, g):
        v = 0.0
        for b in (2 * g, 2 * g + 1):
            A = H[b][:, ants] @ W
            for u in range(U):
                sig = abs(A[u, u]) ** 2
                inter = sum(abs(A[u, v_]) ** 2 for v_ in range(U) if v_ != u)
                v += math.log2(1 + sig / (inter + s2))
        return v
    for g in range(B // 2):
        H0 = H[2 * g]
        bz, bm, any_l = -np.inf, -np.inf, False
        vmap = [int(np.argmax([np.sum(np.abs(H0[u, 4 * n:4 * n + 4]) ** 2) for u in range(U)])) for n in range(N)]
        for s in range(1, 1 << N):
            rus = [n for n in range(N) if (s >> n) & 1]
            ants = [4 * n + k for n in rus for k in range(4)]
            Hs = H0[:, ants]
            sv = np.linalg.svd(Hs, compute_uv=False)
            if len(ants) >= U and sv.min() ** 2 > 1e-12 * sv.max() ** 2:
                Wt = np.linalg.pinv(Hs)
                q = np.sum(np.abs(Wt) ** 2, axis=1)
                bz = max(bz, val(Wt * math.sqrt(P / q.max()), ants, g))
            if len({vmap[n] for n in rus}) == U:
                any_l = True
                W = np.zeros((len(ants), U), complex)
                for i, j in enumerate(ants):
                    n = j // 4
                    amax = max(abs(H0[vmap[n], 4 * n + k]) for k in range(4))
                    W[i, vmap[n]] = math.sqrt(P) * np.conj(H0[vmap[n], j]) / amax
                bm = max(bm, val(W, ants, g))
        zf_tot += bz
        mrt_tot += bm
        legal &= any_l
    ref = mrt_tot if (legal and mrt_tot > zf_tot) else zf_tot
    return dict(T=kappa * ref / B, zf_ub=zf_tot / B, mrt=mrt_tot / B if legal else None, F='mrt' if ref == mrt_tot else 'zf')


def a2():
    import model_dfh as MD
    rows, ok = [], True
    for d in cd.LAYOUTS['pilot']:
        for i, n in enumerate(cd.NOISES):
            su = MD.setup(d, n)
            ind = d05_indep(d, n)
            codex = cd.CODEX_T[d][i]
            r = dict(d=d, noise=n, T_model=su['T'], T_indep=ind['T'], T_codex=codex, F_model=su['F_ref'], F_indep=ind['F'],
                     zf_ub_model=su['zf_ub'], zf_ub_indep=ind['zf_ub'], zf_reaches=su['zf_reaches'],
                     rel_model_indep=abs(su['T'] - ind['T']) / ind['T'], abs_model_codex=abs(su['T'] - codex))
            if (d, n) in cd.CODEX_ZF_UB:
                r['zf_ub_codex'] = cd.CODEX_ZF_UB[(d, n)]
                r['abs_ub_codex'] = abs(su['zf_ub'] - cd.CODEX_ZF_UB[(d, n)])
                ok &= r['abs_ub_codex'] <= 5e-9 and not su['zf_reaches']
            ok &= r['rel_model_indep'] <= 1e-10 and r['abs_model_codex'] <= 5e-9 and r['F_model'] == r['F_indep']
            rows.append(r)
    rec('A2_d05_independent', ok, rows=rows)


# ---------------------------------------------------------------- 共用：一个状态与参考

def ref_state(d=4200, noise=-70, split='7-1'):
    import model_dfh as MD
    import search_dfh as SR
    mt = MD.margin_table()
    su = MD.setup(d, noise)
    V = MD.Views(su, mt)
    ref = SR.select_reference(V, split, MD.BFP9)
    return MD, SR, su, V, ref


def mixed_qmap(B, split):
    pat71 = [('bfp', 9), ('bfp', 5), ('bfp', 5), ('bfp', 5), ('bfp', 7), ('bfp', 9), ('bs', 6), ('mu', 8), ('bfp', 9),
             ('bfp', 9)]
    pat72 = [('bfp', 9), ('mod', 0), ('mod', 0), ('bfp', 5), ('bfp', 7), ('bfp', 9), ('bs', 6), ('mu', 8), ('bfp', 9),
             ('mod', 0)]
    pat = pat71 if split == '7-1' else pat72
    return [pat[b % len(pat)] for b in range(B)]


# ---------------------------------------------------------------- A1、A3、A4、A5、A8、A9、A11

def a1_shapes(M):
    import cand3 as C
    import exp3 as E
    import model_dfh as MD
    d, n = (4200, -70) if M == 32 else (3100, -70)
    su = MD.setup(d, n, M=M)
    N = su['N']
    subs = [((1 << N) - 1) if g % 2 == 0 else 0b11 for g in range(su['G'])]
    V = MD.Views(su, MD.margin_table())
    st = V.state(subs)
    chk = dict(M=C.M, N_RU=C.N_RU, W_shape=list(st.W[0].shape), masks_len=len(st.masks[0]),
               act_ru_g0=st.act_ru(0), act_ru_g1=st.act_ru(1))
    P_, per = C.power71_full(st, ('bfp', 9), [1.0] * st.n_prg, n=2, prbs=[0, 2])
    x = C.ant_iq(st, 0, st.layer_grid('sel')[0], 1.0)
    chk.update(power_shape=list(P_.shape), ant_iq_shape=list(x.shape))
    led = E.Ledger(st, '7-1', E.P0)
    e71 = [s.eaxc for r in range(C.N_RU) for s in led.streams(r, [('bfp', 9)] * st.B, None)]
    led2 = E.Ledger(st, '7-2x', E.P0)
    e72 = [s.eaxc for r in range(C.N_RU) for s in led2.streams(r, [('bfp', 9)] * st.B, [('fx', 16)] * st.n_prg)]
    chk.update(n_eaxc_71=len(e71), n_eaxc_72=len(e72), eaxc71_max=max(e71), eaxc72=sorted(set(e % 100 for e in e72)))
    ok = (chk['W_shape'] == [M, 4] and chk['masks_len'] == M and chk['power_shape'] == [su['B'], M] and
          chk['ant_iq_shape'] == [14, M, 12] and chk['act_ru_g0'] == list(range(N)) and chk['act_ru_g1'] == [0, 1] and
          chk['n_eaxc_71'] == M and chk['n_eaxc_72'] == 4 * N and chk['eaxc71_max'] == M - 1 and C.N_RU == N)
    return ok, chk


def a3(MD, su, V, ref):
    import cand3 as C
    import env2
    S0 = ref['subs']
    st = V.state(S0)
    Sg = st.layer_grid('sel')[0]
    b, c = 6, 0.93
    g = b // 2
    x = C.ant_iq(st, b, Sg, c)
    xh = np.zeros_like(x)
    for s_ in range(14):
        for j in range(C.M):
            for k in range(12):
                xh[s_, j, k] = sum(c * st.W[g][j, u] * Sg[u, s_, 12 * b + k] for u in range(4))
    err_ant = float(np.max(np.abs(x - xh)))
    inactive_zero = bool(np.all(x[:, ~st.masks[g], :] == 0))
    # BFP 手算（附录 A.1）：16 bit 定点 → 指数 → 尾数
    w = 5
    cod = C.ucodec(('bfp', w), env2.P_MAX)
    j = int(st.act_ant(g)[0])
    row = x[:, j, :].reshape(1, -1)
    rr = cod.roundtrip(row, 12)
    scale = 2 ** 15 * 10 ** (-15 / 20) / math.sqrt(env2.P_MAX / 2)
    bad = 0
    for s_ in range(14):
        re = np.clip(np.round(row[0, 12 * s_:12 * s_ + 12].real * scale), -32768, 32767)
        im = np.clip(np.round(row[0, 12 * s_:12 * s_ + 12].imag * scale), -32768, 32767)
        maxv = max(re.max(), im.max())
        minv = min(re.min(), im.min())
        mv = max(maxv, abs(minv) - 1)
        raw = int(math.floor(math.log2(mv))) + 1 if mv > 0 else 0
        e = min(max(raw - w + 1, 0), 15)
        mi = np.clip(np.floor(re / 2 ** e + 0.5), -2 ** (w - 1), 2 ** (w - 1) - 1)
        mq = np.clip(np.floor(im / 2 ** e + 0.5), -2 ** (w - 1), 2 ** (w - 1) - 1)
        bad += int(e != int(rr['param'][0, s_])) + int(not np.array_equal(mi, rr['iq'][0, s_, :, 0])) + \
            int(not np.array_equal(mq, rr['iq'][0, s_, :, 1]))
    # 层口：7-2x 的 U-plane 载荷是层符号；O-RU 重构 x̂ = Ŵ ŝ（逐元素循环）；SE 11 fx16 权值 Q1.15 手算
    sc = V.score_for('7-2x', S0)
    Wh, enc = sc.weights(g, MD.W72, c)
    Wh_hand = np.zeros_like(Wh)
    for r in st.act_ru(g):
        blk = (c * st.W[g][r * 4:(r + 1) * 4, :]).T / math.sqrt(env2.P_MAX)
        ii = np.clip(np.round(blk.real * 2 ** 15), -32768, 32767)
        qq = np.clip(np.round(blk.imag * 2 ** 15), -32768, 32767)
        ints_ok = np.array_equal(ii, enc[r]['iq'][:, 0, :, 0]) and np.array_equal(qq, enc[r]['iq'][:, 0, :, 1])
        bad += int(not ints_ok)
        Wh_hand[r * 4:(r + 1) * 4, :] = ((ii + 1j * qq) / 2 ** 15).T * math.sqrt(env2.P_MAX)
    err_w = float(np.max(np.abs(Wh - Wh_hand)))
    sh = sc.sh(('bfp', 9))[:, :, 12 * b:12 * b + 12]
    xr = np.einsum('ju,usk->sjk', Wh, sh)
    xr_h = np.zeros_like(xr)
    for s_ in range(14):
        for j in range(C.M):
            for k in range(12):
                xr_h[s_, j, k] = sum(Wh[j, u] * sh[u, s_, k] for u in range(4))
    err_lay = float(np.max(np.abs(xr - xr_h)))
    ok = err_ant <= 1e-12 and inactive_zero and bad == 0 and err_w == 0.0 and err_lay <= 1e-12
    rec('A3_hand_iq', ok, err_antenna_iq=err_ant, inactive_zero=inactive_zero, bfp_w5_mismatch_blocks=bad, err_bfw_decode=err_w,
        err_layer_recon=err_lay, prb=b, prg=g, c=c)


def hand_frame_bytes(msgs, split):
    """按段手算帧长：U-plane 每消息 eCPRI 8 + 应用头 4 + Σ(段头 4 + udCompHdr 2 + n·(udCompParam + 3w))；
    7-1 C-plane 每消息 eCPRI 8 + 应用头 8 + 每段 8；串接 4 字节对齐；以太网 22（含 VLAN、FCS），载荷最短 42。"""
    pay = 0
    for i, m in enumerate(msgs):
        if i:
            pay += (-pay) % 4
        if m['plane'] == 'U':
            sz = 8 + 4
            for s in m['sections']:
                ud = {0: 0, 1: 1, 2: 1, 3: 1, 4: 0}[s['meth']]
                sz += 6 + s['num_prb'] * (ud + (24 * s['width'] + 7) // 8)
        else:
            if split != '7-1':
                return None
            sz = 8 + 8 + 8 * len(m['sections'])
        pay += sz
    return max(pay, 42) + 22


def a4_a5(MD, su, V, ref):
    import exp3 as E
    import ledger3 as L
    import parse3 as Q
    S0 = ref['subs']
    out = {}
    ok_all = True
    for split in ('7-1', '7-2x'):
        qmap = mixed_qmap(su['B'], split)
        ev = V.evaluate(split, S0, qmap)
        sc = V.score_for(split, S0)
        sol = MD.make_sol(split, qmap, ev['c'], su['G'])
        b = MD.blind(sc, sol, su['T'], power=False, ser=True)
        s = b['ser']
        # 手算帧长（U-plane 全部；7-1 另含 C-plane）
        st = sc.st
        led = E.Ledger(st, split, E.P0)
        cfg = dict(vlan=True, static_comp=None, udcomplen=False, n_trx=4, min_payload=E.P0.min_payload)
        enc = MD.blind_se(sc, sol)[3]
        hand_bad, n_hand = 0, 0
        for r in range(MD.C.N_RU if hasattr(MD, 'C') else 8):
            sts = led.streams(r, sol['qmap'], sol['wmap'], payload=lambda k: None, bfw_enc=enc.get('bfw'))
            if not sts:
                continue
            for s_ in sts:
                key = s_.eaxc if split == '7-1' else s_.eaxc % 100

                def f(sym, prbs, comp, key=key):
                    pars = np.array([0 if enc[(key, bb)][0] is None else int(enc[(key, bb)][0][sym]) for bb in prbs])
                    iqs = np.array([enc[(key, bb)][1][sym] for bb in prbs])
                    return (pars & 0x0F if comp.meth == 1 else pars) if comp.meth in (1, 2, 3) else None, iqs, None
                s_.payload = f
            res = L.build_slot(sts, st.B, st.prg, st.tmpl, E.P0, split)
            for fr in res.frames:
                _, ms = Q.parse_frame(fr['bytes'], cfg)
                h = hand_frame_bytes(ms, split)
                if h is None:
                    continue
                n_hand += 1
                hand_bad += int(h != fr['record']['frame_bytes'])
        n_fmt_sections = sum(x['stats']['u_sections'] for x in s['per_ru'] if x)
        out[split] = dict(checks=s['checks'], bad=s['bad'], hand_frames=n_hand, hand_mismatch=hand_bad,
                          u_sections=n_fmt_sections, n_formats=len(set(qmap)), wire=s['total']['wire'],
                          c_wire=s['total']['c_wire'], u_wire=s['total']['u_wire'])
        ok_all &= s['ok'] and hand_bad == 0 and n_hand > 0
        if split == '7-2x':
            ck = s['checks']
            rec('A5_catB_se11_after_split', s['ok'] and ck['bfw_mismatch'] == 0 and ck['bundle_cross_prg'] == 0 and
                ck['bfw_undefined_ref'] == 0 and ck['beamid_wrong'] == 0,
                bfw_resent=ck['bfw_resent'], checks=ck, bundles=[x['stats'].get('bfw_bundles_sent') for x in s['per_ru'] if x],
                refs=[x['stats'].get('bfw_bundles_ref') for x in s['per_ru'] if x])
    rec('A4_mixed_width_adjacent_prb', ok_all, **out)


def a8(MD, su, V, ref):
    import cand3 as C
    import se3
    S0 = ref['subs']
    rows, ok = [], True
    for split in ('7-1', '7-2x'):
        for nm, qmap in (('bfp9', MD.uniform(MD.BFP9, su['B'])), ('mixed', mixed_qmap(su['B'], split))):
            ev = V.evaluate(split, S0, qmap)
            sc = V.score_for(split, S0)
            sol = MD.make_sol(split, qmap, ev['c'], su['G'])
            cs, se_x, ok_x, rs = sc.exact(sol['qmap'], sol['wmap'], sol['c'])
            rel = abs(se_x - ev['se']) / ev['se']
            ceq = [float(x) for x in cs] == sol['c']
            rows.append(dict(split=split, qmap=nm, se_local=ev['se'], se_direct=float(se_x), rel=rel, c_equal=ceq,
                             ok_local=ev['ok'], ok_direct=bool(ok_x)))
            ok &= rel <= 1e-8 and ceq and (ev['ok'] == bool(ok_x))
            # 显式循环 SE（复核样本的两个 PRB）
            st = sc.st
            Sg = st.layer_grid('chk')[0]
            import exp3 as E
            xh_b, _ = E.recon_slot(sc, sol, Sg)
            for b in (0, 7):
                Sd = C.data_cols(st, Sg[:, :, 12 * b:12 * b + 12].transpose(1, 0, 2))
                xd = C.data_cols(st, xh_b[b])
                r1 = se3.se_prb(st.D['Hh'][b], xd, Sd, st.s2)[0]
                r2 = se3.se_indep(st.D['Hh'][b][None], xd[None], Sd[None], st.s2)
                rows[-1][f'se_indep_rel_prb{b}'] = abs(r1 - r2) / abs(r1)
                ok &= abs(r1 - r2) / abs(r1) <= 1e-10
    rec('A8_real_se_recompute', ok, rows=rows)


def a9(MD, su, V, ref):
    """128 个独立 slot（种子码 194）的功率抽查：逐 PRB、逐天线显式循环重算历史估计量并与 exp3.indep_power 对照。
    7-1：比率估计 P̂ = Σ|c W_j|² · Σ|x̂_j|² / Σ|x_j|²（x = c W s，x̂ 为本天线的真实编解码重构）。
    7-2x：差分估计 P̂ = diag(Ŵ Ŵᴴ) + (Σ|Ŵ ŝ|² − Σ|Ŵ s|²)/N_RE（与 diag(Ŵ (I + Δ) Ŵᴴ) 恒等）。
    另报未经估计量处理的原始经验均值 Σ|x̂|²/N_RE 与理想信号原始均值相对解析值的偏差（层符号抽样波动）。"""
    import cand3 as C
    import env2
    import exp3 as E
    S0 = ref['subs']
    rows, ok = [], True
    n = 128
    for split in ('7-1', '7-2x'):
        qmap = mixed_qmap(su['B'], split)
        ev = V.evaluate(split, S0, qmap)
        sc = V.score_for(split, S0)
        sol = MD.make_sol(split, qmap, ev['c'], su['G'])
        t = time.perf_counter()
        pmax, pse, _ = E.indep_power(sc, sol, n)
        st = sc.st
        num = np.zeros((st.B, C.M))
        den = np.zeros((st.B, C.M))
        ana = np.zeros((st.B, C.M))
        ds = st.data_syms
        n_re = 0
        for i in range(n):
            grid = st.layer_grid('ind', i)
            Sg = grid[0]
            shat = {}
            if split == '7-2x':
                for q in set(sol['qmap']):
                    if q[0] == 'mod':
                        S_, width, unit = grid[0], grid[1], grid[2]
                        mc = C.ucodec(q, 1.0)
                        o = np.zeros_like(S_)
                        for u in range(4):
                            o[u] = mc.roundtrip(S_[u], width[u], unit[u],
                                                width[u].max(axis=1, keepdims=True).clip(min=1))['x_hat']
                        shat[q] = o
                    else:
                        r_ = C.ucodec(q, 1.0).roundtrip(Sg.reshape(4 * Sg.shape[1], -1), 12)
                        shat[q] = r_['x_hat'].reshape(Sg.shape)
            for b in range(st.B):
                g, q = b // 2, sol['qmap'][b]
                sl = slice(12 * b, 12 * b + 12)
                if split == '7-1':
                    Wc = sol['c'][g] * st.W[g]
                    x = np.einsum('ju,usk->sjk', Wc, Sg[:, :, sl])
                    act = list(st.act_ant(g))
                    xh = np.zeros_like(x)
                    if act:
                        cod = C.ucodec(q, env2.P_MAX)
                        rr = cod.roundtrip(x[:, act, :].transpose(1, 0, 2).reshape(len(act), -1), 12)
                        xh[:, act, :] = rr['x_hat'].reshape(len(act), x.shape[0], 12).transpose(1, 0, 2)
                else:
                    Wc, _ = sc.weights(g, MD.W72, sol['c'][g])
                    x = np.einsum('ju,usk->sjk', Wc, Sg[:, :, sl])
                    xh = np.einsum('ju,usk->sjk', Wc, shat[q][:, :, sl])
                num[b] += np.sum(np.abs(xh[ds]) ** 2, axis=(0, 2))
                den[b] += np.sum(np.abs(x[ds]) ** 2, axis=(0, 2))
                if i == 0:
                    ana[b] = np.sum(np.abs(Wc) ** 2, axis=1)
            n_re += len(ds) * 12
        with np.errstate(invalid='ignore', divide='ignore'):
            if split == '7-1':
                est = np.where(den > 0, ana * num / np.where(den > 0, den, 1), 0.0) / env2.P_MAX
            else:
                est = (ana + (num - den) / n_re) / env2.P_MAX
            raw = num / n_re / env2.P_MAX
            raw_ideal_dev = np.where(ana > 0, den / n_re / np.where(ana > 0, ana, 1) - 1, 0.0)
        r = dict(split=split, est_indep_power=float(pmax), est_hand=float(est.max()),
                 abs_diff=abs(float(est.max()) - float(pmax)), est_se=pse, argmax=list(np.unravel_index(est.argmax(), est.shape)),
                 raw_direct_max=float(raw.max()), raw_direct_over_1=int((raw > 1 + 1e-9).sum()),
                 raw_ideal_rel_dev_max=float(np.abs(raw_ideal_dev).max()), n_re_per_entry=n_re,
                 seconds=time.perf_counter() - t)
        rows.append(r)
        ok &= r['abs_diff'] <= 1e-12 and pmax <= 1 + 1e-9
    rec('A9_power_128_independent', ok, rows=rows,
        note='判据：显式循环重算的历史估计量与 exp3.indep_power 相同（≤ 1e-12），且 ≤ 1。原始经验均值另报：其超出 1 的幅度'
             '与理想信号原始均值相对解析值的偏差同量级，来自层符号抽样（每项 n_re 个数据 RE），不属压缩引起的功率超限')


def a11(MD, su, V, ref):
    import score4 as S
    S0 = ref['subs']
    bad, n = 0, 0
    for split in ('7-1', '7-2x'):
        for g in (0, 5, 13):
            for q in (('bfp', 9), ('bfp', 4), ('mu', 6), ('bs', 3)) + ((('mod', 0),) if split == '7-2x' else ()):
                sa = V.score_for(split, [S0[g]] * su['G'])
                sb = V.score_for(split, [S0[g]] * su['G'])
                if split == '7-1':
                    x1 = S.local71(sa, g, q)
                    x2 = MD.local71_mixed(sb, g, (q, q))
                else:
                    x1 = S.local72(sa, g, q, MD.W72)
                    x2 = MD.local72_mixed(sb, g, (q, q), MD.W72)
                n += 1
                bad += int(tuple(map(float, x1)) != tuple(map(float, x2)))
    rec('A11_mixed_equals_score4_uniform', bad == 0, n=n, mismatches=bad)


# ---------------------------------------------------------------- A6、A7

def a6(MD, SR, su, V, ref):
    S0 = ref['subs']
    rows, ok = [], True
    for split, q in (('7-1', ('bfp', 6)), ('7-1', ('mu', 5)), ('7-2x', ('bfp', 5))):
        qmap = MD.uniform(q, su['B'])
        ev0 = V.evaluate(split, S0, qmap)
        a = SR.augment(V, split, S0, qmap)
        r = dict(split=split, q=MD.name(q), fixed_feasible=V.feasible(split, ev0, qmap), found=a.get('found'))
        so = SR.sup_opts(V, S0)
        sup_ok = True
        for g in range(su['G']):
            for e, s in so[g]:
                sup_ok &= (s & S0[g]) == S0[g] and MD.popcount(s) == MD.popcount(S0[g]) + e
                best = max((MD.vz_of(su, g, t), -t) for t in range(1, 1 << su['N'])
                           if (t & S0[g]) == S0[g] and MD.popcount(t) == MD.popcount(S0[g]) + e)
                sup_ok &= (-best[1]) == s
        r['superset_lib_ok'] = sup_ok
        r['full_in_lib'] = all(so[g][-1][1] == (1 << su['N']) - 1 for g in range(su['G']))
        if a.get('found'):
            r['nested'] = all((s & b0) == b0 for s, b0 in zip(a['subs'], S0))
            r['extra_ok'] = a['extra_ru_prg'] == sum(MD.popcount(s) for s in a['subs']) - sum(MD.popcount(s) for s in S0)
            r['ant_prb_ok'] = a['extra_ant_prb'] == 8 * a['extra_ru_prg']
            r['same_qmap'] = a['qmap'] == [MD.name(x) for x in qmap]
            rp = SR.replay(V, split, S0, qmap)
            r['replay_fixed_equals_scan'] = abs(rp['se'] - ev0['se']) == 0 and rp['subs'] == list(S0)
            ok &= r['nested'] and r['extra_ok'] and r['ant_prb_ok'] and r['same_qmap'] and r['replay_fixed_equals_scan']
        ok &= sup_ok and r['full_in_lib']
        rows.append(r)
    fx = SR.fixed_scan(V, '7-1', S0, [('bfp', 7)])
    ok &= fx['bfp7']['subs'] == list(S0)
    rec('A6_fixed_mask_and_nesting', ok, rows=rows)


def a7():
    """B = 6（3 个 PRG）的小实例：同一模型与搜索，对照有限候选的完整账单穷举。"""
    import model_dfh as MD
    import search_dfh as SR
    d, n = 4200, -50          # B = 6 时 ZF 可达 T、BFP9 参考存在、bfp7/6/5 选码侧失败且可加 RU（先导布局，先行探查）
    mt = MD.margin_table()
    su = MD.setup(d, n, B=6)
    V = MD.Views(su, mt)
    out, ok = dict(T=su['T'], zf_reaches=su['zf_reaches']), True
    split = '7-1'
    G, N, B = su['G'], su['N'], su['B']
    # DP 前沿 vs 穷举（理想值，按 RU 数的库）
    opts = [[int(su['lib'][g, k]) for k in range(1, N + 1) if su['lib'][g, k] > 0] for g in range(G)]
    costs = [np.array([MD.popcount(s) for s in o]) for o in opts]
    vals = [np.array([MD.vz_of(su, g, s) for s in opts[g]]) for g in range(G)]
    F, _ = SR.dp_exact(costs, vals)
    brute = {}
    for combo in itertools.product(*[range(len(o)) for o in opts]):
        c = sum(int(costs[g][i]) for g, i in enumerate(combo))
        v = sum(vals[g][i] for g, i in enumerate(combo))
        brute[c] = max(brute.get(c, -np.inf), v)
    dp_ok = all(abs(F[c] - v) <= 1e-12 for c, v in brute.items()) and \
        all(not np.isfinite(F[c]) for c in range(len(F)) if c not in brute)
    out['dp_frontier_exact'] = dp_ok
    ok &= dp_ok
    q = MD.BFP9
    qmap = MD.uniform(q, B)
    ref = SR.select_reference(V, split, q)

    def brute_min(cand_lists, qm):
        best = None
        n_feas = 0
        for combo in itertools.product(*cand_lists):
            ev = V.evaluate(split, list(combo), qm)
            if not V.feasible(split, ev, qm):
                continue
            n_feas += 1
            bl = MD.bill(split, list(combo), qm, B, N)
            k = (bl['wire'], SR.ru_prg(combo), -ev['se'])
            if best is None or k < best[0]:
                best = (k, list(combo))
        return best, n_feas
    bref, nf = brute_min(opts, qmap)
    out['ref'] = dict(found=ref['found'], search_wire=ref.get('wire'), brute_wire=None if bref is None else bref[0][0],
                      brute_subs=None if bref is None else bref[1], search_subs=ref.get('subs'), n_feasible=nf,
                      n_space=int(np.prod([len(o) for o in opts])))
    out['ref']['optimal'] = bool(bref is not None and ref['found'] and ref['wire'] == bref[0][0])
    ok &= (bref is None and not ref['found']) or (ref['found'] and bref is not None and ref['wire'] >= bref[0][0])
    if ref['found']:
        S0 = ref['subs']
        fx = SR.fixed_scan(V, split, S0, MD.fam_formats(split, 'bfp'))
        fail = [k for k in fx if not fx[k]['feasible'] and k != 'fx16']
        out['fixed_fail'] = fail
        aug_rows = []
        for k in fail[:3]:
            qm = MD.uniform(MD.parse_name(k), B)
            a = SR.augment(V, split, S0, qm)
            so = SR.sup_opts(V, S0)
            ba, nfa = brute_min([[s for _, s in so[g]] for g in range(G)], qm)
            aug_rows.append(dict(q=k, search_found=a['found'], search_wire=a.get('wire'),
                                 brute_wire=None if ba is None else ba[0][0], n_feasible=nfa))
            aug_rows[-1]['optimal'] = bool(ba is not None and a['found'] and a['wire'] == ba[0][0])
            ok &= (ba is None and not a['found']) or (a['found'] and ba is not None and a['wire'] >= ba[0][0])
        out['aug'] = aug_rows
        feas = [k for k in fx if fx[k]['feasible'] and k not in ('fx16', 'mod')]
        if feas:
            k0 = min(feas, key=lambda k: fx[k]['wire'])
            q0 = MD.parse_name(k0)
            dy = SR.perprb(V, split, S0, q0)
            Wset = SR.neighbor_set(q0)
            pairs = list(itertools.product(Wset, repeat=2))
            best, nfd = None, 0
            for combo in itertools.product(range(len(pairs)), repeat=G):
                qm = [x for o in combo for x in pairs[o]]
                ev = V.evaluate(split, S0, qm)
                if not V.feasible(split, ev, qm):
                    continue
                nfd += 1
                bl = MD.bill(split, S0, qm, B, N)
                kk = (bl['wire'], -ev['se'])
                if best is None or kk < best[0]:
                    best = (kk, qm)
            out['perprb'] = dict(start=k0, search_wire=dy['best']['wire'] if dy.get('found') else None,
                                 brute_wire=None if best is None else best[0][0], n_feasible=nfd, n_space=len(pairs) ** G,
                                 search_mixed=dy.get('mixed'), brute_mixed=None if best is None else len(set(best[1])) > 1)
            out['perprb']['optimal'] = bool(dy.get('found') and best is not None and dy['best']['wire'] == best[0][0])
            ok &= bool(dy.get('found') and best is not None and dy['best']['wire'] >= best[0][0])
    out['criterion'] = 'DP 前沿与穷举逐预算相等；搜索解可行且账单 ≥ 穷举最优（optimal 字段报告是否取到最优，差距计为候选裁剪遗漏）'
    rec('A7_small_instance_exhaustive', ok, **out)


# ---------------------------------------------------------------- A10

def a10(MD, su, V, ref):
    import cand3 as C
    import exp3 as E
    rng = np.random.default_rng(20261202)
    G, N, B = su['G'], su['N'], su['B']
    bad, n_ru, n_full = 0, 0, 0
    worst = 0
    for t in range(24):
        split = '7-1' if t % 2 == 0 else '7-2x'
        subs = [int(rng.integers(1, 1 << N)) for _ in range(G)]
        fm = MD.all_formats(split)
        if t % 3 == 0:
            qmap = [fm[int(rng.integers(len(fm)))]] * B
        else:
            qmap = [fm[int(rng.integers(len(fm)))] for _ in range(B)]
        st = V.state(subs)
        led = E.Ledger(st, split, E.P0)
        wmap = MD.wmap_of(split, G)
        tot_fast = 0
        frames_fast = 0
        for r in range(C.N_RU):
            f1, fr1 = led.ru_bytes(r, qmap, wmap, 'fast')
            f2, fr2 = led.ru_bytes(r, qmap, wmap, 'ledger')
            n_ru += 1
            bad += int(f1 != f2 or fr1 != fr2)
            worst = max(worst, abs(f1 - f2))
            tot_fast += f1
            frames_fast += len(fr1)
        mb = MD.bill(split, subs, qmap, B, N)
        bad += int(mb['frame'] != tot_fast or mb['frames'] != frames_fast)
        if t < 6:
            ev = V.evaluate(split, subs, qmap)
            sc = V.score_for(split, subs)
            sol = MD.make_sol(split, qmap, ev['c'], G)
            s = MD.blind(sc, sol, su['T'], power=False, ser=True)['ser']
            n_full += 1
            bad += int(s['total']['frame'] != tot_fast or s['total']['frames'] != frames_fast or not s['ok'])
            bad += int(s['total']['wire'] != mb['wire'])
    rec('A10_fast_slow_ledger_0B', bad == 0, n_states=24, n_ru=n_ru, n_full_serialized=n_full, mismatches=bad,
        worst_abs_frame_diff=worst)


# ---------------------------------------------------------------- A12（子进程，M = 16）

def a12_sub(out_path):
    cd.single_thread()
    dims = cd.set_dims(16)
    import model_dfh as MD
    ok1, chk = a1_shapes(16)
    ws = cd.GC_RESULTS / 'ws_test_20261201'
    rows = json.loads((ws / 'rows.json').read_text())['rows']
    res = dict(dims=dims, shapes_ok=ok1, shapes=chk, states=[])
    mt = MD.margin_table()
    bad, n = 0, 0
    for d, noise in ((3100, -90), (3101, -70), (3102, -50)):    # WS-01 保存了局部表的状态
        su = MD.setup(d, noise, M=16)
        wr = [r for r in rows if r['d'] == d and r['noise'] == noise][0]
        tab = np.load(ws / 'tables' / f'{d}_{noise}.npz')
        V = MD.Views(su, mt)
        nb = 0
        for split, cfg in (('7-1', ('bfp', 9)), ('7-1', ('bfp', 6)), ('7-1', ('bfp', 3)), ('7-2x', ('bfp', 9)),
                           ('7-2x', ('mod', 0))):
            nm = MD.name(cfg)
            for s in (15, 7, 3):
                for g in range(su['G']):
                    c, okv, r, v = V.local(split, g, s, (cfg, cfg))
                    want = tuple(tab[f'{split}|{nm}|{k}'][g, s - 1] for k in ('c', 'ok', 'r', 'v'))
                    n += 1
                    if not (c == float(want[0]) and okv == bool(want[1]) and r == float(want[2]) and v == float(want[3])):
                        nb += 1
        bad += nb
        rel_T = abs(su['T'] - wr['T']) / abs(wr['T'])
        res['states'].append(dict(d=d, noise=noise, T_model=su['T'], T_ws=wr['T'], T_bitwise_equal=su['T'] == wr['T'],
                                  T_rel_diff=rel_T, mismatches=nb))
        bad += int(rel_T > 1e-12)       # T 由各 PRG 理想值求和，求和顺序不同只差末位；局部表仍要求逐位相同
    res['n_compared'] = n
    res['mismatches'] = bad
    res['ok'] = bool(ok1 and bad == 0)
    Path_ = __import__('pathlib').Path
    Path_(out_path).write_text(json.dumps(res, indent=1, default=cd.jd))


def a12(run):
    p = run.dir / 'a12_ws4_regression.json'
    t = time.perf_counter()
    r = subprocess.run([sys.executable, __file__, '--sub', 'ws4', '--out', str(p)], capture_output=True, text=True,
                       timeout=3000)
    if r.returncode != 0:
        rec('A12_ws4_regression', False, stderr=r.stderr[-2000:])
        return
    res = json.loads(p.read_text())
    rec('A1_shapes_M16', res['shapes_ok'], **res['shapes'])
    rec('A12_ws4_regression', res['ok'], n_compared=res['n_compared'], mismatches=res['mismatches'], states=res['states'],
        seconds=time.perf_counter() - t)


# ---------------------------------------------------------------- A13（Codex 代码审查补记）

def a13():
    """4199/−70 dBm、8 RU 全开、B = 8、7-2x、qmap = [BFP7]*8 且 qmap[3] = BFP6、c = 0.95：
    期望 bfw_resent = 32（合法同值重发，只计次数与字节）、其余核对项为 0。
    另对 RU 0 的反解析消息做变异，确认核对器能报出：重发值改变、复用引用到未定义 beamId、U-plane 漏发/重复/额外位置、C-plane 漏发。"""
    import copy
    import model_dfh as MD
    mt = MD.margin_table()
    su = MD.setup(4199, -70, B=8)
    V = MD.Views(su, mt)
    G, N = su['G'], su['N']
    subs = [(1 << N) - 1] * G
    qmap = [('bfp', 7)] * 8
    qmap[3] = ('bfp', 6)
    sc = V.score_for('7-2x', subs)
    sol = MD.make_sol('7-2x', qmap, [0.95] * G, G)
    enc = MD.blind_se(sc, sol)[3]
    ser = MD.serialize(sc, sol, enc)
    ck = ser['checks']
    ok = bool(ser['ok'] and ck['bfw_resent'] == 32 and ck['bfw_value_changed'] == 0)
    res, msgs, _, _ = MD.build_parse(sc, sol, enc, 0)

    def run_chk(ms):
        c = MD.new_checks()
        MD._check_msgs(sc.st, '7-2x', 0, sol['qmap'], enc, ms, c)
        return MD.bad_of(c), c['bfw_resent']
    base_bad, base_resent = run_chk(msgs)
    ok &= not base_bad

    def first_bundle(ms, want_resend=None, want_disable=None):
        seen = set()
        for i, m in enumerate(ms):
            if m['plane'] != 'C':
                continue
            for j, sec in enumerate(m['sections']):
                for k, x in enumerate(sec['exts']):
                    if x['type'] != 11:
                        continue
                    for h, bd in enumerate(x['bundles']):
                        tk = (m['eaxc'], bd['beam_id'])
                        hit = ((want_disable is not None and bool(x['disable']) == want_disable) and
                               (want_resend is None or (tk in seen) == want_resend))
                        if not x['disable']:
                            seen.add(tk)
                        if hit:
                            return i, j, k, h
        return None
    muts = {}
    loc = first_bundle(msgs, want_resend=True, want_disable=False)
    if loc:
        ms = copy.deepcopy(msgs)
        i, j, k, h = loc
        w = np.asarray(ms[i]['sections'][j]['exts'][k]['bundles'][h]['w'], np.int64).copy()
        w.flat[0] += 1
        ms[i]['sections'][j]['exts'][k]['bundles'][h]['w'] = w
        muts['resend_value_changed'] = dict(expect=['bfw_value_changed'], bad=run_chk(ms)[0])
    loc = first_bundle(msgs, want_disable=True) or first_bundle(msgs, want_resend=True, want_disable=False)
    if loc:                                                   # 该段改为复用（disableBFWs = 1），一个 bundle 指向未定义 beamId
        ms = copy.deepcopy(msgs)
        i, j, k, h = loc
        ms[i]['sections'][j]['exts'][k]['disable'] = True
        ms[i]['sections'][j]['exts'][k]['bundles'][h]['beam_id'] = 30000
        muts['reuse_undefined_beamid'] = dict(expect=['bfw_undefined_ref', 'beamid_wrong'], bad=run_chk(ms)[0])
    iu = [i for i, m in enumerate(msgs) if m['plane'] == 'U']
    ic = [i for i, m in enumerate(msgs) if m['plane'] == 'C']
    ms = [m for i, m in enumerate(msgs) if i != iu[0]]
    muts['u_drop_message'] = dict(expect=['u_cover_missing'], bad=run_chk(ms)[0])
    ms = copy.deepcopy(msgs) + [copy.deepcopy(msgs[iu[0]])]
    muts['u_duplicate_message'] = dict(expect=['u_cover_dup'], bad=run_chk(ms)[0])
    extra = copy.deepcopy(msgs[iu[0]])
    extra['eaxc'] = extra['eaxc'] + 100                       # 另一个 RU 的同层 eAxC：本 RU 不应发
    muts['u_extra_eaxc'] = dict(expect=['u_cover_extra'], bad=run_chk(copy.deepcopy(msgs) + [extra])[0])
    ms = [m for i, m in enumerate(msgs) if i != ic[-1]]
    muts['c_drop_last_message'] = dict(expect=['c_cover_missing'], bad=run_chk(ms)[0])
    for v in muts.values():
        v['caught'] = all(k in v['bad'] for k in v['expect'])
        ok &= v['caught']
    ok &= len(muts) == 6
    rec('A13_codex_resend_case', ok, checks=ck, bfw_resent=ck['bfw_resent'], resent_bundle_bytes=ck['bfw_resent_bundles_bytes'],
        total=ser['total'], ru0_base_bad=base_bad, ru0_resent=base_resent, mutations=muts,
        note='合法同值重发计入线路字节（帧按实际重发构造），不算错误；变异均被对应核对项捕获')


# ---------------------------------------------------------------- 主流程

def phase_accept(a, run):
    cd.single_thread()
    run.meta['dims'] = cd.set_dims(32)
    t0 = time.perf_counter()
    only = set(a.only or [])

    def want(k):
        return not only or k in only
    if want('A1'):
        ok, chk = a1_shapes(32)
        rec('A1_shapes_M32', ok, **chk)
    if want('A2'):
        a2()
    if any(want(k) for k in ('A3', 'A4', 'A5', 'A6', 'A8', 'A9', 'A10', 'A11')):
        MD, SR, su, V, ref = ref_state()
        run.log('参考', ref['wire'], ref['ru_prg'])
        steps = (('A3', lambda: a3(MD, su, V, ref)), ('A4', lambda: a4_a5(MD, su, V, ref)), ('A6', lambda: a6(MD, SR, su, V, ref)),
                 ('A8', lambda: a8(MD, su, V, ref)), ('A9', lambda: a9(MD, su, V, ref)), ('A10', lambda: a10(MD, su, V, ref)),
                 ('A11', lambda: a11(MD, su, V, ref)))
        for k, f in steps:
            if want(k) or (k == 'A4' and want('A5')):
                f()
    if want('A7'):
        a7()
    if want('A12'):
        a12(run)
    if want('A13'):
        a13()
    run.save_json('accept.json', dict(results=RES, seconds=time.perf_counter() - t0,
                                      all_ok=all(v['ok'] for v in RES.values())))
    run.log('验收', {k: v['ok'] for k, v in RES.items()})
    return all(v['ok'] for v in RES.values())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sub', default=None)
    p.add_argument('--out', default=None)
    p.add_argument('--tag', default=None)
    p.add_argument('--only', nargs='*', default=None, help='只跑这些项（A1 … A12），默认全部')
    a = p.parse_args()
    if a.sub == 'ws4':
        a12_sub(a.out)
        return
    run = cd.Run('dfh_accept', vars(a), a.tag)
    cd.main_guard(run, lambda r: phase_accept(a, r))


if __name__ == '__main__':
    main()
