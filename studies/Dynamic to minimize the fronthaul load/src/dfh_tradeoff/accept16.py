"""DFH-20261203-01 · 16 RU 验收（登记见主题根 experiments.md）。

  B1  M = 64 维度与形状：cand3.M/N_RU、State.W、掩码、功率与天线 IQ 形状、两切分 eAxC 数、账单逐 RU 条目。
  B2  独立 D05：按 RU 数分组的批量 SVD 伪逆 ZF 与逐 RU 映射 MRT（不经 zf2），全部 65535 个整 RU 子集、三档噪声，
      对 sweep16.d05_layout（zf2、分块、跨噪声共用）比较 T、ZF 上限、MRT 参考与主导者（相对差 ≤ 1e-10），逐 PRG 最大值。
      另核对分块不变：3 个 PRG 上 CHUNK = 4096 与不分块的理想值相对差 ≤ 1e-12（另报是否逐位相同），单噪声与三噪声同算逐位相同。
  B3  链：逐 PRG 嵌套、每档恰 n 个 RU、n = 16 为全开；用 B2 的独立理想值独立重推后向删除链并逐项比较。
  B4  手算天线 IQ、BFP5 逐块、SE 11 fx16 权值与层口重构（accept_dfh.a3，链状态 n = 8）。
  B5  异宽相邻 PRB 的完整序列化/逐帧反解析与 SE 11 拆段（accept_dfh.a4_a5，链状态 n = 8）。
  B6  局部 SE 对整状态直算、se_indep（accept_dfh.a8）。
  B7  128 slot 功率显式重算（accept_dfh.a9）。
  B8  快慢账本 0 B，含 6 次完整序列化（accept_dfh.a10，24 个随机逐 PRG 状态）。
  B9  逐 PRB 打分在统一格式时与 score4 逐位相同（accept_dfh.a11）。
  B10 两切分一致条件与计费：同一链与 T、同一信道与 'sel'/'chk' 符号、同一 ZF 权值；账单 16 个 RU 条目、未激活 RU 0 B、
      逐 RU 之和等于总额、RU-PRG 数 = n·G；链状态 n = 1、8、16 的线路字节随 n 的变化记录。
"""

import os

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'

import argparse                                                   # noqa: E402
import json                                                       # noqa: E402
import math                                                       # noqa: E402
import time                                                       # noqa: E402
from concurrent.futures import ProcessPoolExecutor               # noqa: E402

import numpy as np                                                # noqa: E402

import common_dfh as cd                                           # noqa: E402

D_ACC = 4400
N_MID = 8


def popcount(x):
    return bin(int(x)).count('1')


# ---------------------------------------------------------------- B2/B3 独立 D05 与链

def d05_indep16(d, noises=(-90, -70, -50), M=64, B=50, kappa=0.98):
    import env2
    D = env2.drop(d, M, 4, 4, B, 0.0)
    H = D['H']
    assert np.array_equal(D['H'], D['Hh'])
    N, U, P = M // 4, 4, env2.P_MAX
    s2 = [10 ** (n / 10) for n in noises]
    subs = np.arange(1, 1 << N)
    pops = np.array([popcount(s) for s in subs])
    G = B // 2
    vz = np.full((len(noises), G, len(subs)), -np.inf)
    vm = np.full((len(noises), G, len(subs)), -np.inf)
    legal_any = np.zeros(G, bool)
    for g in range(G):
        H0 = H[2 * g]
        vmap = np.array([int(np.argmax([np.sum(np.abs(H0[u, 4 * r:4 * r + 4]) ** 2) for u in range(U)])) for r in range(N)])
        amax = np.array([np.max(np.abs(H0[vmap[r], 4 * r:4 * r + 4])) for r in range(N)])
        for n in range(1, N + 1):
            idx = np.flatnonzero(pops == n)
            ss = subs[idx]
            rus = np.array([[r for r in range(N) if (int(s) >> r) & 1] for s in ss])          # [C, n]
            ants = (rus[:, :, None] * 4 + np.arange(4)[None, None]).reshape(len(ss), -1)    # [C, 4n]
            Hs = np.transpose(H0[:, ants], (1, 0, 2))                                       # [C, U, 4n]
            sv = np.linalg.svd(Hs, compute_uv=False)
            ok = sv[:, -1] ** 2 > 1e-12 * sv[:, 0] ** 2
            Wt = np.linalg.pinv(Hs)                                                         # [C, 4n, U]
            q = np.sum(np.abs(Wt) ** 2, axis=2)
            Wz = Wt * np.sqrt(P / q.max(1))[:, None, None]
            serv = vmap[rus]                                                                # [C, n]
            leg = np.array([len(set(x)) == U for x in serv])
            legal_any[g] |= leg.any()
            Wm = np.zeros((len(ss), 4 * n, U), complex)
            for i in range(n):
                r = rus[:, i]
                for k in range(4):
                    j = 4 * r + k
                    Wm[np.arange(len(ss)), 4 * i + k, vmap[r]] = math.sqrt(P) * np.conj(H0[vmap[r], j]) / amax[r]
            for W, out, okw in ((Wz, vz, ok), (Wm, vm, leg)):
                tot = np.zeros((len(noises), len(ss)))
                for b in (2 * g, 2 * g + 1):
                    Hb = np.transpose(H[b][:, ants], (1, 0, 2))
                    A = Hb @ W                                                              # [C, U, U]
                    P2 = np.abs(A) ** 2
                    sig = np.einsum('cuu->cu', P2)
                    inter = P2.sum(2) - sig
                    for kk, s in enumerate(s2):
                        tot[kk] += np.sum(np.log2(1 + sig / (inter + s)), axis=1)
                out[:, g, idx] = np.where(okw[None], tot, -np.inf)
    res = {}
    for kk, noise in enumerate(noises):
        zf = float(np.sum(vz[kk].max(1)))
        legal = bool(legal_any.all())
        mrt = float(np.sum(vm[kk].max(1))) if legal else None
        F = 'mrt' if (legal and mrt > zf) else 'zf'
        res[str(noise)] = dict(T=kappa * (mrt if F == 'mrt' else zf) / B, zf_ub=zf / B, mrt=None if mrt is None else mrt / B,
                               F=F, prg_zf_max=vz[kk].max(1).tolist(), prg_mrt_max=vm[kk].max(1).tolist())
    return res, vz


def chain_indep(vz_k, N=16):
    """独立重推：每个 PRG 从全开逐级删 RU，取删后值最大者，并列取整数最小者。另报每步最大与次大候选的相对间隔。"""
    G = vz_k.shape[0]
    chains, min_gap = [], np.inf
    for g in range(G):
        cur = set(range(N))
        ch = {N: sum(1 << r for r in cur)}
        while len(cur) > 1:
            cand = []
            for r in sorted(cur):
                s = sum(1 << x for x in cur if x != r)
                cand.append((float(vz_k[g, s - 1]), s))
            vals = sorted({v for v, _ in cand}, reverse=True)
            if len(vals) > 1 and np.isfinite(vals[0]) and np.isfinite(vals[1]):
                min_gap = min(min_gap, (vals[0] - vals[1]) / abs(vals[0]))
            best = max(v for v, _ in cand)
            s_pick = min(s for v, s in cand if v == best)
            cur = {r for r in range(N) if (s_pick >> r) & 1}
            ch[len(cur)] = s_pick
        chains.append([ch.get(n, 0) for n in range(N + 1)])
    return np.array(chains).T, min_gap


def part_d05(d):
    cd.single_thread()
    cd.set_dims(64)
    import env2
    import zf2
    import sweep16 as SW
    t0 = time.perf_counter()
    info = SW.d05_layout(d)
    t_main = time.perf_counter() - t0
    t0 = time.perf_counter()
    ind, vz_ind = d05_indep16(d)
    t_ind = time.perf_counter() - t0
    out, ok = {}, True
    for nk, nz in info['noises'].items():
        r = ind[nk]
        row = dict(T=nz['T'], T_indep=r['T'], rel_T=abs(nz['T'] - r['T']) / r['T'], F=nz['F_ref'], F_indep=r['F'],
                   zf_ub=nz['zf_ub'], zf_ub_indep=r['zf_ub'], rel_zf=abs(nz['zf_ub'] - r['zf_ub']) / r['zf_ub'],
                   mrt=nz['se_ref_mrt'], mrt_indep=r['mrt'], zf_reaches=nz['zf_reaches'])
        row['rel_mrt'] = (abs(nz['se_ref_mrt'] - r['mrt']) / r['mrt']) if r['mrt'] is not None else None
        ch_i, gap = chain_indep(vz_ind[list(info['noises']).index(nk)])
        ch_m = np.array(nz['chain'])
        row.update(chain_equal=bool(np.array_equal(ch_i[1:], ch_m[1:])), chain_min_rel_gap=gap,
                   chain_nested=nz['chain_nested'], chain_popcount_ok=nz['chain_popcount_ok'],
                   chain_full=bool(all(x == (1 << 16) - 1 for x in nz['chain'][16])), chain_se=nz['chain_se'],
                   best_size_se=nz['best_size_se'])
        ok &= (row['rel_T'] <= 1e-10 and row['rel_zf'] <= 1e-10 and row['F'] == row['F_indep'] and
               (row['rel_mrt'] is None or row['rel_mrt'] <= 1e-10) and row['chain_equal'] and row['chain_nested'] and
               row['chain_popcount_ok'] and row['chain_full'])
        out[nk] = row
    # 分块不变（3 个 PRG，不分块对 CHUNK）
    D = env2.drop(d, 64, 4, 4, 50, 0.0)
    groups = env2.prgs(50, 2)
    subs = np.arange(1, 1 << 16, dtype=np.int64)
    masks = ((subs[:, None] >> (np.arange(64) // 4)[None]) & 1).astype(bool)
    s2s = [env2.noise_mw(n) for n in (-90, -70, -50)]
    chunk_bad, chunk_rel, chunk_bitwise = 0, 0.0, True
    for gi in (0, 12, 24):
        g = groups[gi]
        e_full = zf2.eval_masks(D['Hh'][g], D['H'][g], masks, env2.P_MAX, s2s, 'zf', 4)[0]
        e_ch = np.concatenate([zf2.eval_masks(D['Hh'][g], D['H'][g], masks[a:a + SW.CHUNK], env2.P_MAX, s2s, 'zf', 4)[0]
                               for a in range(0, len(subs), SW.CHUNK)], axis=1)
        fin = np.isfinite(e_full)
        same_inf = np.array_equal(fin, np.isfinite(e_ch))
        rel = float(np.max(np.abs(e_full[fin] - e_ch[fin]) / np.abs(e_full[fin]))) if fin.any() else 0.0
        chunk_bad += int(not same_inf or rel > 1e-12)
        chunk_bitwise &= bool(np.array_equal(e_full, e_ch))
        e_one = [zf2.eval_masks(D['Hh'][g], D['H'][g], masks[:4096], env2.P_MAX, [s], 'zf', 4)[0][0] for s in s2s]
        chunk_bad += int(not all(np.array_equal(e_one[k], e_full[k, :4096]) for k in range(3)))
        chunk_rel = max(chunk_rel, rel)
    ok &= chunk_bad == 0
    return dict(ok=bool(ok), rows=out, chunk_mismatch=chunk_bad, chunk_rel_max=chunk_rel, chunk_bitwise=chunk_bitwise,
                n_subsets=info['n_subsets'], seconds_main=t_main, seconds_indep=t_ind), info


def part_state(d, info):
    """B1、B4–B10：链状态 n = 8 上复用 accept_dfh 的检查项（M = 64）。"""
    cd.single_thread()
    cd.set_dims(64)
    import accept_dfh as AD
    import cand3 as C
    import exp3 as E
    import model_dfh as MD
    import sweep16 as SW
    AD.RES.clear()
    nz = info['noises']['-70']
    mt = MD.margin_table()
    su = SW.make_su(info, nz)
    V = MD.Views(su, mt)
    ch = nz['chain']
    ref = dict(subs=ch[N_MID])
    # B1
    st = V.state(ch[N_MID])
    P_, _ = C.power71_full(st, ('bfp', 9), [1.0] * st.n_prg, n=2, prbs=[0, 2])
    x = C.ant_iq(st, 0, st.layer_grid('sel')[0], 1.0)
    led = E.Ledger(st, '7-1', E.P0)
    e71 = [s.eaxc for r in range(C.N_RU) for s in led.streams(r, [('bfp', 9)] * st.B, None)]
    led2 = E.Ledger(st, '7-2x', E.P0)
    e72 = [s.eaxc for r in range(C.N_RU) for s in led2.streams(r, [('bfp', 9)] * st.B, [('fx', 16)] * st.n_prg)]
    act_any = [r for r in range(16) if any((s >> r) & 1 for s in ch[N_MID])]
    chk = dict(M=C.M, N_RU=C.N_RU, W_shape=list(st.W[0].shape), masks_len=len(st.masks[0]), power_shape=list(P_.shape),
               ant_iq_shape=list(x.shape), act_ru_g0=st.act_ru(0), chain_g0=ch[N_MID][0], n_eaxc_71=len(e71),
               n_eaxc_72=len(e72), ru_any_active=act_any)
    ok = (C.M == 64 and C.N_RU == 16 and chk['W_shape'] == [64, 4] and chk['masks_len'] == 64 and
          chk['power_shape'] == [50, 64] and chk['ant_iq_shape'] == [14, 64, 12] and
          chk['act_ru_g0'] == [r for r in range(16) if (ch[N_MID][0] >> r) & 1] and len(chk['act_ru_g0']) == N_MID and
          chk['n_eaxc_71'] == 4 * len(act_any) and chk['n_eaxc_72'] == 4 * len(act_any))
    AD.rec('B1_shapes_M64', ok, **chk)
    # B4–B9
    for k, f in (('B4', AD.a3), ('B5', AD.a4_a5), ('B6', AD.a8), ('B7', AD.a9), ('B8', AD.a10), ('B9', AD.a11)):
        t = time.perf_counter()
        f(MD, su, V, ref)
        print(k, f'{time.perf_counter() - t:.1f}s', flush=True)
    # B10 两切分一致与计费
    r10 = {}
    sa, sb = V.score_for('7-1', ch[N_MID]), V.score_for('7-2x', ch[N_MID])
    same_sym = all(np.array_equal(sa.st.layer_grid(k)[0], sb.st.layer_grid(k)[0]) for k in ('sel', 'chk'))
    same_W = all(np.array_equal(a, b) for a, b in zip(sa.st.W, sb.st.W))
    same_H = np.array_equal(sa.st.D['H'], sb.st.D['H'])
    bad = 0
    for n in (1, N_MID, 16):
        for split in ('7-1', '7-2x'):
            bl = MD.bill(split, ch[n], MD.uniform(('bfp', 9), 50), 50, 16)
            per = bl['per_ru']
            inact = [r for r in range(16) if not any((s >> r) & 1 for s in ch[n])]
            ru_prg = sum(popcount(s) for s in ch[n])
            bad += int(len(per) != 16 or sum(p[0] for p in per) != bl['frame'] or sum(p[2] for p in per) != bl['wire'] or
                       any(per[r][0] != 0 for r in inact) or ru_prg != n * 25)
            r10[f'{split}_n{n}'] = dict(wire=bl['wire'], frames=bl['frames'], inactive_rus=inact, ru_prg=ru_prg)
    ok10 = same_sym and same_W and same_H and bad == 0
    AD.rec('B10_split_consistency_billing', ok10, same_symbols=same_sym, same_W=same_W, same_H=same_H, bill_mismatch=bad,
           **r10)
    return dict(AD.RES)


def phase(a, run):
    t0 = time.perf_counter()
    res = {}
    with ProcessPoolExecutor(2) as ex:
        f1 = ex.submit(part_d05, D_ACC)
        r2, info = f1.result()
        res['B2_B3_d05_chain_independent'] = r2
        run.log('B2/B3', r2['ok'], {k: (v['rel_T'], v['chain_equal']) for k, v in r2['rows'].items()})
        run.save_json('d05_4400.json', info)
        f2 = ex.submit(part_state, D_ACC, info)
        res.update(f2.result())
    cd.set_dims(64)
    import accept_dfh  # noqa: F401
    import model_dfh  # noqa: F401
    import sweep16  # noqa: F401
    allok = all(v['ok'] for v in res.values())
    run.save_json('accept.json', dict(results=res, seconds=time.perf_counter() - t0, all_ok=allok))
    run.log('验收', {k: v['ok'] for k, v in res.items()})
    return allok


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tag', default=None)
    a = p.parse_args()
    cd.set_dims(64)
    run = cd.Run('s16_accept', vars(a), a.tag)
    cd.main_guard(run, lambda r: phase(a, r))


if __name__ == '__main__':
    main()
