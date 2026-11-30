"""M3-A3：M3-02 的数值验收（任务书 tasks/brief_M3_02.md“求解、统计和停止条件”与半 PRB DMRS 要求）。

(a) 长度快路径（fast3）与 ledger3 逐帧交叉验证：
    - M3-01 的全部非选择性验收用例（A2、A3、A4、A5、A6、A7、A8b），对照其登记的预期字节；
    - 冻结测试状态上的随机合法配置（5 种 profile × 2 个切分）；
    - 合成的 1 PRB 与 50 PRB 状态（随机激活）。
    选择性发送的长度依赖逐 PRB 掩码，快路径不支持，搜索中也不使用。
(b) 1 PRB（B = 1、PRG = 2 只有一个 PRG）：逐 PRB 与统一配置的搜索域相同，最优字节与配置须一致（两个切分）。
(c) 20 个 B = 4 状态的独立穷举：在缩小的配置族上，对每个组合用精确复打分（真实重编码）与 ledger3（size_only，
    与 fast3 不同的实现）求最少字节解；与分支定界（快路径 + 近似打分 + 精确复打分）比较最优字节。
(d) 半 PRB DMRS 的调制压缩：7-2x、4 层（两个 CDM 组），用复核样本的真实编码整数构造完整帧，parse3 反解析后，
    按解析出的 reMask、SE 5（mcScaleReMask、csf、mcScaleOffset）与 SE 4 解码，与打分所用的重构 ŝ 逐 RE 比较。
"""

import argparse
import itertools
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import accept3 as A3
import cand3 as C
import common3 as cm
import exp3 as E
import fast3
import ledger3 as L
import parse3 as Q
import proto3 as P


def eaxc_dicts(streams, n_prg):
    out = []
    for si, st in enumerate(streams):
        base = 1 + si * n_prg if st.beam_base is None else st.beam_base
        bfw = st.bfw
        out.append(dict(cfg=st.cfg, beam_base=base,
                        bfw_fmt=(lambda g, bfw=bfw: (bfw[g]['comp'] if 'comp' in bfw[g] else bfw['comp'])) if bfw else None,
                        mod_ext_bytes=(lambda comp, tag, dm=st.dmrs_remask: 8 if (tag == 'dmrs' and dm is not None) else 4)))
    return out


def part_a():
    out = []
    T14, T1 = L.SlotTemplate(), L.SlotTemplate(1, (0,), ())
    bfp9 = P.Comp(1, 9)
    cases = []
    for n in (1, 4, 50):
        cases.append((f'A2 7-2x {n} PRB', A3.streams_72(4, n, 2, lambda b, c: bfp9), n, T14, A3.P0, '7-2x', None, 'messages',
                      {1: 3166, 4: 7918, 50: 81990}[n]))
        act = {0: set(range(n)), 1: set(range(n)), 2: set(b for b in range(n) if b < 2)}
        st = [L.Stream(eaxc=j, cfg=(lambda j: lambda b, c: bfp9 if b in act[j] else None)(j), payload=A3.rand_payload(j)) for j in act]
        cases.append((f'A2 7-1 {n} PRB', st, n, T14, A3.P0, '7-1', None, 'messages', {1: 2390, 4: 5134, 50: 41478}[n]))
    cases.append(('A3 静态 BFP9', A3.streams_72(4, 4, 2, lambda b, c: bfp9), 4, T14, A3.P0, '7-2x', bfp9, 'messages', 7722))
    for pat, exp in (([9, 9, 7, 7], 2114), ([9, 7, 9, 7], 2298)):
        cases.append((f'A4 {pat}', [L.Stream(eaxc=0, cfg=(lambda pat: lambda b, c: P.Comp(1, pat[b]))(pat), payload=A3.rand_payload(5))],
                      4, T14, A3.P0, '7-1', None, 'messages', exp))
    for prof, exp, lab in ((A3.P0, 182, '复用'), (P.Profile(beam_contention_control=True), 194, '重发')):
        cases.append((f'A5 同 PRG 两码（{lab}）', A3.streams_72(1, 2, 2, lambda b, c: P.Comp(1, 5 if b == 0 else 7), seed=7), 2, T1,
                      prof, '7-2x', None, 'messages', exp))
    cases.append(('A5 逐 PRG 权值格式', A3.streams_72(1, 4, 2, lambda b, c: bfp9, bfw_comp=lambda g: P.Comp(1, 9 if g == 0 else 7),
                                                      seed=9), 4, T1, A3.P0, '7-2x', None, 'messages', 248))
    cases.append(('A6 50 PRB 16 位单符号', [L.Stream(eaxc=0, cfg=lambda b, c: P.Comp(0, 16), payload=A3.rand_payload(13))], 50, T1,
                  A3.NOCAT, '7-1', None, 'messages', 2544))          # U-plane 2480（M3-01 A6）+ C-plane 短帧 64
    cases.append(('A7 不串接', A3.streams_72(4, 4, 2, lambda b, c: bfp9), 4, T14, A3.NOCAT, '7-2x', None, 'messages', 8824))
    for smode, exp in (('messages', 4790), ('se6', 4308)):
        sts = [L.Stream(eaxc=l, cfg=lambda b, cls: P.Comp(4, 1 if cls == 'dmrs' else 4), payload=A3.rand_payload(40 + l),
                        bfw=A3.rand_bfw(300 + l, 2, lambda g: bfp9)) for l in range(4)]
        cases.append((f'A8b 调制压缩 {smode}', sts, 4, T14, A3.P0, '7-2x', None, smode, exp))
    for name, sts, n, tm, prof, split, static, smode, exp in cases:
        res = L.build_slot(sts, n, 2, tm, prof, split, static=static, symbol_mode=smode)
        fr_l = [f['record']['frame_bytes'] for f in res.frames]
        fr_f = fast3.ru_frames(eaxc_dicts(sts, -(-n // 2)), n, 2, tm, prof, split, static=static is not None, symbol_mode=smode)
        out.append(dict(name=f'(a) {name}', ok=fr_l == fr_f and sum(fr_f) == exp, expected=exp, ledger=sum(fr_l), fast=sum(fr_f),
                        frames=len(fr_l)))
    return out


class FakeState:
    """只含账本所需字段的合成状态（随机激活），用于 1/50 PRB 的长度验收。"""

    def __init__(self, B, masks, qm=6):
        self.B, self.prg, self.qm, self.tmpl = B, 2, qm, L.SlotTemplate()
        self.groups = [list(range(s, min(s + 2, B))) for s in range(0, B, 2)]
        self.n_prg = len(self.groups)
        self.masks = masks
        self.data_syms = [s for s in self.tmpl.pdsch if s not in self.tmpl.dmrs]

    def prg_of(self, b):
        return b // 2

    def act_ant(self, g):
        return np.flatnonzero(self.masks[g])

    def act_ru(self, g):
        return [r for r in range(4) if self.masks[g][r * 4:(r + 1) * 4].any()]


def random_ledger_checks(items, n_trials=3, seed=0):
    rng = np.random.default_rng(seed)
    n = bad = 0
    ex = []
    states = []
    for it in items:
        masks = [np.array([(int(k) >> j) & 1 for j in range(16)], bool) for k in it['greedy_back']['masks']]
        states.append(FakeState(4, masks))
    for B in (1, 50):
        for _ in range(10):
            n_prg = -(-B // 2)
            masks = [rng.random(16) < 0.6 for _ in range(n_prg)]
            for m in masks:
                if m.sum() < 4:
                    m[:4] = True
            states.append(FakeState(B, masks))
    for st in states:
        for split in ('7-1', '7-2x'):
            for pname in ('P0', 'SE6', 'noconcat', 'min68', 'resend'):
                led = E.Ledger(st, split, E.PROFILES[pname], symbol_mode='se6' if pname == 'SE6' else 'messages')
                fam = C.IQ71 if split == '7-1' else C.IQ72
                for _ in range(n_trials):
                    q = [fam[i] for i in rng.integers(0, len(fam), st.B)]
                    w = None if split == '7-1' else [C.W72[i] for i in rng.integers(0, len(C.W72), st.n_prg)]
                    for r in range(4):
                        try:
                            a = led.ru_bytes(r, q, w, 'fast')
                            b = led.ru_bytes(r, q, w, 'ledger')
                        except P.ProtocolError as e:            # 如 50 PRB 时 SE 6 的 rbgMask 位数不够：两条路径都应拒绝
                            try:
                                led.ru_bytes(r, q, w, 'fast')
                                bad += 1
                            except (ValueError, P.ProtocolError):
                                pass
                            continue
                        n += 1
                        if a[1] != b[1]:
                            bad += 1
                            if len(ex) < 5:
                                ex.append(dict(B=st.B, split=split, profile=pname, q=q, w=w, r=r, fast=a[1], ledger=b[1]))
    return dict(name='(a) 随机合法配置逐帧交叉验证', ok=bad == 0, compared=n, mismatch=bad, examples=ex)


def one_prb_job(args):
    d, n, a = args
    cm.single_thread()
    import torch
    torch.set_num_threads(1)
    st = C.State(d, n, [np.array([(int(k) >> j) & 1 for j in range(16)], bool) for k in a['act']], a['T'], B=1)
    out = {}
    for split in ('7-1', '7-2x'):
        sc = E.Score(st, split, {})
        led = E.Ledger(st, split)
        uc = [E.prg_candidates(sc, 0, uniform_only=True)]
        ca = [E.prg_candidates(sc, 0)]
        u, _ = E.search(sc, led, uc, st.T, uniform=True)
        p, _ = E.search(sc, led, ca, st.T)
        out[split] = dict(uniform=None if u is None else (u['bytes'], [list(x) for x in u['qmap']], u['wmap']),
                          per_prb=None if p is None else (p['bytes'], [list(x) for x in p['qmap']], p['wmap']),
                          same=(u is None and p is None) or (u is not None and p is not None and u['bytes'] == p['bytes']))
    return d, n, out


def act1_job(d):
    cm.single_thread()
    return E.activations(d, B=1, prg=2)


def exhaust_job(args):
    """缩小配置族上的独立穷举：每个组合精确复打分 + ledger3 size_only 字节；对照分支定界。"""
    it = args
    cm.single_thread()
    import torch
    torch.set_num_threads(1)
    masks = [np.array([(int(k) >> j) & 1 for j in range(16)], bool) for k in it['greedy_back']['masks']]
    st = C.State(it['layout'], it['noise_dbm'], masks, it['T'])
    out = {}
    fam = {'7-1': [('bfp', 5), ('bfp', 7), ('bfp', 9), ('fx', 16)],
           '7-2x': ([('mod', 0), ('bfp', 5), ('bfp', 9)], [('bfp', 9), ('bfp', 5), ('fx', 16)])}
    for split in ('7-1', '7-2x'):
        sc = E.Score(st, split, {})
        led_fast = E.Ledger(st, split)
        led_ref = E.Ledger(st, split)
        t0 = time.perf_counter()
        ca = [E.prg_candidates(sc, g, fam=fam[split]) for g in range(2)]
        bb, info = E.search(sc, led_fast, ca, st.T)
        t_bb = time.perf_counter() - t0
        t0 = time.perf_counter()
        best = None
        n = 0
        if split == '7-1':
            space = [(list(q), None) for q in itertools.product(fam[split], repeat=4)]
        else:
            space = [(list(q), list(w)) for q in itertools.product(fam[split][0], repeat=4)
                     for w in itertools.product(fam[split][1], repeat=2)]
        for q, w in space:
            n += 1
            byt = sum(led_ref.ru_bytes(r, q, w, 'ledger')[0] for r in range(4))
            if best is not None and byt >= best[0]:
                continue
            cs0 = []
            for g in range(2):
                qs = q[2 * g:2 * g + 2]
                cs0.append(sc.scale71(g, qs) if split == '7-1' else sc.scale72(g, qs, w[g])[0])
            cs, se_x, okx, _ = sc.exact(q, w, cs0)
            if okx and se_x >= st.T - E.TOL:
                best = (byt, q, w, se_x)
        t_ex = time.perf_counter() - t0
        out[split] = dict(bb=None if bb is None else bb['bytes'], exhaustive=None if best is None else best[0], n_space=n,
                          same=(bb is None and best is None) or (bb is not None and best is not None and bb['bytes'] == best[0]),
                          bb_info=info, t_bb=t_bb, t_exhaustive=t_ex,
                          bb_cfg=None if bb is None else [bb['qmap'], bb['wmap']],
                          ex_cfg=None if best is None else [best[1], best[2]])
    return it['layout'], it['noise_dbm'], out


def part_d(item):
    """半 PRB DMRS 调制压缩的帧反解析与解码比较。"""
    masks = [np.array([(int(k) >> j) & 1 for j in range(16)], bool) for k in item['greedy_back']['masks']]
    st = C.State(item['layout'], item['noise_dbm'], masks, item['T'])
    sc = E.Score(st, '7-2x', {})
    sol = E.fixed_eval(sc, E.Ledger(st, '7-2x'), [('mod', 0)] * 4, [('bfp', 9)] * 2)
    S = st.layer_grid('chk')[0]
    xh_b, enc = E.recon_slot(sc, sol, S)
    shat, rr = E.layer_recon_on(st, ('mod', 0), S)
    led = E.Ledger(st, '7-2x')
    fs = C.ucodec(('mod', 0), 1.0).full_scale
    worst, n_cmp, groups_seen, n_zero = 0.0, 0, set(), 0
    for r in range(4):
        sts = led.streams(r, sol['qmap'], sol['wmap'], payload=lambda k: None, bfw_enc=enc.get('bfw'))
        if not sts:
            continue

        def payload_for(u):
            def f(sym, prbs, comp):
                return None, np.array([enc[(u, b)][1][sym] for b in prbs]), None
            return f
        for s_ in sts:
            s_.payload = payload_for(s_.eaxc % 100)
        res = L.build_slot(sts, 4, 2, st.tmpl, E.P0, '7-2x')
        cfg = dict(vlan=True, static_comp=None, udcomplen=False, n_trx=4, min_payload=E.P0.min_payload)
        cmap, umsgs = {}, []
        for f in res.frames:
            _, ms = Q.parse_frame(f['bytes'], cfg)
            for m in ms:
                if m['plane'] == 'C':
                    for s in m['sections']:
                        cmap[(m['eaxc'], s['section_id'])] = s
                else:
                    umsgs.append(m)
        for m in umsgs:
            u = m['eaxc'] % 100
            sym = m['hdr']['symbol']
            for s in m['sections']:
                cs = cmap[(m['eaxc'], s['section_id'])]
                ext = cs['exts']
                w = s['width']
                se4 = [e for e in ext if e['type'] == 4]
                se5 = [e for e in ext if e['type'] == 5]
                if se5:
                    raw = se5[0]['raw']
                    nbits = se5[0]['ext_len'] * 32 - 16
                    bits = format(raw, f'0{nbits}b')
                    mask, csf, off = int(bits[0:12], 2), int(bits[12], 2), int(bits[13:28], 2)
                    groups_seen.add(u // 2)
                else:
                    raw = se4[0]['raw']
                    bits = format(raw, '016b')
                    csf, off, mask = int(bits[0], 2), int(bits[1:16], 2), 0xFFF
                if cs['re_mask'] != mask and se5:
                    raise AssertionError('reMask 与 mcScaleReMask 不一致')
                from oran.compression import decode_scaler
                import torch
                scaler = float(decode_scaler(torch.tensor(off)))
                for p_, b in enumerate(range(s['start_prb'], s['start_prb'] + s['num_prb'])):
                    for k in range(12):
                        on = (mask >> (11 - k)) & 1              # mcScaleReMask / reMask 最高位为最低频 RE
                        iv, qv = s['iq'][p_][k]
                        if on:
                            fx_i = iv / 2 ** (w - 1) + (2.0 ** -w if csf else 0.0)
                            fx_q = qv / 2 ** (w - 1) + (2.0 ** -w if csf else 0.0)
                            val = fs * scaler * math.sqrt(2) * complex(fx_i, fx_q)
                        else:
                            val = 0.0
                            n_zero += 1
                        ref = shat[u, sym, 12 * b + k]
                        worst = max(worst, abs(val - ref))
                        n_cmp += 1
    return dict(name='(d) 半 PRB DMRS 调制压缩反解析解码', ok=worst < 1e-12 and groups_seen == {0, 1}, max_abs_diff=worst,
                n_re=n_cmp, n_unpopulated=n_zero, cdm_groups=sorted(groups_seen))


def main():
    cm.single_thread()
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    run = cm.Run('m3_accept2', vars(a), tag=a.tag)
    fz = E.load_frozen()
    feas = [it for it in fz['states'] if it['exact_feasible'] and it['greedy_back']['found']]
    res = []
    t = time.perf_counter()
    res += part_a()
    res.append(random_ledger_checks(feas[:40]))
    run.log('(a)', f'{time.perf_counter() - t:.1f}s', [(x['name'], x['ok']) for x in res])
    with ProcessPoolExecutor(a.workers) as ex:
        acts = dict(ex.map(act1_job, list(range(500, 520))))
        jobs = [(d, n, acts[d][str(n)]) for d in range(500, 520) for n in (-90, -70, -50) if acts[d][str(n)]['feasible']
                and acts[d][str(n)]['act'] is not None]
        ob = list(ex.map(one_prb_job, jobs))
        same = all(o[2][s]['same'] for o in ob for s in o[2])
        res.append(dict(name='(b) 1 PRB 逐 PRB 与统一配置最优一致', ok=same, n_states=len(ob), rows=ob))
        run.log('(b)', same, len(ob))
        sel = [it for it in feas if it['noise_dbm'] in (-90, -70, -50)][:20]
        exr = list(ex.map(exhaust_job, sel))
        same = all(o[2][s]['same'] for o in exr for s in o[2])
        res.append(dict(name='(c) 20 个状态缩小族上独立穷举与分支定界一致', ok=same, n_states=len(exr), rows=exr))
        run.log('(c)', same, len(exr))
    d = part_d([it for it in feas if it['noise_dbm'] == -70][0])
    res.append(d)
    run.log('(d)', d['ok'], d['max_abs_diff'], d['n_re'], d['cdm_groups'])
    ok = all(x['ok'] for x in res)
    run.save_json('accept2.json', dict(results=res, all_ok=ok))
    run.log('all_ok', ok)
    run.finish(ok)


if __name__ == '__main__':
    main()
