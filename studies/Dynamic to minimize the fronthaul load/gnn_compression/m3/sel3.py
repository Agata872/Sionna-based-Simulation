"""M3-P1：7-2x 导频对照（A.6）——普通调制压缩 IQ 与“调制压缩 + 选择性发送（方法 8）”的逐帧比较与波形验收。

两臂共用同一业务格、配置（逐 PRB 解）、报头规则与合并方式：
  普通臂：DMRS 方法 4，U-plane 每 PRB 12 RE，C-plane DMRS 段 reMask = 本 CDM 组 + SE 5（mcScaleReMask 同掩码）；
  A.6 臂：DMRS 方法 8（段头偶/奇 PRB 掩码 = 本 CDM 组），U-plane 只发 6 个 RE，C-plane SE 4、reMask 全 1。
(a) 波形：两臂的帧都用 parse3 反解析，按实际 scaler 与掩码解码，逐 RE 与 O-RU 重构（打分输入 ŝ，空 RE 为 0）比较，两臂之间也逐 RE 比较；
(b) 逐帧记录：IQ 位、段头掩码、SE 4/5、以太网补齐、帧数，按臂汇总差值；
(c) 4 PRB 全部训练噪声档状态（M3-E1 的每状态一组与逐 PRB 解）的两臂完整帧字节（P0 与 SE 6）。
"""

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import cand3 as C
import common3 as cm
import exp3 as E
import exp50 as X
import ledger3 as L
import parse3 as Q


def real_streams(led, r, qmap, wmap, enc, selective):
    out = []
    base = X.selective_streams(led, r, qmap, wmap) if selective else led.streams(r, qmap, wmap, payload=lambda k: None,
                                                                                 bfw_enc=enc.get('bfw'))
    ref = led.streams(r, qmap, wmap, payload=lambda k: None, bfw_enc=enc.get('bfw'))
    for s_, s0 in zip(base, ref):
        u = s_.eaxc % 100
        grp = u // 2

        def pay(sym, prbs, comp, u=u, grp=grp):
            iq = np.array([enc[(u, b)][1][sym] for b in prbs])
            if comp.meth in (5, 6, 7, 8):
                return None, iq * X.OCC[grp][None, :, None], np.tile(X.OCC[grp], (len(prbs), 1))
            return None, iq, None
        out.append(L.Stream(eaxc=s_.eaxc, cfg=s_.cfg, payload=pay, bfw=s0.bfw, beam_base=s_.beam_base,
                            dmrs_remask=None if selective else s0.dmrs_remask))
    return out


def decode(frames, fs):
    from oran.compression import decode_scaler
    import torch
    cfg = dict(vlan=True, static_comp=None, udcomplen=False, n_trx=C.K, min_payload=E.P0.min_payload)
    cmap, umsgs, items = {}, [], {}
    for f in frames:
        cnt, ms = Q.parse_frame(f['bytes'], cfg)
        for k, v in cnt.items():
            items[k] = items.get(k, 0) + v
        for m in ms:
            if m['plane'] == 'C':
                for s in m['sections']:
                    cmap[(m['eaxc'], s['section_id'])] = s
            else:
                umsgs.append(m)
    vals = {}
    for m in umsgs:
        u = m['eaxc'] % 100
        sym = m['hdr']['symbol']
        for s in m['sections']:
            cs = cmap[(m['eaxc'], s['section_id'])]
            se4 = [e for e in cs['exts'] if e['type'] == 4]
            se5 = [e for e in cs['exts'] if e['type'] == 5]
            if se5:
                bits = format(se5[0]['raw'], f"0{se5[0]['ext_len'] * 32 - 16}b")
                mask, csf, off = int(bits[0:12], 2), int(bits[12], 2), int(bits[13:28], 2)
            else:
                bits = format(se4[0]['raw'], '016b')
                csf, off, mask = int(bits[0], 2), int(bits[1:16], 2), cs['re_mask']
            scaler = float(decode_scaler(torch.tensor(off)))
            w = s['width']
            for p_, b in enumerate(range(s['start_prb'], s['start_prb'] + s['num_prb'])):
                sent = set(s['sent'][p_])
                for k in range(12):
                    on = ((mask >> (11 - k)) & 1) and (k in sent)
                    if on:
                        iv, qv = s['iq'][p_][k]
                        fx_i = iv / 2 ** (w - 1) + (2.0 ** -w if csf else 0.0)
                        fx_q = qv / 2 ** (w - 1) + (2.0 ** -w if csf else 0.0)
                        vals[(u, m['eaxc'] // 100, sym, b, k)] = fs * scaler * math.sqrt(2) * complex(fx_i, fx_q)
                    else:
                        vals[(u, m['eaxc'] // 100, sym, b, k)] = 0.0
    return vals, items


def wave_job(args):
    it, sol = args
    cm.single_thread()
    import torch
    torch.set_num_threads(1)
    st = X.mk_state(it)
    sc = E.Score(st, '7-2x', {})
    sol = dict(qmap=[tuple(q) for q in sol['qmap']], wmap=[tuple(w) for w in sol['wmap']], c=list(sol['c']))
    S = st.layer_grid('chk')[0]
    _, enc = E.recon_slot(sc, sol, S)
    shat = {q: E.layer_recon_on(st, q, S)[0] for q in set(sol['qmap'])}
    fs = C.ucodec(('mod', 0), 1.0).full_scale
    out = dict(layout=it['d'], noise=it['noise'], B=st.B, profiles={})
    for pname, sm in (('P0', 'messages'), ('SE6', 'se6')):
        out['profiles'][pname] = wave_one(st, sol, enc, shat, fs, sm)
    out['ok'] = all(v['ok'] for v in out['profiles'].values())
    return out


def wave_one(st, sol, enc, shat, fs, symbol_mode):
    out = {}
    dec, items, nfr, short = {}, {}, {}, {}
    for arm, sel in (('plain', False), ('selective', True)):
        led = E.Ledger(st, '7-2x', E.P0, symbol_mode)
        frames = []
        for r in range(C.N_RU):
            sts = real_streams(led, r, sol['qmap'], sol['wmap'], enc, sel)
            if not sts:
                continue
            res = L.build_slot(sts, st.B, st.prg, st.tmpl, E.P0, '7-2x', symbol_mode=symbol_mode)
            frames += res.frames
        dec[arm], items[arm] = decode(frames, fs)
        nfr[arm] = len(frames)
        short[arm] = sum(1 for f in frames if f['record']['frame_bytes'] <= E.P0.min_payload + E.P0.eth_overhead)
        items[arm]['frame_bytes'] = sum(f['record']['frame_bytes'] for f in frames) * 8
    worst_ref = {arm: 0.0 for arm in dec}
    worst_pair, n_re, n_zero = 0.0, 0, {arm: 0 for arm in dec}
    for key, v_p in dec['plain'].items():
        u, r, sym, b, k = key
        q = sol['qmap'][b]
        ref = shat[q][u, sym, 12 * b + k]
        for arm in dec:
            v = dec[arm].get(key)
            if v is None:
                raise AssertionError(f'{arm} 缺少 RE {key}')
            worst_ref[arm] = max(worst_ref[arm], abs(v - ref))
            n_zero[arm] += int(v == 0.0)
        worst_pair = max(worst_pair, abs(dec['selective'][key] - v_p))
        n_re += 1
    groups = sorted({(u // 2) for (u, r, sym, b, k) in dec['plain'] if sym in st.tmpl.dmrs})
    diff_items = {k: (items['selective'].get(k, 0) - items['plain'].get(k, 0)) / 8
                  for k in set(items['plain']) | set(items['selective'])}
    out.update(n_re=n_re, max_diff_vs_ref=worst_ref, max_diff_between_arms=worst_pair, n_zero=n_zero, cdm_groups=groups,
               frames=nfr, short_frames=short, bytes={arm: items[arm]['frame_bytes'] / 8 for arm in items},
               item_delta_bytes={k: v for k, v in sorted(diff_items.items()) if v != 0},
               ok=bool(max(worst_ref.values()) < 1e-12 and worst_pair < 1e-12 and groups == [0, 1]))
    return out


def bytes4_job(args):
    it, sols = args
    cm.single_thread()
    st = X.mk_state(it)
    out = dict(layout=it['d'], noise=it['noise'])
    for name, s_ in sols.items():
        qmap = [tuple(q) for q in s_['qmap']]
        wmap = [tuple(w) for w in s_['wmap']]
        o = {}
        for pname, sm in (('P0', 'messages'), ('SE6', 'se6')):
            a0 = X.arm_bytes(st, qmap, wmap, E.P0, sm, False)
            a1 = X.arm_bytes(st, qmap, wmap, E.P0, sm, True)
            o[pname] = dict(plain=a0['bytes'], selective=a1['bytes'], frames=(a0['n_frames'], a1['n_frames']),
                            short=(a0['n_short'], a1['n_short']),
                            delta_items={k: (a1['items'].get(k, 0) - a0['items'].get(k, 0)) for k in set(a0['items']) | set(a1['items'])
                                         if a1['items'].get(k, 0) != a0['items'].get(k, 0)})
        o['rows_bytes'] = s_['blind']['bytes_full']
        out[name] = o
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test50', default='m3_test50_20261129')
    ap.add_argument('--n-wave', type=int, default=6)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    run = cm.Run('m3_pilot', vars(a), tag=a.tag)
    fz = E.load_frozen()
    fzk = {(x['layout'], x['noise_dbm']): x for x in fz['states']}
    R4 = json.loads((cm.RESULTS_DIR / 'm3_test_20261129' / 'rows.json').read_text())['rows']
    R50 = json.loads((cm.RESULTS_DIR / a.test50 / 'rows.json').read_text())['rows']
    A50 = {(s['d'], s['noise']): s for s in json.loads((cm.RESULTS_DIR / 'm3_act50_20261129' / 'act50.json').read_text())['states']}
    rng = np.random.default_rng(5)

    def item4(r):
        f = fzk[(r['layout'], r['noise'])]
        src = f['greedy_back'] if f['greedy_back']['found'] else f['exact']
        return dict(d=r['layout'], noise=r['noise'], T=f['T'], B=4, masks=src['masks'])

    def item50(r):
        s = A50[(r['layout'], r['noise'])]
        return dict(d=s['d'], noise=s['noise'], T=s['T'], B=50, masks=s['masks'])
    tr4 = [r for r in R4 if r['noise'] in (-90, -70, -50)]
    w4 = [tr4[i] for i in sorted(rng.choice(len(tr4), size=a.n_wave, replace=False))]
    w50 = [R50[i] for i in sorted(rng.choice(len(R50), size=a.n_wave, replace=False))]
    jobs = [(item4(r), r['7-2x']['strategies']['per_prb']) for r in w4] + [(item50(r), r['7-2x']['strategies']['per_prb']) for r in w50]
    jobs = [j for j in jobs if all(q[0] == 'mod' for q in j[1]['qmap'])]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(a.workers) as ex:
        wave = list(ex.map(wave_job, jobs, chunksize=1))
        b4 = list(ex.map(bytes4_job, [(item4(r), {k: r['7-2x']['strategies'][k] for k in ('uniform_opt', 'per_prb')
                                                    if all(q[0] == 'mod' for q in r['7-2x']['strategies'][k]['qmap'])})
                                       for r in tr4], chunksize=4))
    chk4 = sum(1 for x in b4 for k in ('uniform_opt', 'per_prb') if k in x and x[k]['P0']['plain'] != x[k]['rows_bytes'])
    run.save_json('wave.json', wave)
    run.save_json('bytes4.json', b4)
    ok = all(w['ok'] for w in wave) and chk4 == 0
    run.log('完成', dict(n_wave=len(wave), wave_ok=sum(w['ok'] for w in wave), plain_vs_rows_mismatch=chk4, n_b4=len(b4),
                         seconds=round(time.perf_counter() - t0)))
    run.finish(ok)


if __name__ == '__main__':
    main()
