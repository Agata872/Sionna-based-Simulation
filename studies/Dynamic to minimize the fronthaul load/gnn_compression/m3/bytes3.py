"""M3-S2：选定配置的完整账单分项（只读 M3-E1 的 rows.json）。

对每个测试状态、每个切分与策略，按 rows.json 记录的配置与 c_g，在复核样本上真实编码，重建完整序列化账本，
逐帧用 parse3 独立解析并按条目汇总位数；同时核对总帧字节与 rows.json 的 bytes_full 一致（逐状态）。
分项口径（MAC 帧字节，含 FCS，不含前导码与帧间隔）：
- IQ 净荷：u_iq + u_comp_param + u_bit_pad
- U-plane 头：u_app_hdr + u_sec_hdr + u_comp_hdr（+ u_comp_len + u_res_mask）
- 权值：se11_bfw + se11_param + se11_bfw_pad
- C-plane 控制：c_app_hdr + c_sec + se11_hdr + se11_beam + se11_pad + 其他段扩展（SE 4/5/6）
- 传输：ecpri_hdr + concat_pad + eth_hdr + vlan + fcs + eth_pad
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import cand3 as C
import common3 as cm
import exp3 as E
import ledger3 as L
import parse3 as Q

STRATS = {'7-1': ('static_bfp9', 'dyn_bfp9', 'val_static', 'uniform_opt', 'per_prb', 'closed_form'),
          '7-2x': ('static_bfp9', 'dyn_bfp9', 'mod_bfp9', 'val_static', 'uniform_opt', 'per_prb', 'closed_form')}
CATS = dict(
    iq_payload=('u_iq', 'u_comp_param', 'u_bit_pad'),
    u_headers=('u_app_hdr', 'u_sec_hdr', 'u_comp_hdr', 'u_comp_len', 'u_res_mask'),
    weights=('se11_bfw', 'se11_param', 'se11_bfw_pad'),
    c_control=('c_app_hdr', 'c_sec', 'se11_hdr', 'se11_beam', 'se11_pad'),
    transport=('ecpri_hdr', 'concat_pad', 'eth_hdr', 'vlan', 'fcs', 'eth_pad'))


def conv1(x):
    if isinstance(x, dict):
        return {int(k): tuple(v) for k, v in x.items()}
    return tuple(x)


def conv(m):
    if m is None:
        return None
    if isinstance(m, dict):
        return conv1(m)
    return [conv1(x) for x in m]


def breakdown(sc, sol, static):
    st = sc.st
    S = st.layer_grid('chk')[0]
    _, enc = E.recon_slot(sc, sol, S)
    led = E.Ledger(st, sc.split, E.P0, 'messages', static)

    def payload_for(e_key):
        def f(sym, prbs, comp):
            pars, iqs = [], []
            for b in prbs:
                par, iq = enc[(e_key, b)]
                iqs.append(iq[sym])
                pars.append(0 if par is None else int(par[sym]))
            iqs = np.array(iqs)
            par = np.array(pars) if comp.meth in (1, 2, 3, 5, 7) else None
            if comp.meth == 1:
                par = par & 0x0F
            return par, iqs, None
        return f
    items, total, by_plane = {}, 0, {}
    for r in range(C.N_RU):
        sts = led.streams(r, sol['qmap'], sol['wmap'], payload=lambda k: None, bfw_enc=enc.get('bfw'))
        if not sts:
            continue
        for s_ in sts:
            key = s_.eaxc if sc.split == '7-1' else s_.eaxc % 100
            s_.payload = payload_for(key)
        stat = None
        if static:
            q0 = sol['qmap'][0] if isinstance(sol['qmap'], (list, tuple)) else None
            stat = E.comp_of(q0, 'data', st.qm) if q0 is not None and q0[0] != 'mod' else None
        res = L.build_slot(sts, st.B, st.prg, st.tmpl, E.P0, sc.split, static=stat, symbol_mode='messages')
        cfg = dict(vlan=E.P0.vlan, static_comp=(stat.meth, stat.width) if stat else None, udcomplen=E.P0.udcomplen,
                   n_trx=C.K, min_payload=E.P0.min_payload)
        for f in res.frames:
            cnt, _ = Q.parse_frame(f['bytes'], cfg)
            for k, v in cnt.items():
                items[k] = items.get(k, 0) + v
            pl = f['record']['plane']
            by_plane[pl] = by_plane.get(pl, 0) + f['record']['frame_bytes']
        total += res.totals['frame_bytes']
    cats = {c: sum(items.get(k, 0) for k in ks) / 8 for c, ks in CATS.items()}
    other = sum(v for k, v in items.items() if not any(k in ks for ks in CATS.values())) / 8
    cats['c_control'] += other                      # 其余段扩展（SE 4/5/6）计入 C-plane 控制
    return dict(total=int(total), cats=cats, by_plane=by_plane, other_ext=other,
                n_items_bits=int(sum(items.values())))


def job(args):
    row, vstatic = args
    cm.single_thread()
    import torch
    torch.set_num_threads(1)
    d, n = row['layout'], row['noise']
    st = C.State(d, n, [np.array([(int(k) >> j) & 1 for j in range(C.M)], bool) for k in row['masks']], row['T'])
    out = dict(layout=d, noise=n)
    for split in ('7-1', '7-2x'):
        sc = E.Score(st, split, {})
        o = {}
        for name in STRATS[split]:
            s_ = row[split]['strategies'].get(name)
            if s_ is None:
                continue
            sol = dict(qmap=conv(s_['qmap']), wmap=conv(s_['wmap']), c=list(s_['c']))
            static = name == 'static_bfp9' or (name == 'val_static' and vstatic[split])
            b = breakdown(sc, sol, static)
            b['rows_bytes_full'] = s_['blind']['bytes_full']
            b['match'] = bool(b['total'] == s_['blind']['bytes_full'] and b['n_items_bits'] == 8 * b['total'])
            o[name] = b
        out[split] = o
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test', default='m3_test_20261129')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    run = cm.Run('m3_bytes', vars(a), tag=a.tag)
    R = json.loads((cm.RESULTS_DIR / a.test / 'rows.json').read_text())
    fz = E.load_frozen()
    masks = {}
    for it in fz['states']:
        if it['exact_feasible']:
            src = it['greedy_back'] if it['greedy_back']['found'] else it['exact']
            masks[(it['layout'], it['noise_dbm'])] = src['masks']
    rows = []
    for r in R['rows']:
        r = dict(r)
        r['masks'] = masks[(r['layout'], r['noise'])]
        rows.append(r)
    vstatic = {sp: R['choices'][sp][0][0] != 'mod' for sp in R['choices']}
    t0 = time.perf_counter()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(job, [(r, vstatic) for r in rows], chunksize=2))
    n_bad = sum(1 for x in res for sp in ('7-1', '7-2x') for v in x[sp].values() if not v['match'])
    agg = {}
    for sp in ('7-1', '7-2x'):
        for gname, ns in (('train', (-90, -70, -50)), ('held', (-80, -60)), ('all', (-90, -80, -70, -60, -50))):
            sel = [x for x in res if x['noise'] in ns]
            A = {}
            for name in STRATS[sp]:
                v = [x[sp][name] for x in sel if name in x[sp]]
                if not v:
                    continue
                A[name] = dict(n=len(v), total=float(np.mean([y['total'] for y in v])),
                               **{c: float(np.mean([y['cats'][c] for y in v])) for c in CATS},
                               u_plane=float(np.mean([y['by_plane'].get('U', 0) for y in v])),
                               c_plane=float(np.mean([y['by_plane'].get('C', 0) for y in v])))
            agg[f'{sp}|{gname}'] = A
    run.save_json('bytes_rows.json', res)
    run.save_json('bytes_summary.json', dict(agg=agg, n_mismatch=n_bad, n_states=len(res)))
    run.log('完成', len(res), '个状态，与 rows.json 不一致', n_bad, f'{time.perf_counter() - t0:.0f} s')
    for k, A in agg.items():
        if k.endswith('train'):
            run.log(k, {n_: {c: round(v_, 1) for c, v_ in d_.items()} for n_, d_ in A.items()})
    run.finish(n_bad == 0)


if __name__ == '__main__':
    main()
