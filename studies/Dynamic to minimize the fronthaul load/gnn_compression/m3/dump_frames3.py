"""M3-A2：归档可独立解析的逐帧记录（任务书“账本应同时输出……可独立解析的逐帧记录”）。

用 accept3 的同一构造与种子确定性重建 A2（7-2x/7-1 的 1/4/50 PRB）、A5（同 PRG 两码复用/重发、逐 PRG 两种权值格式）、
A8（DMRS 选择性发送）与 A8b（调制压缩）各例，逐帧保存十六进制字节、逐条目字节和所含消息，
并给出解析所需的 M-plane 配置（VLAN、静态格式、udCompLen、TRX 数、最短帧载荷）。
"""

import numpy as np

import accept3 as A
import common3 as cm
import ledger3 as L
import proto3 as P


def cases():
    T14, T1 = L.SlotTemplate(), L.SlotTemplate(1, (0,), ())
    bfp9 = P.Comp(1, 9)
    out = {}
    for n in (1, 4, 50):
        out[f'A2_7x2_{n}prb'] = (L.build_slot(A.streams_72(4, n, 2, lambda b, c: bfp9), n, 2, T14, A.P0, '7-2x'), A.P0)
        act = {0: set(range(n)), 1: set(range(n)), 2: set(b for b in range(n) if b < 2)}
        st = [L.Stream(eaxc=j, cfg=(lambda j: lambda b, c: bfp9 if b in act[j] else None)(j), payload=A.rand_payload(j))
              for j in act]
        out[f'A2_7x1_{n}prb'] = (L.build_slot(st, n, 2, T14, A.P0, '7-1'), A.P0)
    for prof, name in ((A.P0, 'reuse'), (P.Profile(beam_contention_control=True), 'resend')):
        st = A.streams_72(1, 2, 2, lambda b, c: P.Comp(1, 5 if b == 0 else 7), seed=7)
        out[f'A5_prg_two_codes_{name}'] = (L.build_slot(st, 2, 2, T1, prof, '7-2x'), prof)
    st = A.streams_72(1, 4, 2, lambda b, c: bfp9, bfw_comp=lambda g: P.Comp(1, 9 if g == 0 else 7), seed=9)
    out['A5_per_prg_bfw_formats'] = (L.build_slot(st, 4, 2, T1, A.P0, '7-2x'), A.P0)
    occ = {l: np.array([(k % 2) == (l // 2) for k in range(12)]) for l in range(4)}
    for smode in ('messages', 'se6'):
        sts = []
        for l in range(4):
            base = A.rand_payload(20 + l)

            def pay(sym, prbs, c, l=l, base=base):
                par, iq, _ = base(sym, prbs, c)
                if c.meth in (5, 7):
                    mk = np.tile(occ[l], (len(prbs), 1))
                    return par, iq * mk[..., None], mk
                return par, iq, None
            sts.append(L.Stream(eaxc=l, cfg=lambda b, cls: P.Comp(5 if cls == 'dmrs' else 1, 9), payload=pay,
                                bfw=A.rand_bfw(200 + l, 2, lambda g: bfp9)))
        out[f'A8_dmrs_sel5_{smode}'] = (L.build_slot(sts, 4, 2, T14, A.P0, '7-2x', symbol_mode=smode), A.P0)
        sts = [L.Stream(eaxc=l, cfg=lambda b, cls: P.Comp(4, 1 if cls == 'dmrs' else 4), payload=A.rand_payload(40 + l),
                        bfw=A.rand_bfw(300 + l, 2, lambda g: bfp9)) for l in range(4)]
        out[f'A8b_modcomp_{smode}'] = (L.build_slot(sts, 4, 2, T14, A.P0, '7-2x', symbol_mode=smode), A.P0)
    return out


def main():
    cm.single_thread()
    run = cm.Run('m3_frames', dict(source='accept3 的同一构造与种子', profile=A.P0.__dict__))
    summary = {}
    for name, (res, prof) in cases().items():
        worst, _ = A.parse_all(res, prof=prof)
        frames = [dict(hex=f['bytes'].hex(), **f['record']) for f in res.frames]
        run.save_json(f'{name}.json', dict(
            parse_config=dict(vlan=prof.vlan, static_comp=None, udcomplen=prof.udcomplen, n_trx=A.K, min_payload=prof.min_payload),
            profile=prof.__dict__, totals=res.totals, by_plane=res.by_plane, by_item=res.by_item, stats=res.stats, frames=frames))
        summary[name] = dict(frames=len(frames), frame_bytes=res.totals['frame_bytes'], wire_bytes=res.totals['wire_bytes'],
                             parse_bit_diff=worst)
        run.log(name, summary[name])
    run.save_json('summary.json', summary)
    ok = all(v['parse_bit_diff'] == 0 for v in summary.values())
    run.log('all_parse_ok', ok)
    run.finish(ok)


if __name__ == '__main__':
    main()
