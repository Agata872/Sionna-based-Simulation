"""M3-A0：M3-01 的协议账本与编解码验收（profile 与逐例预期字节先在 experiments.md 登记）。

主 profile P0：一层 VLAN（DA 6 + SA 6 + VLAN 4 + EtherType 2 + FCS 4 = 22）、最短帧 64（IEEE 802.3，带 VLAN 时载荷 ≥ 42）、
  以太网载荷 MTU 1500、eCPRI 串接开（同面同时间组）、sectionId 耦合、rb = 0、beam 更新竞争控制关、不带 udCompLen。
  前导码与 IFG 另列为 20 字节/帧。
A 协议账本（手算只用字段长度的算术，不调用 proto3；解析用 parse3 独立实现；要求逐帧 0 bit 差）：
  A1 Codex 审查的 7 个字段推导例（tasks/review_M3.md）；
  A2 1/4/50 PRB 的 7-2x 与 7-1 时隙（14 符号）；A3 静态与动态 BFP9 的差；A4 同配置连续段与断点、按配置拆 C-plane；
  A5 同 PRG 两 PRB 分开选码复用 W（复用 / 竞争控制下重发），逐 PRG 两种权值格式，两层的非零唯一 beamId，关闭端口零值；
  A6 MTU 边界（50 PRB 16 位）；A7 串接对齐与不串接消融；A8 A.6 已知零 RE（DMRS 符号的选择性发送）与 reMask；
  A9 应拒绝的配置（静态多配置、rb = 1、μ 律 2 位、段数能力、段头掩码奇偶不一致、beamId 冲突、MTU 过小、beamspace 权值）；
  A10 能力计数口径；A11 与旧 oran/fronthaul.py 常数账重合的场景及差异字段。
B 编解码：U-plane 各方法与位宽、7-2x 调制压缩、SE 11 权值的序列化往返、重构一致、EVM、削波、相关；
C 功率：理想时比率估计与精确值一致、两种计算路径一致（相对 1e-6）、压缩后预缩放与可行性；
D SE：理想前传退化与 M2-02 冻结值一致、se3 与独立显式实现一致、真 H 隔离；并给出一组状态 × 编解码的打分示例。
"""

import argparse
import itertools
import json
import math
import time

import numpy as np

import common3 as cm
import codec3 as C3
import ledger3 as L
import parse3 as Q
import proto3 as P
import se3
import state3 as S3

P0 = P.Profile()
NOCAT = P.Profile(name='P0-noconcat', concat=False)
K = 4


# ---------------------------------------------------------------- 手算（只用字段长度）

def h_prb(meth, w, n_re=12):
    return P.UD_PARAM_BYTES[meth] + (2 * n_re * w + 7) // 8     # 表 8.3.3.15-1 + 逐 PRB 补位


def h_umsg(sections, dyn=True):
    """sections：[(n_prb, prb_bytes)]。返回 eCPRI 消息字节（含 8 字节传输头）。"""
    return 8 + 4 + sum(4 + (2 if dyn else 0) + n * pb for n, pb in sections)


def h_frames(msg_sizes, concat=True, mtu=1500, vlan=True):
    out, cur = [], 0
    for m in msg_sizes:
        if cur and concat and cur + (-cur) % 4 + m <= mtu:
            cur += (-cur) % 4 + m
        else:
            if cur:
                out.append(cur)
            cur = m
    if cur:
        out.append(cur)
    mn = 42 if vlan else 46
    return [max(p, mn) + 22 for p in out]


def h_se11(n_bundles, w=9, comp_param=1, disable=False):
    if disable:
        n = 5 + 2 * n_bundles
    else:
        n = 6 + n_bundles * (comp_param + 2 + (2 * K * w + 7) // 8)
    return n + (-n) % 4


def h_cmsg(sections):
    """sections：[ext_bytes]。返回 eCPRI 消息字节。"""
    return 8 + 8 + sum(8 + e for e in sections)


# ---------------------------------------------------------------- 工具

def rand_payload(seed):
    rng = np.random.default_rng(seed)

    def f(sym, prbs, c, mask=None):
        n = len(prbs)
        lim = 1 << (c.width - 1)
        iq = rng.integers(-lim, lim, size=(n, 12, 2))
        par = rng.integers(0, 16, size=n) if c.meth in (1, 2, 3, 5, 7) else None
        return par, iq, mask
    return f


def rand_bfw(seed, n_prg, comp_of_prg, zero_trx=()):
    rng = np.random.default_rng(seed)
    d = {}
    for g in range(n_prg):
        c = comp_of_prg(g)
        lim = 1 << (c.width - 1)
        w = rng.integers(-lim, lim, size=(K, 2))
        for t in zero_trx:
            w[t] = 0
        d[g] = dict(comp=c, param=int(rng.integers(0, 16)), w=w)
    return d


def parse_all(res, static=None, udcomplen=False, prof=P0):
    """逐帧独立解析，返回 (逐帧最大位差, 解析出的消息)。"""
    cfg = dict(vlan=prof.vlan, static_comp=static, udcomplen=udcomplen, n_trx=K, min_payload=prof.min_payload)
    worst, msgs = 0.0, []
    for f in res.frames:
        cnt, ms = Q.parse_frame(f['bytes'], cfg)
        rec = f['record']
        tot = sum(cnt.values())
        worst = max(worst, abs(tot - 8 * rec['frame_bytes']))
        for k in set(cnt) | set(rec['items']):
            worst = max(worst, abs(cnt.get(k, 0) - 8 * rec['items'].get(k, 0)))
        msgs.extend(ms)
    return worst, msgs


def frame_sizes(res, plane=None):
    return [f['record']['frame_bytes'] for f in res.frames if plane is None or f['record']['plane'] == plane]


def check(name, ok, **info):
    return dict(name=name, ok=bool(ok), **info)


# ---------------------------------------------------------------- A 协议账本

def single_msgs_case():
    """A1：Codex 审查的 7 例。"""
    out = []
    rng = np.random.default_rng(1)
    bfp9 = P.Comp(1, 9)

    def umsg(sections, static=False, eaxc=0):
        m = P.UMessage(eaxc, 0, 0, sections, static=static)
        app, items = P.encode_umessage(m, P0)
        return P.Msg('U', eaxc, 0, app, items, ('U', 0, 0))

    def usec(n, comp, sid=1, start=0):
        lim = 1 << (comp.width - 1)
        return P.USection(sid, start, n, comp, rng.integers(-lim, lim, size=(n, 12, 2)),
                          rng.integers(0, 16, size=n) if comp.meth in (1, 2, 3) else None)

    cases = []
    cases.append(('U 一个 BFP9 PRB，静态', [umsg([usec(1, bfp9)], static=True)], 66, dict(static=(1, 9))))
    cases.append(('U 一个 BFP9 PRB，动态', [umsg([usec(1, bfp9)])], 68, {}))
    cm_ = P.CMessage(0, 0, 0, [P.CSection(1, 0, 1, 1)])
    app, items = P.encode_cmessage(cm_, P0)
    cases.append(('C ST1 基础段', [P.Msg('C', 0, 0, app, items, ('C', 0, 0))], 64, {}))
    w = rng.integers(-256, 256, size=(K, 2))
    cm_ = P.CMessage(0, 0, 0, [P.CSection(1, 0, 1, 1, [P.SE11(False, 2, bfp9, [dict(beam_id=1, param=3, w=w)])], beam_id=1)])
    app, items = P.encode_cmessage(cm_, P0)
    cases.append(('C ST1 + SE11 一个 BFP9 bundle（K=4）', [P.Msg('C', 0, 0, app, items, ('C', 0, 0))], 66, {}))
    cm_ = P.CMessage(0, 0, 0, [P.CSection(1, 0, 1, 1, [P.SE11(True, 2, None, [dict(beam_id=1)])], beam_id=1)])
    app, items = P.encode_cmessage(cm_, P0)
    cases.append(('C ST1 + SE11 只引用 beamId', [P.Msg('C', 0, 0, app, items, ('C', 0, 0))], 64, {}))
    b5 = P.Comp(1, 5)
    cases.append(('两条动态 BFP5 1-PRB 消息串接', [umsg([usec(1, b5)], eaxc=0), umsg([usec(1, b5)], eaxc=1)], 92, {}))
    n16 = P.Comp(0, 16)
    m1 = umsg([usec(30, n16, start=0)])
    m2 = umsg([usec(20, n16, start=30)])
    cases.append(('动态 16 位无压缩 50 PRB（30+20，不串接）', [m1, m2], 2480, dict(noconcat=True)))
    for name, msgs, exp, opt in cases:
        prof = NOCAT if opt.get('noconcat') else P0
        frames = P.pack_frames(msgs, prof)
        tot = sum(f['record']['frame_bytes'] for f in frames)
        cfg = dict(vlan=True, static_comp=opt.get('static'), udcomplen=False, n_trx=K, min_payload=prof.min_payload)
        worst = 0
        for f in frames:
            cnt, _ = Q.parse_frame(f['bytes'], cfg)
            worst = max(worst, abs(sum(cnt.values()) - 8 * f['record']['frame_bytes']))
        out.append(check(f'A1 {name}', tot == exp and worst == 0, expected=exp, got=tot, parse_bit_diff=worst,
                         frames=[f['record']['frame_bytes'] for f in frames]))
    return out


def streams_72(n_layers, n_prb, prg, cfg, bfw_comp=lambda g: P.Comp(1, 9), seed=0, zero_trx=()):
    return [L.Stream(eaxc=l, cfg=cfg, payload=rand_payload(seed + l),
                     bfw=rand_bfw(100 + seed + l, -(-n_prb // prg), bfw_comp, zero_trx)) for l in range(n_layers)]


def slot_cases():
    out = []
    T14 = L.SlotTemplate()
    T1 = L.SlotTemplate(1, (0,), ())
    bfp9 = P.Comp(1, 9)
    # A2：7-2x 1/4/50 PRB，4 层，BFP9 动态 IQ + BFP9 权值
    for n_prb in (1, 4, 50):
        res = L.build_slot(streams_72(4, n_prb, 2, lambda b, c: bfp9), n_prb, 2, T14, P0, '7-2x')
        nb = -(-n_prb // 2)
        um = h_umsg([(n_prb, h_prb(1, 9))])
        u_fr = h_frames([um] * 4) * 14
        c_fr = h_frames([h_cmsg([h_se11(nb)])] * 4)
        exp = sum(u_fr) + sum(c_fr)
        worst, _ = parse_all(res)
        out.append(check(f'A2 7-2x {n_prb} PRB BFP9/BFP9', res.totals['frame_bytes'] == exp and worst == 0
                         and sorted(frame_sizes(res)) == sorted(u_fr + c_fr),
                         expected=exp, got=res.totals['frame_bytes'], parse_bit_diff=worst, frames=len(res.frames),
                         wire=res.totals['wire_bytes'], by_plane=res.by_plane))
    # A2：7-1（Cat A），天线 0、1 两个 PRG 都激活，天线 2 只在 PRG 0，天线 3 关闭
    for n_prb in (1, 4, 50):
        act = {0: set(range(n_prb)), 1: set(range(n_prb)), 2: set(b for b in range(n_prb) if b < 2)}
        st = [L.Stream(eaxc=j, cfg=(lambda j: lambda b, c: bfp9 if b in act[j] else None)(j), payload=rand_payload(j))
              for j in act]
        res = L.build_slot(st, n_prb, 2, T14, P0, '7-1')
        ums = [h_umsg([(len(act[j]), h_prb(1, 9))]) for j in act]
        u_fr = h_frames(ums) * 14
        c_fr = h_frames([h_cmsg([0])] * 3)
        exp = sum(u_fr) + sum(c_fr)
        worst, _ = parse_all(res)
        out.append(check(f'A2 7-1 {n_prb} PRB BFP9（3 根天线）', res.totals['frame_bytes'] == exp and worst == 0,
                         expected=exp, got=res.totals['frame_bytes'], parse_bit_diff=worst, wire=res.totals['wire_bytes']))
    # A3：静态与动态 BFP9（7-2x、4 PRB）
    rs = L.build_slot(streams_72(4, 4, 2, lambda b, c: bfp9), 4, 2, T14, P0, '7-2x', static=bfp9)
    rd = L.build_slot(streams_72(4, 4, 2, lambda b, c: bfp9), 4, 2, T14, P0, '7-2x')
    exp_s = sum(h_frames([h_umsg([(4, h_prb(1, 9))], dyn=False)] * 4)) * 14 + sum(h_frames([h_cmsg([h_se11(2)])] * 4))
    ws, _ = parse_all(rs, static=(1, 9))
    out.append(check('A3 静态 BFP9 与动态的差', rs.totals['frame_bytes'] == exp_s and ws == 0,
                     static=rs.totals['frame_bytes'], dynamic=rd.totals['frame_bytes'],
                     diff=rd.totals['frame_bytes'] - rs.totals['frame_bytes'], expected_static=exp_s,
                     note='差 = 每段 2 字节 × 56 段 + 动态消息 130 字节引起的串接补齐 6 × 14'))
    # A4：同配置连续段与断点（7-1，1 根天线，4 PRB）
    for pat, label in (([9, 9, 7, 7], '9977'), ([9, 7, 9, 7], '9797')):
        st = [L.Stream(eaxc=0, cfg=(lambda pat: lambda b, c: P.Comp(1, pat[b]))(pat), payload=rand_payload(5))]
        res = L.build_slot(st, 4, 2, T14, P0, '7-1')
        runs = [list(g) for _, g in itertools.groupby(pat)]
        u = h_umsg([(len(r), h_prb(1, r[0])) for r in runs])
        n_cfg = len(set(pat))
        secs_per_cfg = [sum(1 for r in runs if r[0] == v) for v in sorted(set(pat), reverse=True)]
        c_fr = h_frames([h_cmsg([0] * k) for k in secs_per_cfg])
        exp = sum(h_frames([u])) * 14 + sum(c_fr)
        worst, msgs = parse_all(res)
        # 每条 C-plane 消息引用的 U-plane 段同一配置（§8.1.2）
        cfg_of_sec = {}
        for m in msgs:
            if m['plane'] == 'U':
                for s in m['sections']:
                    cfg_of_sec.setdefault(s['section_id'], set()).add((s['meth'], s['width']))
        one_cfg = True
        for m in msgs:
            if m['plane'] == 'C':
                cs = set().union(*[cfg_of_sec[s['section_id']] for s in m['sections']])
                one_cfg &= len(cs) == 1
        out.append(check(f'A4 配置断点 {label}', res.totals['frame_bytes'] == exp and worst == 0 and one_cfg
                         and res.stats['cplane_msgs'] == n_cfg, expected=exp, got=res.totals['frame_bytes'],
                         cplane_msgs=res.stats['cplane_msgs'], u_sections_per_symbol=len(runs), one_config_per_cmsg=one_cfg))
    # A5：同 PRG 两 PRB 分开选码（BFP5 / BFP7）复用同一 W（Codex：98 / 110 字节 C-plane，84 字节 U-plane）
    for prof, exp_c, label in ((P0, 98, '复用 beamId'), (P.Profile(beam_contention_control=True), 110, '竞争控制下重发')):
        st = streams_72(1, 2, 2, lambda b, c: P.Comp(1, 5 if b == 0 else 7), seed=7)
        res = L.build_slot(st, 2, 2, T1, prof, '7-2x')
        c, u = sum(frame_sizes(res, 'C')), sum(frame_sizes(res, 'U'))
        h_c = sum(h_frames([h_cmsg([h_se11(1)]), h_cmsg([h_se11(1, disable=prof is P0)])]))
        h_u = sum(h_frames([h_umsg([(1, h_prb(1, 5)), (1, h_prb(1, 7))])]))
        worst, msgs = parse_all(res)
        ws = [b['w'] for m in msgs if m['plane'] == 'C' for s in m['sections'] for e in s['exts']
              if e['type'] == 11 and not e['disable'] for b in e['bundles']]
        same_w = all(np.array_equal(ws[0], w) for w in ws)
        out.append(check(f'A5 同 PRG 两码复用 W（{label}）', c == exp_c == h_c and u == 84 == h_u and worst == 0 and same_w,
                         cplane=c, uplane=u, expected=(exp_c, 84), weight_sets_sent=len(ws), decoded_W_identical=same_w,
                         stats={k: res.stats[k] for k in ('bfw_bundles_sent', 'bfw_bundles_resent', 'bfw_bundles_ref')}))
    # A5：逐 PRG 两种权值格式（PRG 0 BFP9，PRG 1 BFP7），同层，IQ 统一 BFP9，1 符号
    st = streams_72(1, 4, 2, lambda b, c: bfp9, bfw_comp=lambda g: P.Comp(1, 9 if g == 0 else 7), seed=9)
    res = L.build_slot(st, 4, 2, T1, P0, '7-2x')
    exp = sum(h_frames([h_cmsg([h_se11(1, 9), h_se11(1, 7)])])) + sum(h_frames([h_umsg([(2, h_prb(1, 9)), (2, h_prb(1, 9))])]))
    worst, msgs = parse_all(res)
    comps = [e['comp'] for m in msgs if m['plane'] == 'C' for s in m['sections'] for e in s['exts'] if e['type'] == 11]
    out.append(check('A5 逐 PRG 两种权值格式', res.totals['frame_bytes'] == exp and worst == 0 and comps == [(1, 9), (1, 7)],
                     expected=exp, got=res.totals['frame_bytes'], se11_formats=comps,
                     note='权值格式改变处拆 C-plane 段，U-plane 段随之拆开（sectionId 耦合）'))
    # A5：两层（同 RU）的 beamId 全 O-RU 唯一、非零；关闭端口为零权值
    st = streams_72(2, 4, 2, lambda b, c: bfp9, seed=11, zero_trx=(1, 3))
    res = L.build_slot(st, 4, 2, T14, P0, '7-2x')
    worst, msgs = parse_all(res)
    beams = [(m['eaxc'], b['beam_id']) for m in msgs if m['plane'] == 'C' for s in m['sections'] for e in s['exts']
             if e['type'] == 11 for b in e['bundles']]
    ids = [b for _, b in beams]
    zeros = all(np.all(b['w'][[1, 3]] == 0) for m in msgs if m['plane'] == 'C' for s in m['sections'] for e in s['exts']
                if e['type'] == 11 and not e['disable'] for b in e['bundles'])
    out.append(check('A5 两层 beamId 唯一非零、关闭端口零权值', 0 not in ids and len(set(ids)) == len(ids) and zeros and worst == 0,
                     beams=beams, zero_weights_on_inactive_trx=zeros))
    # A6：MTU 边界（50 PRB，动态 16 位无压缩，单符号，不串接）
    n16 = P.Comp(0, 16)
    st = [L.Stream(eaxc=0, cfg=lambda b, c: n16, payload=rand_payload(13))]
    res = L.build_slot(st, 50, 2, T1, NOCAT, '7-1')
    u = frame_sizes(res, 'U')
    _, msgs = parse_all(res, prof=NOCAT)
    splits = [s['num_prb'] for m in msgs if m['plane'] == 'U' for s in m['sections']]
    out.append(check('A6 MTU 边界 50 PRB 16 位', sum(u) == 2480 and splits == [30, 20], uplane=sum(u), split=splits))
    # A7：串接与不串接（7-2x、4 PRB、BFP9）
    rc = L.build_slot(streams_72(4, 4, 2, lambda b, c: bfp9), 4, 2, T14, P0, '7-2x')
    rn = L.build_slot(streams_72(4, 4, 2, lambda b, c: bfp9), 4, 2, T14, NOCAT, '7-2x')
    exp_n = sum(h_frames([h_umsg([(4, h_prb(1, 9))])] * 4, concat=False)) * 14 + sum(h_frames([h_cmsg([h_se11(2)])] * 4, concat=False))
    wn, _ = parse_all(rn, prof=NOCAT)
    out.append(check('A7 串接消融', rn.totals['frame_bytes'] == exp_n and wn == 0, concat=rc.totals, no_concat=rn.totals,
                     concat_pad_bytes=rc.by_item.get('concat_pad', 0)))
    # A8：A.6 已知零 RE——7-2x 的 DMRS 符号（每层只占本 CDM 组 6 个 RE），4 PRB、4 层
    occ = {l: np.array([(k % 2) == (l // 2) for k in range(12)]) for l in range(4)}
    res_by = {}
    for mode, meth in (('plain', 1), ('sel5', 5), ('sel7', 7)):
        for smode in (('messages',) if mode == 'plain' else ('messages', 'se6')):
            def cfg(b, cls, meth=meth):
                return P.Comp(meth if cls == 'dmrs' else 1, 9)
            sts = []
            for l in range(4):
                base = rand_payload(20 + l)

                def pay(sym, prbs, c, l=l, base=base):
                    par, iq, _ = base(sym, prbs, c)
                    if c.meth in (5, 7):
                        mk = np.tile(occ[l], (len(prbs), 1))
                        iq = iq * mk[..., None]
                        return par, iq, mk
                    return par, iq, None
                sts.append(L.Stream(eaxc=l, cfg=cfg, payload=pay, bfw=rand_bfw(200 + l, 2, lambda g: bfp9)))
            res = L.build_slot(sts, 4, 2, T14, P0, '7-2x', symbol_mode=smode)
            worst, _ = parse_all(res)
            res_by[(mode, smode)] = dict(total=res.totals['frame_bytes'], U=res.by_plane['U']['frame_bytes'],
                                         C=res.by_plane['C']['frame_bytes'], cplane_msgs=res.stats['cplane_msgs'],
                                         parse_bit_diff=worst)
    plain = res_by[('plain', 'messages')]
    # A8b：7-2x 调制压缩（数据 256QAM w = 4、DMRS QPSK w = 1），每段带 SE 4；两种符号拆法
    mod = {}
    for smode in ('messages', 'se6'):
        sts = [L.Stream(eaxc=l, cfg=lambda b, cls: P.Comp(4, 1 if cls == 'dmrs' else 4), payload=rand_payload(40 + l),
                        bfw=rand_bfw(300 + l, 2, lambda g: bfp9)) for l in range(4)]
        res = L.build_slot(sts, 4, 2, T14, P0, '7-2x', symbol_mode=smode)
        worst, msgs = parse_all(res)
        n_se4 = sum(1 for m in msgs if m['plane'] == 'C' for s in m['sections'] for e in s['exts'] if e['type'] == 4)
        mod[smode] = dict(total=res.totals['frame_bytes'], U=res.by_plane['U']['frame_bytes'], C=res.by_plane['C']['frame_bytes'],
                          cplane_msgs=res.stats['cplane_msgs'], se4_sections=n_se4, parse_bit_diff=worst)
    exp_u = sum(h_frames([h_umsg([(4, 12)])] * 4)) * 12 + sum(h_frames([h_umsg([(4, 3)])] * 4)) * 2
    exp_c6 = sum(h_frames([8 + 8 + 8 + 8 + h_se11(2) + 4] * 4)) + sum(h_frames([8 + 8 + 8 + 8 + h_se11(2, disable=True) + 4] * 4))
    exp_cm = sum(h_frames([8 + 8 + 8 + h_se11(2) + 4] * 4)) + 4 * sum(h_frames([8 + 8 + 8 + h_se11(2, disable=True) + 4] * 4))
    out.append(check('A8b 7-2x 调制压缩（SE 4，按消息 / SE 6）',
                     mod['se6']['U'] == exp_u == mod['messages']['U'] and mod['se6']['C'] == exp_c6 and mod['messages']['C'] == exp_cm
                     and all(v['parse_bit_diff'] == 0 for v in mod.values()),
                     results=mod, expected=dict(U=exp_u, C_se6=exp_c6, C_messages=exp_cm),
                     note='SE 6 版与 oran/fronthaul.modulation_rate 的先例同构（数据消息带权值，DMRS 消息 SE 11 只发 beamId、startSymbolId 不同）；'
                          '先例用 SE 5（8 字节），单一星座时 SE 4（4 字节）即可'))
    sel_u_exp = sum(h_frames([h_umsg([(4, 2 + (2 * 6 * 9 + 7) // 8)])] * 4)) * 2 + sum(h_frames([h_umsg([(4, h_prb(1, 9))])] * 4)) * 12
    ok8 = all(v['parse_bit_diff'] == 0 for v in res_by.values()) and res_by[('sel5', 'messages')]['U'] == sel_u_exp
    out.append(check('A8 A.6 DMRS 已知零 RE 选择性发送', ok8,
                     results={f'{a}/{b}': v for (a, b), v in res_by.items()}, expected_U_sel5=sel_u_exp,
                     net_vs_plain={f'{a}/{b}': v['total'] - plain['total'] for (a, b), v in res_by.items()},
                     note='reMask 只描述 C-plane 段适用的 RE，不改变 U-plane 每 PRB 12 RE 的净荷；省略零 RE 须用 A.6 方法 5/7'))
    return out


def reject_cases():
    out = []
    T14 = L.SlotTemplate()
    bfp9, bfp7 = P.Comp(1, 9), P.Comp(1, 7)

    def expect(name, f):
        try:
            f()
            out.append(check(f'A9 应拒绝：{name}', False, error=None))
        except (P.ProtocolError, ValueError) as e:
            out.append(check(f'A9 应拒绝：{name}', True, error=str(e)))

    expect('静态格式下出现第二种配置', lambda: L.build_slot(
        [L.Stream(0, lambda b, c: bfp9 if b < 2 else bfp7, rand_payload(1))], 4, 2, T14, P0, '7-1', static=bfp9))
    expect('rb = 1', lambda: P.encode_umessage(P.UMessage(0, 0, 0, [P.USection(1, 0, 1, bfp9, np.zeros((1, 12, 2), int),
                                                                              np.zeros(1, int), rb=1)]), P0))
    expect('μ 律 2 位', lambda: C3.BlockCodec(3, 2, 1.0))
    expect('max-sections-per-slot = 1 而需要 2 段', lambda: L.build_slot(
        [L.Stream(0, lambda b, c: bfp9 if b < 2 else bfp7, rand_payload(2))], 4, 2, T14,
        P.Profile(max_sections_per_slot=1), '7-1'))
    expect('max-uplane-section-header-per-symbol = 1 而需要 2 段头', lambda: L.build_slot(
        [L.Stream(0, lambda b, c: bfp9 if b < 2 else bfp7, rand_payload(3))], 4, 2, T14,
        P.Profile(max_uplane_hdr_per_symbol=1), '7-1'))
    mk = np.ones((2, 12), bool)
    mk[1, 0] = False
    mk[0, 1] = False
    sec = P.USection(1, 0, 2, P.Comp(7, 9), np.zeros((2, 12, 2), int), np.zeros(2, int), mk)
    mk2 = np.ones((3, 12), bool)
    mk2[2, 5] = False
    sec2 = P.USection(1, 0, 3, P.Comp(7, 9), np.zeros((3, 12, 2), int), np.zeros(3, int), mk2)
    expect('段头掩码方法的偶数 PRB 掩码不一致', lambda: P.encode_umessage(P.UMessage(0, 0, 0, [sec2]), P0))
    del sec
    st = streams_72(2, 4, 2, lambda b, c: bfp9, seed=3)
    st[1].beam_base = st[0].beam_base = 5
    expect('两层权值共用 beamId', lambda: L.build_slot(st, 4, 2, T14, P0, '7-2x'))
    expect('MTU 过小（单 PRB 消息超过 MTU）', lambda: L.build_slot(
        [L.Stream(0, lambda b, c: P.Comp(0, 16), rand_payload(4))], 1, 2, T14, P.Profile(mtu=50), '7-1'))
    expect('beamspace 权值压缩（需要 O-RU 天线模型 K）', lambda: P.encode_cmessage(P.CMessage(0, 0, 0, [P.CSection(
        1, 0, 1, 1, [P.SE11(False, 2, P.Comp(4, 9), [dict(beam_id=1, param=0, w=np.zeros((K, 2), int))])])]), P0))
    return out


def capability_case():
    """A10：50 PRB、7-2x、交替两种 IQ 配置时的各项计数（报告计数对象与分片的关系）。"""
    T14 = L.SlotTemplate()
    st = streams_72(1, 50, 2, lambda b, c: P.Comp(1, 9 if (b // 2) % 2 == 0 else 7), seed=31)
    res = L.build_slot(st, 50, 2, T14, P0, '7-2x')
    n16 = P.Comp(0, 16)
    st2 = [L.Stream(0, lambda b, c: n16, rand_payload(32))]
    res2 = L.build_slot(st2, 50, 2, T14, NOCAT, '7-1')
    return [check('A10 能力计数口径', True, alternating_bfp9_bfp7_7x2=res.stats['capability'],
                  cplane_msgs=res.stats['cplane_msgs'],
                  uncompressed16_50prb_7x1=res2.stats['capability'],
                  note='C-plane 段描述按覆盖符号计；U-plane 段头含应用层分片（16 位 50 PRB 每符号 2 个段头、1 个 C-plane 段）')]


def legacy_case():
    """A11：与旧 oran/fronthaul.py 常数账的重合场景（不串接、统一 BFP9、Cat B、50 PRB、4 层、每 eAxC 每 slot 一条 C-plane）。"""
    import oran.fronthaul as F
    from oran.compression import make_compressor
    T14 = L.SlotTemplate()
    bfp9 = P.Comp(1, 9)
    res = L.build_slot(streams_72(4, 50, 2, lambda b, c: bfp9), 50, 2, T14, NOCAT, '7-2x')
    bits = make_compressor('bfp', iq_width=9).bits_per_block(12)
    _, u_tot, n_msgs = F.uplane_rate(4, 50, bits, 14, 1, 1500)
    bfw_bits = make_compressor('bfp', iq_width=9).bits_per_block(K)
    c_tot = F.cplane_rate(4, 1, 25, K, bfw_bits, 1500)
    new_u = res.by_plane['U']['wire_bytes']
    new_c = res.by_plane['C']['wire_bytes']
    out = [check('A11 旧常数账重合场景（不串接）', abs(u_tot / 8 - new_u) < 1e-9 and abs(c_tot / 8 - new_c) < 1e-9,
                 old_u=u_tot / 8, new_u=new_u, old_c=c_tot / 8, new_c=new_c,
                 note='旧 42 字节以太网开销 = MAC 14 + VLAN 4 + FCS 4 + 前导码/IFG 20；新账本把后者另列，线路字节相同')]
    rc = L.build_slot(streams_72(4, 50, 2, lambda b, c: bfp9), 50, 2, T14, P0, '7-2x')
    small = L.build_slot(streams_72(4, 1, 2, lambda b, c: bfp9), 1, 2, T14, P0, '7-2x')
    _, u1, _ = F.uplane_rate(4, 1, bits, 14, 1, 1500)
    c1 = F.cplane_rate(4, 1, 1, K, bfw_bits, 1500)
    out.append(check('A11 旧常数账不覆盖的字段', True,
                     concat_50prb=dict(new_wire=rc.totals['wire_bytes'], old=(u_tot + c_tot) / 8),
                     one_prb=dict(new_wire=small.totals['wire_bytes'], old=(u1 + c1) / 8),
                     fields=['eCPRI 串接与对齐（旧：每消息一帧）', '最短帧补齐（旧：无）', '§8.1.2 按配置拆 C-plane（旧：每 eAxC 每 slot 一条）',
                             '静态格式省 2 字节/段（旧：总按动态）', 'SE 11 只发 beamId 的复用 / 重发', 'A.6 选择性发送与 udCompLen',
                             '7-1 的 C-plane ST 1（旧 split71_rate 无 C-plane）']))
    return out


# ---------------------------------------------------------------- B 编解码

def codec_cases(items):
    out = []
    st = S3.state_inputs(items[0], 'greedy_back')
    T14 = L.SlotTemplate()
    for split in ('7-1', '7-2x'):
        tx0 = S3.transmit(st, split, 'ideal', 'ideal')
        meths = [(0, w) for w in (16, 12, 9, 7, 5)] + [(1, w) for w in (16, 12, 9, 7, 5)] + \
                [(2, w) for w in (12, 9, 7, 5)] + [(3, w) for w in (15, 12, 9, 7, 5)]
        for meth, w in meths:
            tx = S3.transmit(st, split, (meth, w), (1, 9) if split == '7-2x' else None)
            enc = tx['enc'] if split == '7-1' else tx['lenc']
            # 序列化往返：用码流整数组 U-plane 段，经 proto3 → parse3，再用 oran 解压
            ok_rt, worst_rt = True, 0.0
            for key, r in enc.items():
                prbs = r['prbs'] if split == '7-1' else list(range(4))
                comp = P.Comp(meth, w)
                for sym in (0, 2):
                    iq = r['iq'][sym]
                    par = None if r['param'] is None else r['param'][sym]
                    sec = P.USection(1, prbs[0], len(prbs), comp, iq, par)
                    msg = P.UMessage(0, 0, sym, [sec])
                    app, items_ = P.encode_umessage(msg, P0)
                    fr = P.pack_frames([P.Msg('U', 0, 0, app, items_, ('U', 0, sym))], P0)[0]
                    _, ms = Q.parse_frame(fr['bytes'], dict(vlan=True, static_comp=None, udcomplen=False, n_trx=K,
                                                            min_payload=P0.min_payload))
                    s = ms[0]['sections'][0]
                    ok_rt &= np.array_equal(s['iq'], iq) and (par is None or np.array_equal(np.array(s['params']), par & (0x0F if meth == 1 else 0xFF)))
            x = tx0['x'] if split == '7-1' else tx0['S']
            xh = tx['xhat'] if split == '7-1' else tx['shat']
            if split == '7-1':
                act = tx['eaxc']
                xs, xhs = x[:, act].transpose(1, 0, 2).reshape(len(act), -1), xh[:, act].transpose(1, 0, 2).reshape(len(act), -1)
                nz = np.abs(xs) > 0
                xs_list = [xs[k][nz[k]] for k in range(len(act))]
                xh_list = [xhs[k][nz[k]] for k in range(len(act))]
                n = min(len(v) for v in xs_list)
                stt = C3.stats(np.array([v[:n] for v in xs_list]), np.array([v[:n] for v in xh_list]))
            else:
                stt = C3.stats(x.reshape(4, -1), xh.reshape(4, -1))
            clip16 = sum(r['clip16'] for r in enc.values())
            clipw = sum(r['clipw'] for r in enc.values())
            ncomp = sum(r['n_comp'] for r in enc.values())
            out.append(check(f'B U-plane {split} meth{meth}/w{w}', ok_rt, serial_roundtrip=ok_rt,
                             prb_bytes=h_prb(meth, w), **stt, clip16_rate=clip16 / ncomp, clipw_rate=clipw / ncomp,
                             nominal_power='P_max（7-1）/ 1（7-2x 层）', backoff_db=15.0))
    # 7-2x 调制压缩
    tx = S3.transmit(st, '7-2x', (4, 0), (1, 9))
    stt = C3.stats(tx['S'].reshape(4, -1), tx['shat'].reshape(4, -1))
    ok = all(r['clipped'] == 0 for r in tx['lenc'].values())
    out.append(check('B U-plane 7-2x 调制压缩（256QAM 数据 w=4、DMRS w=1）', ok and stt['evm'] < 2 ** -10, **stt,
                     note='误差只来自 15 位 scaler 量化（附录 A.5 NOTE）'))
    mc = C3.ModCodec(scaler_floor=True)
    r = mc.roundtrip(tx['S'][0], tx['width'][0], tx['unit'][0], tx['width'][0].max(axis=1, keepdims=True).clip(min=1))
    amp_ok = bool(np.all(np.abs(r['x_hat']) <= np.abs(tx['S'][0]) * (1 + 1e-12) + 1e-15))
    out.append(check('B 调制压缩 scaler 向下取整不升功率', amp_ok, evm=C3.stats(tx['S'][:1].reshape(1, -1), r['x_hat'].reshape(1, -1))['evm']))
    # SE 11 权值
    for meth, w in [(0, 16), (0, 12), (0, 9), (1, 9), (1, 7), (1, 5), (2, 9), (2, 7), (3, 9), (3, 7)]:
        tx = S3.transmit(st, '7-2x', 'ideal', (meth, w))
        ok_rt = True
        for (g, r_), r in tx['benc'].items():
            comp = P.Comp(meth, w)
            bundles = [dict(beam_id=1 + u, param=0 if r['param'] is None else int(r['param'][u, 0]), w=r['iq'][u, 0])
                       for u in range(4)]
            cmsg = P.CMessage(0, 0, 0, [P.CSection(1, 2 * g, 2, 14, [P.SE11(False, 2, comp, [bundles[0]])], beam_id=1)])
            app, items_ = P.encode_cmessage(cmsg, P0)
            fr = P.pack_frames([P.Msg('C', 0, 0, app, items_, ('C', 0, 0))], P0)[0]
            _, ms = Q.parse_frame(fr['bytes'], dict(vlan=True, static_comp=None, udcomplen=False, n_trx=K, min_payload=P0.min_payload))
            bd = ms[0]['sections'][0]['exts'][0]['bundles'][0]
            ok_rt &= np.array_equal(bd['w'], r['iq'][0, 0])
        W = np.concatenate([tx['Wg'][g] for g in range(2)])
        Wh = np.concatenate([tx['What'][g] for g in range(2)])
        nz = np.abs(W) > 0
        evm = float(np.sqrt(np.sum(np.abs(Wh - W)[nz] ** 2) / np.sum(np.abs(W)[nz] ** 2)))
        zero_ok = bool(np.all(Wh[~nz] == 0))
        out.append(check(f'B SE11 权值 bfwCompMeth {meth}/w{w}', ok_rt and zero_ok, serial_roundtrip=ok_rt, weight_evm=evm,
                         inactive_zero=zero_ok, bundle_bytes=P.BFW_PARAM_BYTES[meth] + 2 + (2 * K * w + 7) // 8))
    return out


# ---------------------------------------------------------------- C 功率、D SE

def power_cases(items):
    out = []
    for it in items[:3]:
        st = S3.state_inputs(it, 'greedy_back')
        for split, uc, bc in (('7-1', 'ideal', None), ('7-2x', 'ideal', 'ideal')):
            P_, _ = S3.power(st, split, uc, bc, None, n_rep=4)
            exact = np.array([np.sum(np.abs(st['W'][b // 2]) ** 2, axis=1) for b in range(4)])
            rel = float(np.max(np.abs(P_ - exact)) / S3.env2.P_MAX)
            out.append(check(f'C 理想功率 {split} 布局 {it["layout"]}/{it["noise_dbm"]}', rel < 1e-12,
                             rel_err=rel, max_over_pmax=float(P_.max() / S3.env2.P_MAX)))
        # 7-2x 两种功率算法在指定样本上一致：逐 PRB 直接平均 vs 完整层相关矩阵的二次型
        tx = S3.transmit(st, '7-2x', (1, 9), (1, 9), rng=np.random.default_rng(5))
        syms = [s for s in tx['tmpl'].pdsch if s not in tx['tmpl'].dmrs]
        worst = 0.0
        for b in range(4):
            sl = slice(12 * b, 12 * b + 12)
            sh = tx['shat'][:, syms][:, :, sl].reshape(4, -1)
            R = sh @ sh.conj().T / sh.shape[1]
            Wb = tx['What'][b // 2]
            quad = np.real(np.einsum('ju,uv,jv->j', Wb, R, Wb.conj()))
            direct = np.mean(np.abs(tx['xhat'][syms][:, :, sl]) ** 2, axis=(0, 2))
            m = direct > 0
            worst = max(worst, float(np.max(np.abs(quad[m] - direct[m]) / direct[m])))
        out.append(check(f'C 7-2x 功率两条路径一致（指定样本）布局 {it["layout"]}', worst < 1e-6, rel_diff=worst))
        # DMRS 符号的平均波形功率（统计口径：Type 1、两个 CDM 组、未做 DMRS EPRE 提升）
        dm = [s for s in tx['tmpl'].dmrs]
        pd_ = np.mean(np.abs(tx['xhat'][dm]) ** 2, axis=(0, 2))
        pdat = np.mean(np.abs(tx['xhat'][syms]) ** 2, axis=(0, 2))
        m = pdat > 0
        out.append(check(f'C DMRS 平均波形功率 / 数据功率 布局 {it["layout"]}', True,
                         ratio=float(np.median(pd_[m] / pdat[m])),
                         note='未做 TS 38.214 §4.1 的 DMRS EPRE 提升；D06 约束按数据 RE 核算'))
        # 返回值与最后一次评估同一轮：恒超限的替代打分器（逐项 11 mW）、max_iter = 1（review_M3.md 末段的反例）
        if it is items[0]:
            fs = S3.feasible_scale(st, '7-1', 'ideal', None, max_iter=1,
                                   scorer=lambda c: (np.full((4, 16), 11.0), np.zeros((4, 16))))
            same = fs['c'].tolist() == fs['hist'][-1]['c'] and np.allclose(S3.prg_ratio(fs['P']), fs['hist'][-1]['max_ratio'])
            out.append(check('C 失败分支返回最后一次评估（恒超限、max_iter = 1）', (not fs['ok']) and same,
                             returned_c=fs['c'].tolist(), last_evaluated_c=fs['hist'][-1]['c'], n_eval=len(fs['hist']),
                             history=fs['hist']))
            # 部分 PRG 可行、部分恒超限：返回点须为实测（最后一次评估）
            def sc2(c):
                P_ = np.full((4, 16), 9.0)
                P_[2:] = 11.0
                return P_ * (np.repeat(c, 2)[:, None] ** 2), np.zeros((4, 16))
            fs = S3.feasible_scale(st, '7-1', 'ideal', None, max_iter=3, scorer=sc2)
            same = fs['c'].tolist() == fs['hist'][-1]['c'] and np.allclose(S3.prg_ratio(fs['P']), fs['hist'][-1]['max_ratio'])
            out.append(check('C 可缩放的替代打分器：返回点为实测可行点', fs['ok'] and same, returned_c=fs['c'].tolist(),
                             max_ratio=S3.prg_ratio(fs['P']).tolist(), n_eval=len(fs['hist'])))
        # 拟合样本求缩放（16 slot、种子 1）→ 独立符号流复核（128 slot、种子 194）
        for split, uc, bc in (('7-1', (1, 9), None), ('7-1', (1, 5), None), ('7-2x', (1, 9), (1, 9)), ('7-2x', (4, 0), (1, 5))):
            fs = S3.feasible_scale(st, split, uc, bc, n_rep=16, seed=1)
            ind = S3.check_power(st, split, uc, bc, fs['c'])
            same = fs['hist'][-1]['c'] == fs['c'].tolist() and np.allclose(S3.prg_ratio(fs['P']), fs['hist'][-1]['max_ratio'])
            ind_ok = max(ind['max_ratio']) <= 1 + 1e-6
            out.append(check(f'C 预缩放 {split} U{uc} W{bc} 布局 {it["layout"]}/{it["noise_dbm"]}', fs['ok'] and same,
                             c=fs['c'].tolist(), fit_iter=fs['iter'], fit_max_ratio=fs['hist'][-1]['max_ratio'],
                             returned_same_iteration=bool(same), independent=ind, independent_within_1e6=bool(ind_ok),
                             note='拟合样本上的 1e-6 只是指定样本的数值验收；独立复核结果如实报告，不作为本项通过条件'))
    return out


def se_cases(items, n_states):
    out = []
    worst = {'7-1': 0.0, '7-2x': 0.0}
    n = 0
    for it in items[:n_states]:
        st = S3.state_inputs(it, 'greedy_back')
        for split in ('7-1', '7-2x'):
            tx = S3.transmit(st, split, 'ideal', 'ideal')
            r = S3.se(tx, st)
            worst[split] = max(worst[split], abs(r['est'] - it['greedy_back']['est']) / it['greedy_back']['est'],
                               abs(r['true'] - it['greedy_back']['true']) / it['greedy_back']['true'])
        n += 1
    out.append(check('D 理想前传退化与 M2-02 冻结值一致', max(worst.values()) < 1e-9, n_states=n, rel_err=worst))
    wi = 0.0
    for it in items[:4]:
        st = S3.state_inputs(it, 'greedy_back')
        for split, uc, bc in (('7-1', (1, 7), None), ('7-2x', (1, 7), (1, 7))):
            tx = S3.transmit(st, split, uc, bc)
            X, xh, Ss = S3.data_blocks(tx, st, 'true')
            a = se3.se_indep(X, xh, Ss, st['s2'])
            b = se3.se_state(X, xh, Ss, st['s2'])[0]
            wi = max(wi, abs(a - b) / b)
    out.append(check('D se3 与独立显式实现一致（压缩后）', wi < 1e-9, rel_err=wi))
    # 真 H 隔离：把真实信道换成无关随机信道，发射信号与估计侧 SE 不变
    st = S3.state_inputs(items[0], 'greedy_back')
    tx1 = S3.transmit(st, '7-2x', (1, 9), (1, 9))
    st2 = dict(st, D=dict(st['D'], H=np.random.default_rng(9).standard_normal(st['D']['H'].shape) * 1e-5 + 0j))
    tx2 = S3.transmit(st2, '7-2x', (1, 9), (1, 9))
    same = np.array_equal(tx1['xhat'], tx2['xhat']) and S3.se(tx1, st)['est'] == S3.se(tx2, st2)['est']
    out.append(check('D 真 H 只用于盲评', same))
    return out


CANDS = [('7-1', (1, 9), None), ('7-1', (1, 7), None), ('7-1', (1, 5), None), ('7-1', (2, 9), None), ('7-1', (3, 9), None),
         ('7-1', (0, 16), None), ('7-1', (0, 12), None),
         ('7-2x', (1, 9), (1, 9)), ('7-2x', (1, 7), (1, 9)), ('7-2x', (4, 0), (1, 9)), ('7-2x', (4, 0), (1, 7)),
         ('7-2x', (4, 0), (1, 5)), ('7-2x', (4, 0), (0, 16))]


def demo_state(it):
    cm.single_thread()
    t0 = time.perf_counter()
    st = S3.state_inputs(it, 'greedy_back')
    ideal = {split: S3.se(S3.transmit(st, split, 'ideal', 'ideal'), st) for split in ('7-1', '7-2x')}
    rows = []
    for split, uc, bc in CANDS:
        fs = S3.feasible_scale(st, split, uc, bc, n_rep=16, seed=1)
        ok, c = fs['ok'], fs['c']
        ind = S3.check_power(st, split, uc, bc, c, n_rep=32)
        tx = S3.transmit(st, split, uc, bc, scale=c)
        r = S3.se(tx, st)
        rows.append(dict(layout=it['layout'], noise=it['noise_dbm'], split=split, u=uc, w=bc, feasible=ok, c=c.tolist(),
                         n_eval=len(fs['hist']), indep_max_ratio=max(ind['max_ratio']), indep_se_ratio=max(ind['se_ratio']),
                         se_est=r['est'], se_true=r['true'], ideal=ideal[split]['est'],
                         loss_rel=(ideal[split]['est'] - r['est']) / ideal[split]['est'],
                         attain_T=bool(r['est'] >= it['T'] - 1e-9)))
    return rows, time.perf_counter() - t0


def scoring_demo(items, n_states, workers=12):
    """一组状态 × 编解码的打分示例（M3-02 的候选与计算量估计用）：功率可行缩放、独立复核、SE（估计/真实）、相对理想的损失。"""
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.perf_counter()
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(demo_state, items[:n_states]))
    rows = [r for rr, _ in res for r in rr]
    cpu = sum(t for _, t in res)
    sec = time.perf_counter() - t0
    agg = {}
    for r in rows:
        k = f"{r['split']} U{tuple(r['u'])} W{None if r['w'] is None else tuple(r['w'])}"
        a = agg.setdefault(k, dict(n=0, feasible=0, attain=0, loss=[], indep=[], n_eval=[]))
        a['n'] += 1
        a['feasible'] += r['feasible']
        a['attain'] += r['attain_T']
        a['loss'].append(r['loss_rel'])
        a['indep'].append(r['indep_max_ratio'])
        a['n_eval'].append(r['n_eval'])
    for a in agg.values():
        a['loss_mean'] = float(np.mean(a['loss']))
        a['loss_max'] = float(np.max(a['loss']))
        a['indep_max_ratio_max'] = float(np.max(a['indep']))
        a['indep_over_1e6'] = int(np.sum(np.array(a['indep']) > 1 + 1e-6))
        a['n_eval_mean'] = float(np.mean(a['n_eval']))
        del a['loss'], a['indep'], a['n_eval']
    return rows, agg, dict(wall_s=sec, cpu_s=cpu, per_state_cpu_s=cpu / max(1, n_states), workers=workers)


def main():
    cm.single_thread()
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-se', type=int, default=60)
    ap.add_argument('--n-demo', type=int, default=24)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    run = cm.Run('m3_accept', dict(profile=P0.__dict__, no_concat=NOCAT.__dict__, n_se=a.n_se, n_demo=a.n_demo,
                                   frozen=str(S3.FROZEN)), tag=a.tag)
    fz = S3.load_frozen()
    items = [it for it in fz['states'] if it['exact_feasible'] and it['noise_dbm'] in (-90, -70, -50)]
    rng = np.random.default_rng(20261129)
    items = [items[i] for i in rng.permutation(len(items))]
    res = []
    for name, f in (('A1', single_msgs_case), ('A2-A8', slot_cases), ('A9', reject_cases), ('A10', capability_case),
                    ('A11', legacy_case)):
        t = time.perf_counter()
        r = f()
        res.extend(r)
        run.log(name, f'{time.perf_counter() - t:.1f}s', [(x['name'], x['ok']) for x in r])
    for name, f in (('B', codec_cases), ('C', power_cases)):
        t = time.perf_counter()
        r = f(items)
        res.extend(r)
        run.log(name, f'{time.perf_counter() - t:.1f}s', sum(x['ok'] for x in r), '/', len(r))
    t = time.perf_counter()
    r = se_cases(items, a.n_se)
    res.extend(r)
    run.log('D', f'{time.perf_counter() - t:.1f}s', [(x['name'], x['ok']) for x in r])
    rows, agg, sec = scoring_demo(items, a.n_demo, a.workers)
    run.log('demo', json.dumps(sec), json.dumps(agg, ensure_ascii=False))
    ok = all(x['ok'] for x in res)
    run.save_json('accept.json', dict(results=res, all_ok=ok))
    run.save_json('scoring_demo.json', dict(rows=rows, aggregate=agg, timing=sec, n_states=a.n_demo, candidates=CANDS))
    for x in res:
        if not x['ok']:
            run.log('FAIL', json.dumps(x, ensure_ascii=False, default=str)[:2000])
    run.log('all_ok', ok, f'{sum(x["ok"] for x in res)}/{len(res)}')
    run.finish(ok)


if __name__ == '__main__':
    main()
