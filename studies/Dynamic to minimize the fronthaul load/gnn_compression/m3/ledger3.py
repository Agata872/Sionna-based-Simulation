"""M3 一个 O-RU、一个 slot 的下行前传账本：由发送计划构造 U-plane / C-plane 消息并装帧（逐位序列化见 proto3）。

发送计划（plan §2.2、§3，任务书 M3-01 的“协议与账本”）：
- 7-1（Cat A 代理）：每根有数据的天线一个 eAxC，U-plane 发已预编码的天线 IQ；C-plane 为 ST 1，不带权值。
- 7-2x（Cat B ZF）：每个活跃 RU 发 L = U 个层 eAxC，U-plane 发层符号；C-plane 用 SE 11 下发权值。
  - 每个 bundle 含该层 K 个 TRX 的复权值，关闭天线为零值。
  - numBundPrb = PRG 大小；C-plane 段在 PRG 边界对齐，每个 bundle 恰为一个 PRG 的 W。
- 一个 eAxC 在 PRB 与符号上的 U-plane 配置记为 cfg(prb, 符号类)，符号类为 'data' 或 'dmrs'。
  - 同配置、PRB 相邻、符号相同的块组成段。
  - 一条 C-plane 消息只含一种配置（§8.1.2）。
  - 不同配置，或同一配置在时间上不连续的符号段：主口径 symbol_mode='messages'，按 startSymbolId 各发一条消息；
    备选 'se6'，一条消息加 SE 6 symbolMask（需 O-RU 支持 SE 6）。
- 权值复用（§12.4.3.1–2）：beamId 在 slot 内首次出现的消息带权值，同一 beamId 的后续段只发 beamId（disableBFWs = 1）。
  - 若 profile.beam_contention_control 为真：同 startSymbolId 的后续消息须重发权值，同一消息内的后续段可省略。
  - SE 11 的 disableBFWs 对整段生效：段内任一 bundle 不能只发 beamId 时，整段带权值，其中已发过的计为重发。
- U-plane：每个 (eAxC, 符号) 一组段，按 MTU 做应用层分片（§5.5.4）。
  - 串接分组：U-plane 按符号，C-plane 按 startSymbolId；两面不同帧。
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

import common3  # noqa: F401  （仓库根目录加入 sys.path，供 default_se4 复用 oran.compression）
import proto3 as P


@dataclass(frozen=True)
class SlotTemplate:
    n_symbols: int = 14
    pdsch: tuple = tuple(range(14))
    dmrs: tuple = (2, 11)

    def cls(self, sym):
        return 'dmrs' if sym in self.dmrs else 'data'


@dataclass
class Stream:
    """一个 eAxC 的发送内容。cfg(prb, cls) → proto3.Comp 或 None（该 PRB 不发）。
    payload(sym, prbs, comp) → (param [n], iq [n, 12, 2], mask [n, 12] 或 None)。
    bfw（仅 7-2x）：prg → dict(comp=Comp, param, w [K, 2])，逐 PRG 的权值格式与编码权值；
    兼容写法 dict(comp=Comp, prg → dict(param, w)) 表示所有 PRG 同一格式。"""
    eaxc: int
    cfg: Callable
    payload: Callable
    bfw: Optional[dict] = None
    beam_base: Optional[int] = None       # None：自动分配全 O-RU 唯一、非零的 beamId（CUS §7.5.3.9，0 = 无波束赋形）
    mod_ext: Optional[Callable] = None    # 调制压缩（udCompMeth 4/6/8）段的参数扩展：(comp, 符号类) → SE4 或 SE5（§7.7.4–7.7.5）
    dmrs_remask: Optional[int] = None     # 调制压缩 DMRS 段的 reMask（本层 CDM 组的 RE；最高位为最低频 RE，§7.5.3.5）


@dataclass
class LedgerResult:
    frames: list
    totals: dict
    by_item: dict
    by_plane: dict
    stats: dict
    msgs: list = field(default_factory=list)


def _runs(sorted_idx):
    """连续整数分段：[(start, length)]。"""
    out = []
    for i in sorted_idx:
        if out and i == out[-1][0] + out[-1][1]:
            out[-1] = (out[-1][0], out[-1][1] + 1)
        else:
            out.append((i, 1))
    return out


def _split_prg(run, prg):
    """把 PRB 段在 PRG 边界拆开，使每段从 PRG 边界开始或落在一个 PRG 内。"""
    s, n = run
    out = []
    while n:
        k = min(n, prg - (s % prg)) if s % prg else n
        out.append((s, k))
        s, n = s + k, n - k
    return out


def default_se4(comp, backoff_db=15.0):
    """SE 4 的默认值：单位功率 QAM（每分量 w = udIqWidth 位）、O-RU 满量程为 16 bit 定点回退 backoff_db，csf = 1。"""
    import math
    import torch
    from oran.compression import encode_scaler, qam_unit
    w = comp.width
    fs = math.sqrt(0.5) * 10 ** (backoff_db / 20)
    sc = qam_unit(2 * w) * 2 ** w / (math.sqrt(2) * fs)
    return P.SE4(1, int(encode_scaler(torch.tensor(sc, dtype=torch.float64))))


def _bfw_comp(bfw, p_):
    e = bfw[p_]
    return e['comp'] if 'comp' in e else bfw['comp']


def _split_fmt(run, prg, bfw):
    """在权值格式改变的 PRG 边界拆段（一个 SE 11 只有一个 bfwCompHdr）。"""
    s, n = run
    out, cur = [], [s, 0]
    for b in range(s, s + n):
        if cur[1] and b % prg == 0 and _bfw_comp(bfw, b // prg) != _bfw_comp(bfw, (b - 1) // prg):
            out.append(tuple(cur))
            cur = [b, 0]
        cur[1] += 1
    out.append(tuple(cur))
    return out


def build_slot(streams: List[Stream], n_prb: int, prg: int, tmpl: SlotTemplate, profile: P.Profile,
               split: str, static: Optional[P.Comp] = None, symbol_mode: str = 'messages', slot: int = 0,
               size_only: bool = False):
    """size_only=True：U-plane 只按 usection_bytes 计长度（不取 payload，选择性发送方法除外），C-plane 照常编码，
    装帧只算长度（proto3.pack_sizes）。用于搜索的长度快路径，须与完整序列化逐帧一致（M3-A3 验收）。"""
    if split not in ('7-1', '7-2x'):
        raise P.ProtocolError('split 须为 7-1 或 7-2x')
    cmsgs, umsgs = [], []
    stats = dict(c_sections=0, u_sections=0, bfw_bundles_sent=0, bfw_bundles_resent=0, bfw_bundles_ref=0,
                 cplane_msgs=0, uplane_msgs=0, configs=set())
    seq = {}
    n_prg = -(-n_prb // prg)
    owner = {}                                             # beamId → (流序号, PRG)：不同权值不得共用 beamId
    for si, st in enumerate(streams):
        if split == '7-2x':
            base = 1 + si * n_prg if st.beam_base is None else st.beam_base
            for p_ in range(n_prg):
                bid = base + p_
                if bid == 0 or bid >= 1 << 15:
                    raise P.ProtocolError(f'beamId {bid} 无效（0 表示无波束赋形，上限 15 位）')
                if bid in owner and owner[bid] != (si, p_):
                    raise P.ProtocolError(f'beamId {bid} 被两组不同权值使用 {owner[bid]} 与 {(si, p_)}')
                owner[bid] = (si, p_)
            st = Stream(st.eaxc, st.cfg, st.payload, st.bfw, base, st.mod_ext, st.dmrs_remask)
        # 每个配置在每个符号上用到的 PRB
        # 调制压缩的数据段与 DMRS 段的 reMask / SE 4/5 不同，按 (配置, 符号类) 区分；其余方法只按配置
        use: Dict[tuple, Dict[int, list]] = {}
        for sym in tmpl.pdsch:
            cls_ = tmpl.cls(sym)
            for b in range(n_prb):
                c = st.cfg(b, cls_)
                if c is None:
                    continue
                if static is not None and c != static:
                    raise P.ProtocolError('静态 U-plane 格式下 eAxC 使用了不同的压缩配置')
                tag = cls_ if c.meth in (4, 6, 8) else ''
                use.setdefault((c, tag), {}).setdefault(sym, []).append(b)
        # 时间上连续且 PRB 集合相同的符号段 → 块
        blocks = []                                        # (comp, tag, sym_start, n_sym, prb_runs)
        for (c, tag), by_sym in use.items():
            stats['configs'].add((c.meth, c.width))
            syms = sorted(by_sym)
            cur = None
            for s_ in syms:
                prbs = tuple(by_sym[s_])
                if cur and s_ == cur[2] + cur[3] and prbs == cur[4]:
                    cur[3] += 1
                else:
                    if cur:
                        blocks.append(tuple(cur))
                    cur = [c, tag, s_, 1, prbs]
            if cur:
                blocks.append(tuple(cur))
        # C-plane 段与消息
        sec_id = 0
        per_msg = {}                                       # key → CMessage 参数
        usec = {}                                          # sym → [(sectionId, start, n, comp)]
        se6_ids = {}                                       # se6 模式：(配置, 起始 PRB, PRB 数) → sectionId
        for c, tag, s0, ns, prbs in sorted(blocks, key=lambda x: (x[2], x[0].meth, x[0].width, x[1])):
            runs = [r for run in _runs(list(prbs)) for r in (_split_prg(run, prg) if split == '7-2x' else [run])]
            if split == '7-2x':
                if st.bfw is None:
                    raise P.ProtocolError('7-2x 需要权值')
                runs = [r2 for r in runs for r2 in _split_fmt(r, prg, st.bfw)]
            for (start, n) in runs:
                if symbol_mode == 'se6':
                    key = (c, tag)
                    if (c, tag, start, n) not in se6_ids:
                        sec_id += 1
                        se6_ids[(c, tag, start, n)] = sec_id
                    sid = se6_ids[(c, tag, start, n)]
                else:
                    key = (c, tag, s0)
                    sec_id += 1
                    sid = sec_id
                per_msg.setdefault(key, dict(comp=c, tag=tag, start_symbol=s0, secs=[]))
                per_msg[key]['secs'].append(dict(section_id=sid, start=start, n=n, s0=s0, ns=ns))
                for s_ in range(s0, s0 + ns):
                    usec.setdefault(s_, []).append((sid, start, n, c))
        # 按 startSymbolId 排序发出 C-plane 消息；SE 11 的权值首发 / 复用
        sent_at = {}                                       # beamId → (消息序号, startSymbolId)
        order = sorted(per_msg.values(), key=lambda m: (m['start_symbol'], m['comp'].meth, m['comp'].width, m['tag']))
        for mi, m in enumerate(order):
            secs = []
            for sd in m['secs']:
                exts = []
                if symbol_mode == 'se6':
                    sym_mask = 0
                    for x in m['secs']:
                        if x['start'] == sd['start'] and x['n'] == sd['n']:
                            for s_ in range(x['s0'], x['s0'] + x['ns']):
                                sym_mask |= 1 << (13 - s_)
                    last = -(-(sd['n'] + sd['start'] % 2) // 2) - 1      # rbgSize = 010b（2 PRB），§7.7.6.3
                    if last > 27:
                        raise P.ProtocolError('SE 6 的 rbgMask 只有 28 位')
                    exts.append(P.SE6(0, 2, (1 << (last + 1)) - 1, 0, sym_mask))
                if split == '7-2x':
                    if st.bfw is None:
                        raise P.ProtocolError('7-2x 需要权值')
                    nb = -(-sd['n'] // prg)
                    prgs = [(sd['start'] + i * prg) // prg for i in range(nb)]
                    beams = [st.beam_base + p_ for p_ in prgs]
                    can_ref = []
                    for bm in beams:
                        if bm not in sent_at:
                            can_ref.append(False)
                            continue
                        mi0, ss0 = sent_at[bm]
                        if profile.beam_contention_control and ss0 == m['start_symbol'] and mi0 != mi:
                            can_ref.append(False)
                        else:
                            can_ref.append(True)
                    if all(can_ref):
                        exts.append(P.SE11(True, prg, None, [dict(beam_id=bm) for bm in beams]))
                        stats['bfw_bundles_ref'] += nb
                    else:
                        bundles = []
                        comps = {_bfw_comp(st.bfw, p_) for p_ in prgs}
                        if len(comps) != 1:
                            raise P.ProtocolError('一个 SE 11 内的 bundle 权值格式不同')
                        for p_, bm in zip(prgs, beams):
                            e = st.bfw[p_]
                            bundles.append(dict(beam_id=bm, param=e['param'], w=e['w']))
                            if bm in sent_at:
                                stats['bfw_bundles_resent'] += 1
                            else:
                                stats['bfw_bundles_sent'] += 1
                                sent_at[bm] = (mi, m['start_symbol'])
                        exts.append(P.SE11(False, prg, comps.pop(), bundles))
                ns = sd['ns'] if symbol_mode != 'se6' else 14 - m['start_symbol']
                re_mask = 0xFFF
                if m['comp'].meth in (4, 6, 8):
                    # 调制压缩：数据段一组 csf/modCompScaler 用 SE 4；半 PRB 的 DMRS 段 reMask 只含本 CDM 组的 RE，
                    # 并用 SE 5 的 mcScaleReMask 指出同一组 RE，未指到的 RE 由 O-RU 重构为零（§7.7.5.2、§7.5.3.5）
                    if m['tag'] == 'dmrs' and st.dmrs_remask is not None:
                        re_mask = st.dmrs_remask
                    if st.mod_ext is not None:
                        exts.append(st.mod_ext(m['comp'], m['tag']))
                    elif m['tag'] == 'dmrs' and st.dmrs_remask is not None:
                        se4 = default_se4(m['comp'])
                        exts.append(P.SE5([(st.dmrs_remask, se4.csf, se4.scaler)]))
                    else:
                        exts.append(default_se4(m['comp']))
                bid = 0 if split == '7-1' else st.beam_base + sd['start'] // prg
                secs.append(P.CSection(sd['section_id'], sd['start'], sd['n'], min(ns, 14), exts, re_mask=re_mask,
                                       beam_id=bid))
            # 同配置、同起始符号的多块（se6 模式下）会重复同一 PRB 段，去重
            if symbol_mode == 'se6':
                seen, uniq = set(), []
                for s in secs:
                    k = (s.start_prb, s.num_prb)
                    if k not in seen:
                        seen.add(k)
                        uniq.append(s)
                secs = uniq
            cm = P.CMessage(st.eaxc, slot, m['start_symbol'], secs)
            app, items = P.encode_cmessage(cm, profile)
            s_ = seq.setdefault(('C', st.eaxc), 0)
            seq[('C', st.eaxc)] += 1
            cmsgs.append(P.Msg('C', st.eaxc, s_, app, items, ('C', slot, m['start_symbol']),
                               dict(start_symbol=m['start_symbol'], comp=[m['comp'].meth, m['comp'].width],
                                    n_sections=len(secs))))
            stats['c_sections'] += len(secs)
        # U-plane：每个符号一组段，按 MTU 应用层分片
        for sym in sorted(usec):
            entries = sorted(usec[sym], key=lambda x: x[1])
            sections = []
            for sid, start, n, c in entries:
                if size_only and c.meth not in P.SELECTIVE:
                    sections.append(P.USection(sid, start, n, c, None, None, None))
                    continue
                param, iq, mask = st.payload(sym, list(range(start, start + n)), c)
                sections.append(P.USection(sid, start, n, c, iq, param, mask))
            limit = profile.mtu - P.ECPRI_HDR - 4
            cur, size = [], 0
            out = []
            queue = list(sections)
            while queue:
                s = queue.pop(0)
                b = P.usection_bytes(s, static is not None, profile)
                if size + b <= limit:
                    cur.append(s)
                    size += b
                    continue
                k = _fit_prbs(s, limit - size, static is not None, profile)
                if k == 0:
                    if not cur:
                        raise P.ProtocolError('单个 PRB 的段也超过 MTU')
                    out.append(cur)
                    cur, size = [], 0
                    queue.insert(0, s)
                    continue
                head, tail = _cut(s, k)
                cur.append(head)
                out.append(cur)
                cur, size = [], 0
                queue.insert(0, tail)
            if cur:
                out.append(cur)
            for part in out:
                s_ = seq.setdefault(('U', st.eaxc), 0)
                seq[('U', st.eaxc)] += 1
                if size_only:
                    size = 4 + sum(P.usection_bytes(x, static is not None, profile) for x in part)
                    umsgs.append(P.Msg('U', st.eaxc, s_, None, {}, ('U', slot, sym),
                                       dict(symbol=sym, n_sections=len(part)), app_size=size))
                else:
                    um = P.UMessage(st.eaxc, slot, sym, part, static=static is not None)
                    app, items = P.encode_umessage(um, profile)
                    umsgs.append(P.Msg('U', st.eaxc, s_, app, items, ('U', slot, sym),
                                       dict(symbol=sym, n_sections=len(part))))
                stats['u_sections'] += len(part)
        # 能力（按端点 = 本 eAxC 计）：C-plane 段描述按覆盖的符号与 slot 计；U-plane 段头按分片后的段头计
        cap = stats.setdefault('capability', dict(c_sec_per_symbol_max=0, c_sec_per_slot_max=0,
                                                  u_hdr_per_symbol_max=0, u_hdr_per_slot_max=0, u_hdr_per_msg_max=0))
        c_cnt = {}
        for m in order:
            for sd in m['secs']:
                for s_ in range(sd['s0'], sd['s0'] + sd['ns']):
                    c_cnt[s_] = c_cnt.get(s_, 0) + 1
        n_c_slot = sum(len({(x['section_id']) for x in m['secs']}) for m in order)
        u_cnt = {}
        for um_ in umsgs:
            if um_.eaxc == st.eaxc:
                u_cnt[um_.meta['symbol']] = u_cnt.get(um_.meta['symbol'], 0) + um_.meta['n_sections']
        u_per_msg = max([um_.meta['n_sections'] for um_ in umsgs if um_.eaxc == st.eaxc] or [0])
        cap['c_sec_per_symbol_max'] = max(cap['c_sec_per_symbol_max'], max(c_cnt.values() or [0]))
        cap['c_sec_per_slot_max'] = max(cap['c_sec_per_slot_max'], n_c_slot)
        cap['u_hdr_per_symbol_max'] = max(cap['u_hdr_per_symbol_max'], max(u_cnt.values() or [0]))
        cap['u_hdr_per_slot_max'] = max(cap['u_hdr_per_slot_max'], sum(u_cnt.values()))
        cap['u_hdr_per_msg_max'] = max(cap['u_hdr_per_msg_max'], u_per_msg)
        for lim, val, what in ((profile.max_sections_per_symbol, max(c_cnt.values() or [0]), 'max-sections-per-symbol'),
                               (profile.max_sections_per_slot, n_c_slot, 'max-sections-per-slot'),
                               (profile.max_uplane_hdr_per_symbol, max(u_cnt.values() or [0]),
                                'max-uplane-section-header-per-symbol'),
                               (profile.max_uplane_hdr_per_slot, sum(u_cnt.values()), 'max-uplane-section-header-per-slot'),
                               (profile.max_hdr_per_umsg, u_per_msg, 'max-section-headers-per-uplane-message')):
            if lim is not None and val > lim:
                raise P.ProtocolError(f'eAxC {st.eaxc}：{what} = {val} 超过能力 {lim}')
    stats['cplane_msgs'], stats['uplane_msgs'] = len(cmsgs), len(umsgs)
    stats['configs'] = sorted(stats['configs'])
    # 时间顺序：C-plane 在前（按 startSymbolId），U-plane 按符号
    allm = sorted(cmsgs, key=lambda m: m.group[2]) + sorted(umsgs, key=lambda m: m.group[2])
    frames = P.pack_sizes(allm, profile) if size_only else P.pack_frames(allm, profile)
    return _summarize(frames, stats, cmsgs + umsgs)


def _fit_prbs(s, room, static, profile):
    best = 0
    for k in range(1, s.num_prb):
        if P.usection_bytes(_cut(s, k)[0], static, profile) <= room:
            best = k
        else:
            break
    return best


def _cut(s, k):
    def sl(x, a, b):
        return None if x is None else x[a:b]
    a = P.USection(s.section_id, s.start_prb, k, s.comp, sl(s.iq, 0, k), sl(s.param, 0, k), sl(s.mask, 0, k))
    b = P.USection(s.section_id, s.start_prb + k, s.num_prb - k, s.comp, sl(s.iq, k, None), sl(s.param, k, None),
                   sl(s.mask, k, None))
    return a, b


def _summarize(frames, stats, msgs):
    by_item, by_plane = {}, {}
    for f in frames:
        r = f['record']
        pl = by_plane.setdefault(r['plane'], dict(frames=0, msgs=0, frame_bytes=0, wire_bytes=0))
        pl['frames'] += 1
        pl['msgs'] += r['n_msgs']
        pl['frame_bytes'] += r['frame_bytes']
        pl['wire_bytes'] += r['wire_bytes']
        for k, v in r['items'].items():
            by_item[k] = by_item.get(k, 0) + v
    totals = dict(frame_bytes=sum(p['frame_bytes'] for p in by_plane.values()),
                  wire_bytes=sum(p['wire_bytes'] for p in by_plane.values()),
                  frames=len(frames), msgs=sum(p['msgs'] for p in by_plane.values()))
    return LedgerResult(frames, totals, by_item, by_plane, stats, msgs)
