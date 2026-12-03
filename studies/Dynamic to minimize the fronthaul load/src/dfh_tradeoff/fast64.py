"""DFH-20261203-02 账本快路径的主题内适配：gnn_compression/m3/fast3.py 的逐行副本，唯一改动是 SE 11 的 TRX 数。

fast3._se11 把每个 bundle 的权值长度写死为 2·4·bfwIqWidth（K = 4），ru_frames 的 n_trx 形参未被使用；
ledger3.build_slot / proto3 按实际权值数组长度序列化。K = 1（单天线 O-RU）时 fast3 对 Cat B 每个发送的 bundle 多计
2·3·bfwIqWidth/8 字节（fx16 为 12 字节），快慢账本不一致。本文件把 n_trx 传入 _se11，其余逐行与 fast3 相同
（验收 accept64.py 的 C8 用 ledger3 完整序列化 + parse3 逐帧反解析核对 0 B，并记录 fast3 原版的差值作为反例）。
不修改 fast3 本身（共享模块）。
"""

import math

import proto3 as P

TAG_METH = (4, 6, 8)


def _runs(idx):
    out = []
    for i in idx:
        if out and i == out[-1][0] + out[-1][1]:
            out[-1] = (out[-1][0], out[-1][1] + 1)
        else:
            out.append((i, 1))
    return out


def _split_prg(run, prg):
    s, n = run
    out = []
    while n:
        k = min(n, prg - (s % prg)) if s % prg else n
        out.append((s, k))
        s, n = s + k, n - k
    return out


def _split_fmt(run, prg, fmt):
    s, n = run
    out, cur = [], [s, 0]
    for b in range(s, s + n):
        if cur[1] and b % prg == 0 and fmt(b // prg) != fmt((b - 1) // prg):
            out.append(tuple(cur))
            cur = [b, 0]
        cur[1] += 1
    out.append(tuple(cur))
    return out


def _prb_bytes(c):
    return P.UD_PARAM_BYTES[c.meth] + (24 * c.width + 7) // 8


def _usec(c, n, static, profile):
    hdr = 4 + (0 if static else 2) + (2 if (c.meth in P.SELECTIVE and profile.udcomplen) else 0) + (4 if c.meth in (7, 8) else 0)
    return hdr + n * _prb_bytes(c)


def _se11(n_bundles, comp, disable, n_trx):
    if disable:
        n = 5 + 2 * n_bundles
    else:
        n = 6 + n_bundles * (P.BFW_PARAM_BYTES[comp.meth] + 2 + (2 * n_trx * comp.width + 7) // 8)
    return n + (-n) % 4


def ru_frames(eaxcs, n_prb, prg, tmpl, profile, split, static=False, symbol_mode='messages', n_trx=None):
    """eaxcs：[dict(cfg=fn(b, cls) → Comp|None, bfw_fmt=fn(g) → Comp（7-2x）, mod_ext_bytes=fn(comp, tag) → 字节)]。
    返回逐帧字节列表（与 ledger3 的 pack 顺序一致）。只支持非选择性方法（选择性方法的长度依赖掩码，搜索中不用）。"""
    if n_trx is None:
        raise ValueError('fast64.ru_frames 须显式给出 n_trx（每个 O-RU 的 TRX 数）')
    cmsgs, umsgs = [], []                         # (group, size)
    for e in eaxcs:
        use = {}
        for sym in tmpl.pdsch:
            cls_ = tmpl.cls(sym)
            for b in range(n_prb):
                c = e['cfg'](b, cls_)
                if c is None:
                    continue
                if c.meth in P.SELECTIVE:
                    raise ValueError('快路径不支持选择性发送')
                tag = cls_ if c.meth in TAG_METH else ''
                use.setdefault((c, tag), {}).setdefault(sym, []).append(b)
        blocks = []
        for (c, tag), by_sym in use.items():
            cur = None
            for s_ in sorted(by_sym):
                prbs = tuple(by_sym[s_])
                if cur and s_ == cur[2] + cur[3] and prbs == cur[4]:
                    cur[3] += 1
                else:
                    if cur:
                        blocks.append(tuple(cur))
                    cur = [c, tag, s_, 1, prbs]
            if cur:
                blocks.append(tuple(cur))
        per_msg, usec, se6_ids, sec_id = {}, {}, {}, 0
        for c, tag, s0, ns, prbs in sorted(blocks, key=lambda x: (x[2], x[0].meth, x[0].width, x[1])):
            runs = [r for run in _runs(list(prbs)) for r in (_split_prg(run, prg) if split == '7-2x' else [run])]
            if split == '7-2x':
                runs = [r2 for r in runs for r2 in _split_fmt(r, prg, e['bfw_fmt'])]
            for start, n in runs:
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
                per_msg[key]['secs'].append(dict(sid=sid, start=start, n=n, s0=s0, ns=ns))
                for s_ in range(s0, s0 + ns):
                    usec.setdefault(s_, []).append((sid, start, n, c))
        sent_at = {}
        order = sorted(per_msg.values(), key=lambda m: (m['start_symbol'], m['comp'].meth, m['comp'].width, m['tag']))
        for mi, m in enumerate(order):
            secs = m['secs']
            if symbol_mode == 'se6':
                seen, uniq = set(), []
                for sd in secs:
                    k = (sd['start'], sd['n'])
                    if k not in seen:
                        seen.add(k)
                        uniq.append(sd)
                secs_eff = uniq
            else:
                secs_eff = secs
            size = 8 + 8
            # SE 11 的复用逐段决定（与 ledger3 相同：按原段序遍历，se6 下重复段也参与 sent_at 更新）
            for sd in secs:
                ext = 0
                if symbol_mode == 'se6':
                    ext += 8
                if split == '7-2x':
                    nb = -(-sd['n'] // prg)
                    prgs = [(sd['start'] + i * prg) // prg for i in range(nb)]
                    beams = [e['beam_base'] + p_ for p_ in prgs]
                    can = []
                    for bm in beams:
                        if bm not in sent_at:
                            can.append(False)
                            continue
                        mi0, ss0 = sent_at[bm]
                        can.append(not (profile.beam_contention_control and ss0 == m['start_symbol'] and mi0 != mi))
                    if all(can):
                        ext += _se11(nb, None, True, n_trx)
                    else:
                        comp = e['bfw_fmt'](prgs[0])
                        ext += _se11(nb, comp, False, n_trx)
                        for bm in beams:
                            if bm not in sent_at:
                                sent_at[bm] = (mi, m['start_symbol'])
                if m['comp'].meth in TAG_METH:
                    ext += e['mod_ext_bytes'](m['comp'], m['tag'])
                sd['ext'] = ext
            size += sum(8 + sd['ext'] for sd in secs_eff)
            cmsgs.append((m['start_symbol'], size))
        for sym in sorted(usec):
            entries = sorted(usec[sym], key=lambda x: x[1])
            limit = profile.mtu - P.ECPRI_HDR - 4
            cur, out = 0, []
            queue = [(n, c) for _, _, n, c in entries]
            parts = []
            while queue:
                n, c = queue.pop(0)
                b_ = _usec(c, n, static, profile)
                if cur + b_ <= limit:
                    cur += b_
                    continue
                k = 0
                for kk in range(1, n):
                    if _usec(c, kk, static, profile) <= limit - cur:
                        k = kk
                    else:
                        break
                if k == 0:
                    if cur == 0:
                        raise ValueError('单个 PRB 的段也超过 MTU')
                    parts.append(cur)
                    cur = 0
                    queue.insert(0, (n, c))
                    continue
                cur += _usec(c, k, static, profile)
                parts.append(cur)
                cur = 0
                queue.insert(0, (n - k, c))
            if cur:
                parts.append(cur)
            for p_ in parts:
                umsgs.append((sym, 8 + 4 + p_))
    frames = []
    for msgs in (sorted(cmsgs, key=lambda x: x[0]), sorted(umsgs, key=lambda x: x[0])):
        groups = {}
        for g_, sz in msgs:
            if sz > profile.mtu:
                raise ValueError('消息超过 MTU')
            groups.setdefault(g_, []).append(sz)
        for g_, sizes in groups.items():
            cur = None
            for sz in sizes:
                if cur is not None and profile.concat and cur + (-cur) % 4 + sz <= profile.mtu:
                    cur += (-cur) % 4 + sz
                    continue
                if cur is not None:
                    frames.append(max(cur, profile.min_payload) + profile.eth_overhead)
                cur = sz
            if cur is not None:
                frames.append(max(cur, profile.min_payload) + profile.eth_overhead)
    return frames
