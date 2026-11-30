"""M3 独立解析器：只按 CUS v22 的字段表从以太网帧字节反解析，不导入 proto3。

用于验收：逐帧独立统计各条目字节数（位数），还原 U-plane 的 udCompParam/I/Q 与 C-plane 的段、SE 11 权值、beamId，
检查 FCS、eCPRI 串接对齐、ecpriPayload 与 extLen 一致、填充为零。
静态 U-plane 格式、选择性发送方法的 udCompLen 与 O-RU 的 TRX 数 L 属于 M-plane 配置，以参数传入（与真实 O-RU 相同）。
"""

import zlib

import numpy as np

UDP = {0: 0, 1: 1, 2: 1, 3: 1, 4: 0, 5: 2, 6: 2, 7: 1, 8: 0}
BFWP = {0: 0, 1: 1, 2: 1, 3: 1}


class Reader:
    def __init__(self, data):
        self.data = data
        self.bits = np.unpackbits(np.frombuffer(bytes(data), np.uint8))
        self.pos = 0                      # 位
        self.count = {}

    def get(self, n, item=None):
        if n == 0:
            return 0
        if self.pos + n > len(self.bits):
            raise ValueError('越界读取')
        seg = self.bits[self.pos:self.pos + n]
        v = int(seg.dot(1 << np.arange(n - 1, -1, -1, dtype=np.int64))) if n <= 62 else int(''.join(map(str, seg)), 2)
        self.pos += n
        if item:
            self.count[item] = self.count.get(item, 0) + n
        return v

    def get_signed(self, n, item):
        v = self.get(n, item)
        return v - (1 << n) if v >= (1 << (n - 1)) else v

    def get_signed_block(self, n, count, item):
        """连续 count 个 n 位补码整数（向量化）。"""
        if count == 0:
            return np.zeros(0, np.int64)
        seg = self.bits[self.pos:self.pos + n * count].reshape(count, n).astype(np.int64)
        v = seg @ (1 << np.arange(n - 1, -1, -1, dtype=np.int64))
        v = np.where(v >= (1 << (n - 1)), v - (1 << n), v)
        self.pos += n * count
        if item:
            self.count[item] = self.count.get(item, 0) + n * count
        return v

    def align(self, item, unit=8):
        r = (-self.pos) % unit
        if r:
            z = self.get(r, item)
            if z:
                raise ValueError('补位不为零')
        return r


def parse_frame(data, cfg):
    """cfg：dict(vlan, static_comp=(meth, width) 或 None, udcomplen, n_trx, min_payload)。返回 (逐条目位数, 消息列表)。"""
    count = {}
    body, fcs = data[:-4], data[-4:]
    if zlib.crc32(body).to_bytes(4, 'little') != fcs:
        raise ValueError('FCS 错误')
    off = 12
    count['eth_hdr'] = 14 * 8
    if body[off:off + 2] == b'\x81\x00':
        count['vlan'] = 32
        off += 4
    else:
        count['vlan'] = 0
    if body[off:off + 2] != b'\xae\xfe':
        raise ValueError('EtherType 不是 eCPRI')
    off += 2
    count['fcs'] = 32
    payload = body[off:]
    pos = 0
    msgs = []
    count['concat_pad'] = 0
    while True:
        h = payload[pos:pos + 4]
        version, cbit, mtype = h[0] >> 4, h[0] & 1, h[1]
        size = int.from_bytes(h[2:4], 'big')
        if version != 1:
            raise ValueError('eCPRI 版本')
        msg = payload[pos:pos + 4 + size]
        count['ecpri_hdr'] = count.get('ecpri_hdr', 0) + 64
        m = _parse_u(msg[8:], cfg, count) if mtype == 0 else _parse_c(msg[8:], cfg, count)
        m.update(eaxc=int.from_bytes(msg[4:6], 'big'), seq=msg[6], e=msg[7] >> 7, sub=msg[7] & 0x7F, type=mtype)
        msgs.append(m)
        pos += 4 + size
        if not cbit:
            break
        pad = (-pos) % 4
        if any(payload[pos:pos + pad]):
            raise ValueError('串接填充不为零')
        count['concat_pad'] += pad * 8
        pos += pad
    rest = payload[pos:]
    if any(rest):
        raise ValueError('以太网填充不为零')
    if len(payload) > len(payload[:pos]) and len(payload) != max(cfg['min_payload'], pos):
        raise ValueError('以太网填充长度与最短帧不符')
    count['eth_pad'] = len(rest) * 8
    return count, msgs


def _parse_u(app, cfg, count):
    r = Reader(app)
    hdr = dict(dir=r.get(1, 'u_app_hdr'), ver=r.get(3, 'u_app_hdr'), filt=r.get(4, 'u_app_hdr'),
               frame=r.get(8, 'u_app_hdr'), subframe=r.get(4, 'u_app_hdr'), slot=r.get(6, 'u_app_hdr'),
               symbol=r.get(6, 'u_app_hdr'))
    secs = []
    while r.pos < 8 * len(app):
        s = dict(section_id=r.get(12, 'u_sec_hdr'), rb=r.get(1, 'u_sec_hdr'), sym_inc=r.get(1, 'u_sec_hdr'),
                 start_prb=r.get(10, 'u_sec_hdr'), num_prb=r.get(8, 'u_sec_hdr'))
        if cfg.get('static_comp') is None:
            b = r.get(8, 'u_comp_hdr')
            if r.get(8, 'u_comp_hdr'):
                raise ValueError('reserved 不为零')
            meth, width = b & 0x0F, (b >> 4) or 16
        else:
            meth, width = cfg['static_comp']
        s.update(meth=meth, width=width)
        if meth in (5, 6, 7, 8) and cfg.get('udcomplen'):
            s['ud_comp_len'] = r.get(16, 'u_comp_len')
        masks = None
        if meth in (7, 8):
            r.get(4, 'u_res_mask')
            m1 = r.get(12, 'u_res_mask')
            r.get(4, 'u_res_mask')
            m2 = r.get(12, 'u_res_mask')
            masks = (m1, m2)
        params, iq, sent = [], [], []
        start_bits = r.pos
        for p in range(s['num_prb']):
            mk = 0xFFF
            if meth in (1, 2, 3, 7):
                params.append(r.get(8, 'u_comp_param'))
            elif meth in (5, 6):
                hi = r.get(4, 'u_comp_param')
                ex = r.get(4, 'u_comp_param')
                lo = r.get(8, 'u_comp_param')
                mk = (hi << 8) | lo
                params.append(ex)
            if masks is not None:
                mk = masks[0] if p % 2 == 0 else masks[1]
            res = [k for k in range(12) if (mk >> k) & 1]
            vals = np.zeros((12, 2), np.int64)
            blk = r.get_signed_block(width, 2 * len(res), 'u_iq').reshape(len(res), 2)
            for i_, k in enumerate(res):
                vals[k] = blk[i_]
            iq.append(vals)
            sent.append(res)
            if meth != 8:
                r.align('u_bit_pad')
        if meth == 8:
            r.align('u_bit_pad')
        if 'ud_comp_len' in s and s['ud_comp_len'] * 8 != r.pos - start_bits:
            raise ValueError('udCompLen 与 PRB 字段长度不符')
        s.update(params=params, iq=np.array(iq), sent=sent)
        secs.append(s)
    for k, v in r.count.items():
        count[k] = count.get(k, 0) + v
    return dict(plane='U', hdr=hdr, sections=secs)


def _parse_c(app, cfg, count):
    r = Reader(app)
    hdr = dict(dir=r.get(1, 'c_app_hdr'), ver=r.get(3, 'c_app_hdr'), filt=r.get(4, 'c_app_hdr'),
               frame=r.get(8, 'c_app_hdr'), subframe=r.get(4, 'c_app_hdr'), slot=r.get(6, 'c_app_hdr'),
               start_symbol=r.get(6, 'c_app_hdr'), n_sec=r.get(8, 'c_app_hdr'), st=r.get(8, 'c_app_hdr'),
               ud_comp_hdr=r.get(8, 'c_app_hdr'))
    r.get(8, 'c_app_hdr')
    if hdr['st'] != 1:
        raise ValueError('只解析 ST 1')
    secs = []
    for _ in range(hdr['n_sec']):
        s = dict(section_id=r.get(12, 'c_sec'), rb=r.get(1, 'c_sec'), sym_inc=r.get(1, 'c_sec'),
                 start_prb=r.get(10, 'c_sec'), num_prb=r.get(8, 'c_sec'), re_mask=r.get(12, 'c_sec'),
                 num_symbol=r.get(4, 'c_sec'))
        ef = r.get(1, 'c_sec')
        s['beam_id'] = r.get(15, 'c_sec')
        exts = []
        while ef:
            start = r.pos
            ef = r.get(1, None)
            etype = r.get(7, None)
            if etype == 11:
                ext_len = r.get(16, None)
                count_key = 'se11_hdr'
                c = {'se11_hdr': 24}
                dis = r.get(1, None)
                r.get(1, None)
                r.get(6, None)
                nbp = r.get(8, None)
                c['se11_hdr'] += 16
                comp = None
                if not dis:
                    b = r.get(8, None)
                    c['se11_hdr'] += 8
                    comp = (b & 0x0F, (b >> 4) or 16)
                n_b = -(-s['num_prb'] // nbp)
                bundles = []
                for _b in range(n_b):
                    bd = {}
                    if not dis:
                        pb = BFWP[comp[0]]
                        if pb:
                            bd['param'] = r.get(8, None)
                            c['se11_param'] = c.get('se11_param', 0) + 8
                    bd['cont'] = r.get(1, None)
                    bd['beam_id'] = r.get(15, None)
                    c['se11_beam'] = c.get('se11_beam', 0) + 16
                    if not dis:
                        w = r.get_signed_block(comp[1], 2 * cfg['n_trx'], None).reshape(cfg['n_trx'], 2)
                        c['se11_bfw'] = c.get('se11_bfw', 0) + 2 * cfg['n_trx'] * comp[1]
                        bd['w'] = w
                        pad = (-r.pos) % 8
                        if pad:
                            r.get(pad, None)
                            c['se11_bfw_pad'] = c.get('se11_bfw_pad', 0) + pad
                    bundles.append(bd)
                end = start + ext_len * 32
                pad = end - r.pos
                if pad < 0 or pad >= 32:
                    raise ValueError('SE 11 的 extLen 与内容不符')
                if r.get(pad, None):
                    raise ValueError('SE 11 补零不为零')
                c['se11_pad'] = c.get('se11_pad', 0) + pad
                for k, v in c.items():
                    count[k] = count.get(k, 0) + v
                exts.append(dict(type=11, disable=dis, num_bund_prb=nbp, comp=comp, bundles=bundles))
                del count_key
            else:
                ext_len = r.get(8, None)
                key = f'se{etype}'
                body = ext_len * 32 - 16
                fields = r.get(body, None)
                count[key] = count.get(key, 0) + ext_len * 32
                exts.append(dict(type=etype, ext_len=ext_len, raw=fields))
        s['exts'] = exts
        secs.append(s)
    if r.pos != 8 * len(app):
        raise ValueError('C-plane 消息长度与段不符')
    for k, v in r.count.items():
        count[k] = count.get(k, 0) + v
    return dict(plane='C', hdr=hdr, sections=secs)
