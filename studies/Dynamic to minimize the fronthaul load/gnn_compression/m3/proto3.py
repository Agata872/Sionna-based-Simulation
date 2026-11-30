"""M3 下行前传协议：O-RAN CUS v22 的 U-plane、C-plane（ST 1）消息、SE 4/5/6/11、eCPRI 传输头与以太网帧的逐位序列化。

依据为项目内 `3GPP and ORAN report/O-RAN.WG4.TS.CUS.0-R005-v22.00.pdf`（下称 CUS）。
  以太网   §5.1.1 图 5.1.1-1：DA 6 + SA 6 + VLAN 4（可省）+ EtherType 2 + 载荷 + FCS 4；前导码 8 与 IFG 12 另列；
           载荷上限 1500（巨帧 9000，§5.1.1、§5.5.4）。最短帧主口径为 IEEE 802.3 的 64 字节（DA…FCS），
           带 VLAN 时载荷 ≥ 42。图 5.1.1-1 在带 VLAN 时仍标“46…1500”，按字面最短 68 字节，作为备选 profile。
  eCPRI    §5.1.3.2 表 5.1.3.2.1-1，共 8 字节：版本 4b、保留 3b、串接 1b、消息类型 8b（0 = IQ，2 = 实时控制）、
           ecpriPayload 16b、ecpriPcid/Rtcid 16b、ecpriSeqid 16b（seqId 8b、E 1b、subSeqId 7b）。
           ecpriPayload 取公共头（前 4 字节）之后的字节数，含 Pcid/Rtcid 与 Seqid，不含消息后的对齐填充（§5.1.3.2.6）。
           串接（§5.1.3.2.4；plan §3 引 eCPRI v2.0 §3.2.3.2）：每条非末尾消息后补 0–3 字节，使下一条从 4 字节边界开始；
           非末尾消息 C = 1，末尾 C = 0。C-plane 与 U-plane 不同帧（§7.1.1）。
  分片     §5.5.2、§5.5.4 的应用层分片：每条消息 seqId 递增、E = 1、subSeqId = 0；超长 U-plane 段按 PRB 拆到多条消息，
           沿用同一 sectionId。
  U-plane  表 8.3.2-1、§8.3.3：
           - 应用头 4 字节：dataDirection 1b、payloadVersion 3b、filterIndex 4b、frameId 8b、subframeId 4b、slotId 6b、symbolId 6b。
           - 段头 4 字节：sectionId 12b、rb 1b、symInc 1b、startPrbu 10b、numPrbu 8b。
           - 动态格式另有 udCompHdr 1 + reserved 1（§8.3.3.13–14）；M-plane 静态格式时省略。
           - 选择性发送：O-RU 声明支持时另有 udCompLen 2（§8.3.3.19）；方法 0111b/1000b 另有段头掩码 sReSMask1/2 各 2（§8.3.3.20–21）。
           - 每 PRB 的 udCompParam 为 0/1/2 字节（表 8.3.3.15-1），随后是所发 RE 的 I/Q（各 udIqWidth 位，补码，MSB 先）。
           - 每 PRB 末尾补位到字节；方法 1000b 只在段末补位（附录 A.6.1）。
  C-plane  ST 1 表 7.4.3-1：
           - 应用公共头 8 字节：… startSymbolId 6b、numberOfSections 8b、sectionType 8b、udCompHdr 8b、reserved 8b。
           - 段 8 字节：sectionId 12b、rb、symInc、startPrbc 10b、numPrbc 8b、reMask 12b、numSymbol 4b、ef 1b、beamId 15b。
           - 下行 C-plane 的 udCompHdr 置 0（§7.5.2.10）。
           - 一条 C-plane 消息引用的全部 U-plane 段须同一压缩方法和位宽（§8.1.2），由账本层保证。
  扩展     公共字段 §7.6.2：ef 1b + extType 7b；extLen 以 4 字节字计，SE 11 为 16 位，其余为 8 位。
           - SE 4（表 7.7.4.1-1）4 字节。
           - SE 5（表 7.7.5.1-1/-2）：2 字节头 + 每组 28 位，补零到 4 字节。
           - SE 6（表 7.7.6.1-1）8 字节。
           - SE 11，disableBFWs = 0（表 7.7.11.1-1）：头 6 字节（ef/extType 1、extLen 2、disableBFWs/RAD/bundleOffset 1、numBundPrb 1、
             bfwCompHdr 1）；每个 bundle 为 bfwCompParam（表 7.7.1.3-1，0/1 字节）、contInd/beamId 2、L 个 TRX 的 bfwI/bfwQ；
             末尾补零到 4 字节。
           - SE 11，disableBFWs = 1（表 7.7.11.1-2）：头 5 字节，每个 bundle 只有 contInd/beamId 2，末尾补零。
           - 一个 bundle 的 2·L·bfwIqWidth 不是 8 的倍数时，规范没有给出补位字段，本实现按字节补位（假设，报告中列出；
             K = 4 时总是整字节，不触发）。
"""

import zlib
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

UD_PARAM_BYTES = {0: 0, 1: 1, 2: 1, 3: 1, 4: 0, 5: 2, 6: 2, 7: 1, 8: 0}      # 表 8.3.3.15-1
BFW_PARAM_BYTES = {0: 0, 1: 1, 2: 1, 3: 1}                                   # 表 7.7.1.3-1（beamspace 需要 K，不支持）
SELECTIVE = (5, 6, 7, 8)
ETHERTYPE_ECPRI = 0xAEFE
ECPRI_HDR = 8
PREAMBLE_IFG = 20


class ProtocolError(ValueError):
    """按所选 profile 不合法的配置（应拒绝）。"""


@dataclass(frozen=True)
class Profile:
    name: str = 'P0'
    vlan: bool = True
    mtu: int = 1500                       # 以太网载荷（MAC client data）上限
    min_payload_literal: bool = False     # True：按图 5.1.1-1 字面，载荷 ≥ 46（带 VLAN 时最短帧 68）
    concat: bool = True                   # eCPRI 串接（同面、同时间组的消息）
    udcomplen: bool = False               # O-RU 是否声明 udCompLen（只对选择性发送方法生效）
    beam_contention_control: bool = False  # §12.4.3.2 的可选限制：同 startSymbolId 的后续消息须重发权值
    # 能力（M-plane endpoint-capacity-sharing-groups，按端点 = eAxC 计；项目内 M-plane PDF 只有 YANG 树，计数对象见 ledger3）
    max_sections_per_symbol: Optional[int] = None        # 覆盖该符号的 C-plane 段描述数
    max_sections_per_slot: Optional[int] = None          # 一个 slot 的 C-plane 段描述数
    max_uplane_hdr_per_symbol: Optional[int] = None      # 该符号的 U-plane 段头数（含应用层分片产生的段头）
    max_uplane_hdr_per_slot: Optional[int] = None
    max_hdr_per_umsg: Optional[int] = None               # 每条下行 U-plane 消息的段头数（§8.5.1.1）
    ecpri_version: int = 1

    @property
    def min_payload(self):
        if self.min_payload_literal:
            return 46
        return 42 if self.vlan else 46

    @property
    def eth_overhead(self):
        return 14 + (4 if self.vlan else 0) + 4


@dataclass(frozen=True)
class Comp:
    """udCompHdr / bfwCompHdr：方法码与位宽（1–16，16 编码为 0）。"""
    meth: int
    width: int

    def __post_init__(self):
        if not 1 <= self.width <= 16:
            raise ProtocolError(f'IQ 位宽 {self.width} 不在 1–16')

    @property
    def byte(self):
        return ((self.width % 16) << 4) | self.meth


class Bits:
    """MSB 先的位写入器；按条目记位数。"""

    def __init__(self):
        self.acc = 0
        self.n = 0
        self.items = {}

    def put(self, value, nbits, item):
        value = int(value)
        if nbits == 0:
            return
        if not 0 <= value < (1 << nbits):
            raise ProtocolError(f'{item} 的值 {value} 超出 {nbits} 位')
        self.acc = (self.acc << nbits) | value
        self.n += nbits
        self.items[item] = self.items.get(item, 0) + nbits

    def put_signed_array(self, values, nbits, item):
        v = np.asarray(values, np.int64).ravel()
        lim = 1 << (nbits - 1)
        if np.any(v < -lim) or np.any(v >= lim):
            raise ProtocolError(f'{item} 超出 {nbits} 位补码范围')
        u = v & ((1 << nbits) - 1)
        for x in u:                                    # 逐样点，长度 ≤ 几千
            self.acc = (self.acc << nbits) | int(x)
        self.n += nbits * len(u)
        self.items[item] = self.items.get(item, 0) + nbits * len(u)

    def pad(self, item, align=8):
        r = (-self.n) % align
        self.put(0, r, item)
        return r

    def to_bytes(self):
        if self.n % 8:
            raise ProtocolError('位流未对齐到字节')
        return self.acc.to_bytes(self.n // 8, 'big') if self.n else b''


# ---------------------------------------------------------------- U-plane

@dataclass
class USection:
    section_id: int
    start_prb: int
    num_prb: int
    comp: Comp
    iq: np.ndarray                    # [num_prb, 12, 2] 整数（I、Q）
    param: Optional[np.ndarray] = None  # [num_prb] udCompParam 中的方法参数（BFP 指数、sblockScaler、μ 律字节）
    mask: Optional[np.ndarray] = None   # [num_prb, 12] bool，选择性发送时 True = 发送
    rb: int = 0
    sym_inc: int = 0


@dataclass
class UMessage:
    eaxc: int
    slot: int
    symbol: int
    sections: List[USection]
    static: bool = False
    frame: int = 0
    subframe: int = 0
    filter_index: int = 0
    payload_version: int = 1
    data_direction: int = 1


def _mask12(row):
    """RE 发送掩码 → 12 位整数：最高位为第 12 个（最高频）RE（§8.3.3.18）。"""
    return int(sum(int(bool(b)) << k for k, b in enumerate(row)))


def encode_usection(s: USection, static: bool, profile: Profile, bits: Bits):
    m, w = s.comp.meth, s.comp.width
    if m not in UD_PARAM_BYTES:
        raise ProtocolError(f'udCompMeth {m} 未定义')
    if s.rb:
        raise ProtocolError('rb = 1（隔 PRB）未实现：主 profile 锁定 rb = 0（§8.3.3.20–21 的单掩码规则未建模）')
    if not 1 <= s.num_prb <= 255:
        raise ProtocolError(f'numPrbu = {s.num_prb}：本实现不使用 0（全带宽）编码')
    if s.start_prb + s.num_prb > 1024:
        raise ProtocolError('startPrbu 超出 10 位')
    if m in SELECTIVE and s.mask is None:
        raise ProtocolError('选择性发送缺少 RE 掩码')
    if m not in SELECTIVE and s.mask is not None and not np.all(s.mask):
        raise ProtocolError('非选择性发送方法不能省略 RE')
    bits.put(s.section_id, 12, 'u_sec_hdr')
    bits.put(s.rb, 1, 'u_sec_hdr')
    bits.put(s.sym_inc, 1, 'u_sec_hdr')
    bits.put(s.start_prb, 10, 'u_sec_hdr')
    bits.put(s.num_prb, 8, 'u_sec_hdr')
    if not static:
        bits.put(s.comp.byte, 8, 'u_comp_hdr')
        bits.put(0, 8, 'u_comp_hdr')
    mask = np.ones((s.num_prb, 12), bool) if s.mask is None else np.asarray(s.mask, bool)
    sent = mask.sum(1)
    if m in SELECTIVE and profile.udcomplen:
        # udCompLen：本段 PRB 字段总字节数（含逐 PRB 补位），§8.3.3.19
        per = [UD_PARAM_BYTES[m] + (2 * int(k) * w + 7) // 8 for k in sent] if m != 8 else None
        total = sum(per) if m != 8 else (2 * int(sent.sum()) * w + 7) // 8
        bits.put(total, 16, 'u_comp_len')
    if m in (7, 8):
        ev, od = mask[0::2], mask[1::2]
        if (len(ev) and not np.all(ev == ev[0])) or (len(od) and not np.all(od == od[0])):
            raise ProtocolError('段头掩码方法要求偶数/奇数 PRB 各用同一掩码（§8.3.3.20–21）')
        bits.put(0, 4, 'u_res_mask')
        bits.put(_mask12(ev[0]), 12, 'u_res_mask')
        bits.put(0, 4, 'u_res_mask')
        bits.put(_mask12(od[0]) if len(od) else 0, 12, 'u_res_mask')
    for p in range(s.num_prb):
        if m in (1, 2, 3, 7):
            bits.put(int(s.param[p]) & 0xFF if m != 1 and m != 7 else int(s.param[p]) & 0x0F, 8, 'u_comp_param')
        elif m == 5:
            mk = _mask12(mask[p])
            bits.put(mk >> 8, 4, 'u_comp_param')
            bits.put(int(s.param[p]) & 0x0F, 4, 'u_comp_param')
            bits.put(mk & 0xFF, 8, 'u_comp_param')
        elif m == 6:
            mk = _mask12(mask[p])
            bits.put(mk >> 8, 4, 'u_comp_param')
            bits.put(0, 4, 'u_comp_param')
            bits.put(mk & 0xFF, 8, 'u_comp_param')
        iq = np.asarray(s.iq[p])[mask[p]]
        bits.put_signed_array(iq.reshape(-1), w, 'u_iq')
        if m != 8:
            bits.pad('u_bit_pad')
    if m == 8:
        bits.pad('u_bit_pad')


def encode_umessage(msg: UMessage, profile: Profile):
    b = Bits()
    b.put(msg.data_direction, 1, 'u_app_hdr')
    b.put(msg.payload_version, 3, 'u_app_hdr')
    b.put(msg.filter_index, 4, 'u_app_hdr')
    b.put(msg.frame, 8, 'u_app_hdr')
    b.put(msg.subframe, 4, 'u_app_hdr')
    b.put(msg.slot, 6, 'u_app_hdr')
    b.put(msg.symbol, 6, 'u_app_hdr')
    for s in msg.sections:
        encode_usection(s, msg.static, profile, b)
    return b.to_bytes(), b.items


def usection_bytes(s: USection, static: bool, profile: Profile):
    """一个 U-plane 段的字节数（与 encode_usection 同口径，用于分片）。"""
    m, w = s.comp.meth, s.comp.width
    mask = np.ones((s.num_prb, 12), bool) if s.mask is None else np.asarray(s.mask, bool)
    sent = mask.sum(1)
    n = 4 + (0 if static else 2)
    if m in SELECTIVE and profile.udcomplen:
        n += 2
    if m in (7, 8):
        n += 4
    if m == 8:
        return n + (2 * int(sent.sum()) * w + 7) // 8
    return n + sum(UD_PARAM_BYTES[m] + (2 * int(k) * w + 7) // 8 for k in sent)


# ---------------------------------------------------------------- C-plane

@dataclass
class SE4:
    csf: int
    scaler: int                        # 15 位 modCompScaler


@dataclass
class SE5:
    sets: list                         # [(mcScaleReMask 12b, csf 1b, mcScaleOffset 15b)]


@dataclass
class SE6:
    repetition: int
    rbg_size: int                      # rbgSize 字段码（表 7.7.6.2-1）
    rbg_mask: int                      # 28 位
    priority: int
    symbol_mask: int                   # 14 位


@dataclass
class SE11:
    disable: bool
    num_bund_prb: int
    comp: Optional[Comp]
    bundles: list                      # [dict(beam_id, param, w=[L, 2] 整数 或 None, cont=0)]
    rad: int = 1
    bundle_offset: int = 0


@dataclass
class CSection:
    section_id: int
    start_prb: int
    num_prb: int
    num_symbol: int
    exts: list = field(default_factory=list)
    re_mask: int = 0xFFF
    sym_inc: int = 0
    beam_id: int = 0
    rb: int = 0


@dataclass
class CMessage:
    eaxc: int
    slot: int
    start_symbol: int
    sections: List[CSection]
    frame: int = 0
    subframe: int = 0
    filter_index: int = 0
    payload_version: int = 1
    data_direction: int = 1
    ud_comp_hdr: int = 0


def _encode_ext(e, last, bits: Bits):
    ef = 0 if last else 1
    start = bits.n
    if isinstance(e, SE4):
        bits.put(ef, 1, 'se4')
        bits.put(4, 7, 'se4')
        bits.put(1, 8, 'se4')
        bits.put(e.csf, 1, 'se4')
        bits.put(e.scaler, 15, 'se4')
    elif isinstance(e, SE5):
        n_words = -(-(16 + 28 * len(e.sets)) // 32)
        bits.put(ef, 1, 'se5')
        bits.put(5, 7, 'se5')
        bits.put(n_words, 8, 'se5')
        for mk, csf, off in e.sets:
            bits.put(mk, 12, 'se5')
            bits.put(csf, 1, 'se5')
            bits.put(off, 15, 'se5')
        bits.put(0, n_words * 32 - (bits.n - start), 'se5')
    elif isinstance(e, SE6):
        bits.put(ef, 1, 'se6')
        bits.put(6, 7, 'se6')
        bits.put(2, 8, 'se6')
        bits.put(e.repetition, 1, 'se6')
        bits.put(e.rbg_size, 3, 'se6')
        bits.put(e.rbg_mask, 28, 'se6')
        bits.put(e.priority, 2, 'se6')
        bits.put(e.symbol_mask, 14, 'se6')
    elif isinstance(e, SE11):
        sub = Bits()
        sub.put(e.disable, 1, 'se11_hdr')
        sub.put(e.rad, 1, 'se11_hdr')
        sub.put(e.bundle_offset, 6, 'se11_hdr')
        sub.put(e.num_bund_prb, 8, 'se11_hdr')
        if not e.disable:
            if e.comp.meth not in BFW_PARAM_BYTES:
                raise ProtocolError(f'bfwCompMeth {e.comp.meth} 不支持（beamspace 需要 O-RU 天线模型 K）')
            sub.put(e.comp.byte, 8, 'se11_hdr')
        for bd in e.bundles:
            if not e.disable:
                pb = BFW_PARAM_BYTES[e.comp.meth]
                if pb:
                    val = int(bd['param']) & (0x0F if e.comp.meth == 1 else 0xFF)
                    sub.put(val, 8, 'se11_param')
            sub.put(bd.get('cont', 0), 1, 'se11_beam')
            sub.put(bd['beam_id'], 15, 'se11_beam')
            if not e.disable:
                sub.put_signed_array(np.asarray(bd['w']).reshape(-1), e.comp.width, 'se11_bfw')
                sub.pad('se11_bfw_pad')
        # 扩展公共头（ef/extType 1 + extLen 2）+ 内容 + 末尾补零到 4 字节
        body_bits = sub.n
        total = 24 + body_bits
        n_words = -(-total // 32)
        bits.put(ef, 1, 'se11_hdr')
        bits.put(11, 7, 'se11_hdr')
        bits.put(n_words, 16, 'se11_hdr')
        bits.acc = (bits.acc << sub.n) | sub.acc
        bits.n += sub.n
        for k, v in sub.items.items():
            bits.items[k] = bits.items.get(k, 0) + v
        bits.put(0, n_words * 32 - total, 'se11_pad')
    else:
        raise ProtocolError(f'未知扩展 {type(e).__name__}')


def encode_cmessage(msg: CMessage, profile: Profile):
    b = Bits()
    if len(msg.sections) > 255:
        raise ProtocolError('numberOfSections 超出 8 位')
    b.put(msg.data_direction, 1, 'c_app_hdr')
    b.put(msg.payload_version, 3, 'c_app_hdr')
    b.put(msg.filter_index, 4, 'c_app_hdr')
    b.put(msg.frame, 8, 'c_app_hdr')
    b.put(msg.subframe, 4, 'c_app_hdr')
    b.put(msg.slot, 6, 'c_app_hdr')
    b.put(msg.start_symbol, 6, 'c_app_hdr')
    b.put(len(msg.sections), 8, 'c_app_hdr')
    b.put(1, 8, 'c_app_hdr')                              # sectionType = 1
    b.put(msg.ud_comp_hdr, 8, 'c_app_hdr')
    b.put(0, 8, 'c_app_hdr')
    for s in msg.sections:
        if s.rb:
            raise ProtocolError('rb = 1（隔 PRB）未实现：主 profile 锁定 rb = 0')
        if not 1 <= s.num_prb <= 255:
            raise ProtocolError('numPrbc 须为 1–255（本实现不用 0）')
        if not 1 <= s.num_symbol <= 14:
            raise ProtocolError('numSymbol 须为 1–14')
        b.put(s.section_id, 12, 'c_sec')
        b.put(s.rb, 1, 'c_sec')
        b.put(s.sym_inc, 1, 'c_sec')
        b.put(s.start_prb, 10, 'c_sec')
        b.put(s.num_prb, 8, 'c_sec')
        b.put(s.re_mask, 12, 'c_sec')
        b.put(s.num_symbol, 4, 'c_sec')
        b.put(1 if s.exts else 0, 1, 'c_sec')
        b.put(s.beam_id, 15, 'c_sec')
        for i, e in enumerate(s.exts):
            _encode_ext(e, i == len(s.exts) - 1, b)
    return b.to_bytes(), b.items


# ---------------------------------------------------------------- eCPRI 与以太网

@dataclass
class Msg:
    plane: str                 # 'U' 或 'C'
    eaxc: int
    seq: int
    app: Optional[bytes]       # 只算长度时为 None，长度见 app_size
    items: dict                # 位数
    group: tuple               # 串接分组（同面、同时间窗口）
    meta: dict = field(default_factory=dict)
    app_size: Optional[int] = None

    @property
    def msg_type(self):
        return 0 if self.plane == 'U' else 2

    @property
    def size(self):
        return ECPRI_HDR + (len(self.app) if self.app is not None else self.app_size)


def ecpri_header(m: Msg, concat_bit, profile: Profile):
    b = Bits()
    b.put(profile.ecpri_version, 4, 'ecpri_hdr')
    b.put(0, 3, 'ecpri_hdr')
    b.put(concat_bit, 1, 'ecpri_hdr')
    b.put(m.msg_type, 8, 'ecpri_hdr')
    b.put(4 + len(m.app), 16, 'ecpri_hdr')
    b.put(m.eaxc, 16, 'ecpri_hdr')
    b.put(m.seq % 256, 8, 'ecpri_hdr')
    b.put(1, 1, 'ecpri_hdr')                              # E = 1（应用层分片）
    b.put(0, 7, 'ecpri_hdr')
    return b.to_bytes()


def plan_packs(msgs: List[Msg], profile: Profile):
    """串接装帧的分组与贪心装入（pack_frames 与 pack_sizes 共用）：返回 [(分组键, [消息])]。"""
    groups = {}
    for m in msgs:
        if m.size > profile.mtu:
            raise ProtocolError(f'单条 eCPRI 消息 {m.size} 字节超过 MTU {profile.mtu}')
        groups.setdefault(m.group, []).append(m)
    out = []
    for key, gm in groups.items():
        cur, length = [], 0
        for m in gm:
            if cur and profile.concat:
                pad = (-length) % 4
                if length + pad + m.size <= profile.mtu:
                    cur.append(m)
                    length += pad + m.size
                    continue
            if cur:
                out.append((key, cur))
            cur, length = [m], m.size
        if cur:
            out.append((key, cur))
    return out


def pack_frames(msgs: List[Msg], profile: Profile):
    """按 profile 把 eCPRI 消息装入以太网帧。返回 [dict(bytes, record)]，record 含逐条目字节数。"""
    return [_frame(pk, key, profile) for key, pk in plan_packs(msgs, profile)]


def pack_sizes(msgs: List[Msg], profile: Profile):
    """只算长度的装帧（与 pack_frames 同一分组与填充规则）：返回 [dict(record)]，record 含帧字节与消息数。"""
    out = []
    for key, pk in plan_packs(msgs, profile):
        n = 0
        for i, m in enumerate(pk):
            if i:
                n += (-n) % 4
            n += m.size
        payload = max(n, profile.min_payload)
        fb = payload + profile.eth_overhead
        out.append(dict(record=dict(plane=pk[0].plane, group=list(key), n_msgs=len(pk), frame_bytes=fb,
                                    wire_bytes=fb + PREAMBLE_IFG, payload_bytes=payload, items={})))
    return out


def _frame(pk, key, profile: Profile):
    payload = bytearray()
    items = {'ecpri_hdr': 0, 'concat_pad': 0}
    for i, m in enumerate(pk):
        if i:
            pad = (-len(payload)) % 4
            payload += bytes(pad)
            items['concat_pad'] += pad
        payload += ecpri_header(m, 1 if i < len(pk) - 1 else 0, profile)
        payload += m.app
        items['ecpri_hdr'] += ECPRI_HDR
        for k, v in m.items.items():
            items[k] = items.get(k, 0) + v / 8
    eth_pad = max(0, profile.min_payload - len(payload))
    payload += bytes(eth_pad)
    hdr = bytes.fromhex('02005e000001') + bytes.fromhex('02005e000002')
    if profile.vlan:
        hdr += (0x8100).to_bytes(2, 'big') + (0xE000).to_bytes(2, 'big')   # PCP 7, VLAN 0
    hdr += ETHERTYPE_ECPRI.to_bytes(2, 'big')
    body = hdr + bytes(payload)
    fcs = zlib.crc32(body).to_bytes(4, 'little')
    data = body + fcs
    items.update(eth_hdr=14, vlan=4 if profile.vlan else 0, fcs=4, eth_pad=eth_pad)
    rec = dict(plane=pk[0].plane, group=list(key), n_msgs=len(pk), frame_bytes=len(data),
               wire_bytes=len(data) + PREAMBLE_IFG, payload_bytes=len(payload),
               eaxc=sorted({m.eaxc for m in pk}), items=items, msgs=[dict(m.meta, eaxc=m.eaxc, seq=m.seq) for m in pk])
    return dict(bytes=data, record=rec)
