"""M4 完整帧账单 K(a, f)（P0 profile，M3 已验收的 ledger3/fast3 路径）。

每个 O-RU 的帧独立成账，所以 K(a, f) = Σ_r K_r(图样_r(a), f)：
- 7-1（Cat A 代理）：每根激活天线一个 eAxC，只发其激活 PRG 的 PRB；RU r 的账单只取决于 RU 内 4 根天线各自的 PRG 归属
  （无 / 仅 g0 / 仅 g1 / 两者），编码为 Σ_k p_k·4^k ∈ [0, 255]（lib4.ru_code71）。
- 7-2x（Cat B）：活跃 RU 的 U 个层 eAxC，只发该 RU 有激活天线的 PRG；SE 11 按固定 profile 的全部 K 个 TRX 计权值，
  所以账单只取决于 RU 在两个 PRG 是否活跃（lib4.ru_code72 ∈ [0, 3]）。
图样表用 exp3.Ledger 的快路径（fast3）在 RU 0 上计算一次（eAxC 编号不影响长度；验收中以整状态、真实 RU 编号的完整序列化
账本逐组合核对，差须为 0）。
"""

import numpy as np

import common4 as cm  # noqa: F401
import env2
import exp3 as E
import exp50 as X
import ledger3 as L
import lib4 as Lb
import score4 as S

M, K, U, B, PRG = Lb.M, Lb.K, Lb.U, Lb.B, Lb.PRG
CATS = dict(
    iq_payload=('u_iq', 'u_comp_param', 'u_bit_pad'),
    u_headers=('u_app_hdr', 'u_sec_hdr', 'u_comp_hdr', 'u_comp_len', 'u_res_mask'),
    weights=('se11_bfw', 'se11_param', 'se11_bfw_pad'),
    c_control=('c_app_hdr', 'c_sec', 'se11_hdr', 'se11_beam', 'se11_pad'),
    transport=('ecpri_hdr', 'concat_pad', 'eth_hdr', 'vlan', 'fcs', 'eth_pad'))


class PatState:
    """Ledger.streams 所需的最小状态接口（掩码、带宽、PRG、调制阶数、时隙模板）。"""

    def __init__(self, masks, qm=6):
        self.masks = [np.asarray(m, bool) for m in masks]
        self.B, self.prg, self.n_prg, self.qm = B, PRG, B // PRG, qm
        self.tmpl = L.SlotTemplate()
        self.groups = env2.prgs(B, PRG)
        self.data_syms = [s for s in self.tmpl.pdsch if s not in self.tmpl.dmrs]

    def prg_of(self, b):
        return b // self.prg

    def act_ant(self, g):
        return np.flatnonzero(self.masks[g])

    def act_ru(self, g):
        return [r for r in range(M // K) if self.masks[g][r * K:(r + 1) * K].any()]


def pattern_masks(split, code, r=0):
    m0, m1 = np.zeros(M, bool), np.zeros(M, bool)
    if split == '7-1':
        for k in range(K):
            p = (code >> (2 * k)) & 3
            m0[r * K + k], m1[r * K + k] = bool(p & 1), bool(p & 2)
    else:
        m0[r * K:(r + 1) * K] = bool(code & 1)
        m1[r * K:(r + 1) * K] = bool(code & 2)
    return m0, m1


def pattern_table(split):
    """[n_code, F] 的 RU 帧字节（code 0 = 该 RU 无 eAxC，0 字节）。"""
    n_code = 256 if split == '7-1' else 4
    fam = S.FAM[split]
    tab = np.zeros((n_code, len(fam)), np.int64)
    for code in range(1, n_code):
        ps = PatState(pattern_masks(split, code))
        led = E.Ledger(ps, split, E.P0)
        for fi, f in enumerate(fam):
            qmap, wmap = S.qw(split, f)
            tab[code, fi] = led.ru_bytes(0, qmap, wmap)[0]
    return tab


def state_bills(lib, split, tab):
    """K [L0, L1, F]：库内全部激活对、全部统一配置的完整帧字节。"""
    m0, m1 = lib[0]['masks'][:, None, :], lib[1]['masks'][None, :, :]
    code_fn = Lb.ru_code71 if split == '7-1' else Lb.ru_code72
    Kb = 0
    for r in range(M // K):
        code = code_fn(np.broadcast_to(m0, (m0.shape[0], m1.shape[1], M)),
                       np.broadcast_to(m1, (m0.shape[0], m1.shape[1], M)), r)
        Kb = Kb + tab[code]
    return Kb


def serialized_bytes(st, split, f, parse=False):
    """整状态完整序列化账本（ledger3.build_slot，非快路径，零净荷），可选逐帧 parse3 反解析位数。返回 (字节, 逐帧位差最大值)。"""
    import parse3 as Q
    qmap, wmap = S.qw(split, f)
    led = E.Ledger(st, split, E.P0)
    tot, worst = 0, 0.0
    for r in range(M // K):
        sts = X.plain_streams(led, r, qmap, wmap)
        if not sts:
            continue
        res = L.build_slot(sts, B, PRG, st.tmpl, E.P0, split)
        tot += res.totals['frame_bytes']
        if parse:
            cfg = dict(vlan=E.P0.vlan, static_comp=None, udcomplen=E.P0.udcomplen, n_trx=K, min_payload=E.P0.min_payload)
            for fr in res.frames:
                cnt, _ = Q.parse_frame(fr['bytes'], cfg)
                worst = max(worst, abs(sum(cnt.values()) - 8 * fr['record']['frame_bytes']))
    return int(tot), worst


def composition(st, split, qmap, wmap):
    """完整账本分项（MAC 帧字节）：IQ 净荷、U-plane 头、权值、C-plane 控制、传输。
    用完整序列化（零净荷；固定位宽格式的字节数与净荷取值无关），size_only 路径不记分项。"""
    led = E.Ledger(st, split, E.P0)
    items, tot = {}, 0
    for r in range(M // K):
        sts = X.plain_streams(led, r, qmap, wmap)
        if not sts:
            continue
        res = L.build_slot(sts, B, PRG, st.tmpl, E.P0, split)
        tot += res.totals['frame_bytes']
        for k, v in res.by_item.items():
            items[k] = items.get(k, 0) + v
    cat = {c: float(sum(items.get(k, 0) for k in ks)) for c, ks in CATS.items()}
    other = float(sum(items.values()) - sum(cat.values()))
    cat['c_control'] += other                     # 其余段扩展（SE 4/5）计入 C-plane 控制，与 m3/bytes3 相同
    cat['se45_ext'] = other
    cat['total'] = float(tot)
    return cat
