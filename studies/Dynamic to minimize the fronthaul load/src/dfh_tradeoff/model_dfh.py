"""DFH-20261202-02 模型层：格式与裕度、按 RU 数动态生成的 D05 与激活库、局部真实打分、逐 RU 完整 P0 账单、序列化核对、盲评。

模型口径（plan.md DFH-20261202-02，沿用 WS-01）：
- 场景：env2 的 M = 32（8 RU × K = 4，n_col = 8，4 行），U = 4，B = 50，PRG = 2，64QAM，完美 CSI，噪声 −90/−70/−50 dBm。
- 激活：整 RU（活跃 RU-PRG 开该 RU 的全部 4 根天线）；每个 PRG 一个 RU 子集 s ∈ {1, …, 2^N − 1}（位 r = RU r）。
- D05：每个 PRG 在全部 2^N − 1 个整 RU 子集上取 ZF 的理想估计值最大者，跨 PRG 求和；MRT 同法（须每个 PRG 都有覆盖全部 UE 的
  合法子集）；T = 0.98·max(ZF, 合法 MRT)/B。整 RU ZF 的理想上限 Σ_g max_s v̂_g(s)/B 低于 T 的状态不进入 BFP9 扫描，但计入分母。
- 激活库：每个 PRG 按 RU 数 n = 1…N 保留理想 ZF 值最大的子集（并列取整数最小者），见 setup()['lib']。
- 局部打分：m4/score4.local71 / local72（WS-01 同一路径：冻结功率样本 16 slot、功率限值 1 − k·m_q、选码样本 1 slot 的真实重构 SE）；
  同一 PRG 两个 PRB 格式不同时用本文件的 local71_mixed / local72_mixed（逐 PRB 格式，其余步骤相同；统一格式时与 score4 逐位相同，验收核对）。
- 账单：exp3.Ledger 的 fast3 快路径，逐 RU 按（激活图样，所载 PRB 的格式序列）缓存；frame_bytes 为 MAC 帧字节，
  wire_bytes = frame_bytes + 20·帧数（前导码 8 + IFG 12）。关键解用 ledger3.build_slot 完整序列化、parse3 逐帧反解析核对。
- Cat A = 7-1 分支（DU 预编码的天线 IQ，ST 1，无权值）；Cat B = 7-2x 分支（层 IQ + SE 11 fx16 权值，整包 4 个 TRX）。
"""

import json
import math

import numpy as np

import common_dfh as cd
import cand3 as C
import exp3 as E
import ledger3 as L
import parse3 as Q
import score4 as S
import env2
import zf2

K, U, PRG = 4, 4, 2
B50 = 50
KAPPA = 0.98
TOL = 1e-9
NEG = -np.inf
FX16, MOD, BFP9 = ('fx', 16), ('mod', 0), ('bfp', 9)
W72 = ('fx', 16)
FAMS = ('bfp', 'bs', 'mu')
WIDTHS = tuple(range(9, 2, -1))            # 9 … 3 bit/I 或 Q
SPLITS = ('7-1', '7-2x')
K_POWER = 3.0
PREAMBLE_IFG = 20


# ---------------------------------------------------------------- 格式

def fam_formats(split, fam):
    """一个 codec 族在本切分可用的格式：族内 9→3 bit；bfp 族另带 fx16（不压缩参照），Cat B 另带调制压缩 mod。"""
    out = [(fam, w) for w in WIDTHS]
    if fam == 'bfp':
        out = [FX16] + out + ([MOD] if split == '7-2x' else [])
    return out


def all_formats(split):
    return [q for f in FAMS for q in fam_formats(split, f)]


def name(q):
    return 'mod' if q[0] == 'mod' else f'{q[0]}{q[1]}'


def parse_name(s):
    if s == 'mod':
        return MOD
    for f in ('bfp', 'bs', 'mu', 'fx'):
        if s.startswith(f):
            return (f, int(s[len(f):]))
    raise ValueError(s)


# ---------------------------------------------------------------- 裕度（先导：历史值作工程启动值，逐配置披露来源）

V1R = cd.GC_RESULTS / 'm3_val1r_20261129' / 'calibration.json'
PCAL = cd.GC_RESULTS / 'ws_pcal_20261201' / 'pcal_ws.json'
WSCAL = cd.GC_RESULTS / 'ws_cal_20261201' / 'cal_ws.json'


def margin_table():
    """功率 m_q（限值 1 − k·m_q，k = 3）与 SE 相对裕度 δ（要求选码样本 SE ≥ T·(1 + δ)）。
    来源优先级：m_q 为 M3-V1r（4 PRB 校准）→ WS-P（WS-01 缺失配置）；δ 为 WS-01 校准（4 RU、50 PRB）。
    缺失配置的回退规则（先导工程值，正式阶段须 8 RU 重新校准）：
      m_q 7-1 的 bs/mu w：m(bfp w) × max(1, max_{w'∈{5,7,9}} m(族 w')/m(bfp w'))；
      m_q 7-2x 的 bs/mu w：max(m_7-2x(bfp w), m_7-1(同格式))；
      δ 的 bs/mu w：max(δ(bfp w), δ(bfp w−1))（同切分）。"""
    v1r = json.loads(V1R.read_text())['margins']
    pcal = json.loads(PCAL.read_text())['m_q']
    cal = json.loads(WSCAL.read_text())['delta']
    m_q = {s: {} for s in SPLITS}
    src_m = {s: {} for s in SPLITS}
    dl = {s: {} for s in SPLITS}
    src_d = {s: {} for s in SPLITS}

    def base(split, q):
        if str(q) in v1r[split]:
            return float(v1r[split][str(q)]), 'm3_val1r'
        if name(q) in pcal[split]:
            return float(pcal[split][name(q)]), 'ws_pcal'
        return None, None
    for split in SPLITS:                                     # 7-1 在前（7-2x 的回退用到 7-1 的值）
        for q in all_formats(split):
            m, s = base(split, q)
            if m is None:
                fam, w = q
                if split == '7-1':
                    rho = max(1.0, max(float(v1r['7-1'][str((fam, x))]) / float(v1r['7-1'][str(('bfp', x))])
                                       for x in (5, 7, 9)))
                    mb = base('7-1', ('bfp', w))[0]
                    m, s = rho * mb, f'fallback m(bfp{w})*{rho:.4f}'
                else:
                    mb = base('7-2x', ('bfp', w))[0]
                    m71 = m_q['7-1'][str(q)]
                    m, s = max(mb, m71), f'fallback max(m72(bfp{w}), m71({name(q)}))'
            m_q[split][str(q)] = float(m)
            src_m[split][name(q)] = s
            if name(q) in cal[split]:
                d, sd = float(cal[split][name(q)]), 'ws_cal'
            else:
                w = q[1]
                d = max(float(cal[split][f'bfp{w}']), float(cal[split][f'bfp{w - 1}']))
                sd = f'fallback max(d(bfp{w}), d(bfp{w - 1}))'
            dl[split][name(q)] = d
            src_d[split][name(q)] = sd
    mg = {s: {k: K_POWER * v for k, v in m_q[s].items()} for s in SPLITS}
    return dict(m_q=m_q, mg=mg, delta=dl, src_m=src_m, src_delta=src_d, k=K_POWER,
                files={str(p.relative_to(cd.REPO_DIR)): cd.sha256_file(p) for p in (V1R, PCAL, WSCAL)})


def delta_of(mt, split, qs):
    """一组格式（qmap 中用到的）的 SE 裕度：取最大者（与 exp3.Score.dse 同一口径）。"""
    return max(mt['delta'][split][name(q)] for q in set(qs))


# ---------------------------------------------------------------- 状态、D05、激活库

def popcount(x):
    return bin(int(x)).count('1')


def sub_masks(N):
    subs = np.arange(1, 1 << N)
    m = ((subs[:, None] >> (np.arange(N * K) // K)[None]) & 1).astype(bool)
    return subs, m


def mask_of(s, N):
    return np.repeat(((int(s) >> np.arange(N)) & 1).astype(bool), K)


def setup(d, noise, M=32, B=B50, kappa=KAPPA):
    """→ dict：信道、D05（T、主导参考、整 RU ZF 理想上限）、理想值表 vz [G, 2^N − 1]、MRT 值表、每 PRG 按 RU 数的最佳子集库。"""
    assert C.M == M, f'进程维度 {C.M} 与请求 {M} 不符（先调用 common_dfh.set_dims）'
    N = M // K
    D = env2.drop(d, M, K, U, B, 0.0)
    groups = env2.prgs(B, PRG)
    s2 = env2.noise_mw(noise)
    subs, masks = sub_masks(N)
    G = len(groups)
    vz = np.full((G, len(subs)), NEG)
    vm = np.full((G, len(subs)), NEG)
    mrt_ok = []
    for gi, g in enumerate(groups):
        e, _, _, _ = zf2.eval_masks(D['Hh'][g], D['H'][g], masks, env2.P_MAX, [s2], 'zf', K)
        vz[gi] = e[0]
        em, _, okm, _ = zf2.eval_masks(D['Hh'][g], D['H'][g], masks, env2.P_MAX, [s2], 'mrt', K)
        vm[gi] = em[0]
        mrt_ok.append(bool(np.any(okm)))
    ref_zf = float(np.sum(vz.max(1)))
    mrt_legal = all(mrt_ok)
    ref_mrt = float(np.sum(vm.max(1))) if mrt_legal else None
    F_ref = 'mrt' if (mrt_legal and ref_mrt > ref_zf) else 'zf'
    T = kappa * (ref_mrt if F_ref == 'mrt' else ref_zf) / B
    pop = np.array([popcount(s) for s in subs])
    lib = np.full((G, N + 1), -1, np.int64)                   # 子集整数（-1 = 该 RU 数无秩足子集）
    for gi in range(G):
        for n in range(1, N + 1):
            idx = np.flatnonzero(pop == n)
            vals = vz[gi, idx]
            if np.isfinite(vals).any():
                lib[gi, n] = int(subs[idx[int(np.argmax(vals))]])
    return dict(d=d, noise=noise, M=M, N=N, B=B, G=G, D=D, groups=groups, s2=s2, subs=subs, pop=pop, vz=vz, vm=vm,
                T=float(T), F_ref=F_ref, se_ref_zf=ref_zf / B, se_ref_mrt=None if ref_mrt is None else ref_mrt / B,
                mrt_legal=mrt_legal, zf_ub=ref_zf / B, zf_reaches=bool(ref_zf / B >= T - TOL), lib=lib, kappa=kappa)


def vz_of(su, g, s):
    return float(su['vz'][g, int(s) - 1])


def supersets(su, g, base):
    """PRG g 上包含 base 的子集，按新增 RU 数 e = 0…N − |base| 各保留理想值最大者（并列取整数最小者）。→ [(e, s)]。"""
    N = su['N']
    out = []
    free = [r for r in range(N) if not (int(base) >> r) & 1]
    n0 = popcount(base)
    for e in range(0, len(free) + 1):
        best, bs = NEG, None
        for i in range(1 << N):
            s = int(i)
            if s & int(base) != int(base) or popcount(s) != n0 + e:
                continue
            v = vz_of(su, g, s)
            if v > best or (v == best and bs is not None and s < bs):
                best, bs = v, s
        if bs is not None and np.isfinite(best):
            out.append((e, bs))
    return out


# ---------------------------------------------------------------- 局部打分

def local71_mixed(sc, g, qs):
    """score4.local71 的逐 PRB 格式版本（qs：PRG g 内各 PRB 的格式）：功率比逐 PRB 用各自格式编码，PRG 共用一个 c。"""
    st = sc.st
    grp = st.groups[g]
    qs = list(qs)
    lim = sc.lim(qs)
    R1 = {}
    for b, q in zip(grp, qs):
        key = ('r1b', b, str(q))
        if key not in sc.r1:
            sc.r1[key] = C.power71_full(st, q, [1.0] * st.n_prg, prbs=[b])[0]
        R1[b] = sc.r1[key]
    act = st.act_ant(g)
    r1 = max(float(R1[b][b, j]) for b in grp for j in act)
    c = 1.0 if r1 <= lim else math.sqrt(lim / r1) * (1 - 1e-6)
    for it in range(8):
        if c == 1.0:
            r = max(float(R1[b][b].max()) for b in grp)
        else:
            cc = [1.0] * st.n_prg
            cc[g] = c
            r = max(float(C.power71_full(st, q, cc, prbs=[b])[0][b].max()) for b, q in zip(grp, qs))
        if r <= lim or it == 7:
            break
        c = c * math.sqrt(lim / r) * (1 - 1e-6 * 4 ** it)
    v = 0.0
    for b, q in zip(grp, qs):
        xh, _, _ = sc.recon71(b, q, c)
        v += C.se_prb(st, b, C.data_cols(st, xh), sc.Sdata(b))
    return c, bool(r <= lim), r, v


def local72_mixed(sc, g, qs, w):
    """score4.local72 的逐 PRB 格式版本。"""
    st = sc.st
    grp = st.groups[g]
    qs = list(qs)
    c, Wh, r, _ = sc.scale72(g, qs, w)
    lim = sc.lim(qs)
    for it in range(8):
        Wh, _ = sc.weights(g, w, c)
        r = sc.ratio_prg72(g, qs, Wh)
        if r <= lim or it == 7:
            break
        c = c * math.sqrt(lim / r) * (1 - 1e-6 * 4 ** it)
    v = 0.0
    for b, q in zip(grp, qs):
        xh = np.einsum('ju,usk->sjk', Wh, sc.sh(q)[:, :, 12 * b:12 * b + 12])
        v += C.se_prb(st, b, C.data_cols(st, xh), sc.Sdata(b))
    return c, bool(r <= lim), r, v


class Views:
    """一个状态的共享符号样本（选码 'sel'、复核 'chk'、功率 'pow'、独立 'ind'）与按 RU 子集缓存的打分视图。
    视图 (split, s) 为“全部 PRG 同一子集 s”的 exp3.Score；PRG g 的局部项只取决于该 PRG 的掩码（WS-01 已验证），
    所以任意逐 PRG 激活的 SE = Σ_g v_g/B、功率可行 = 各 PRG 均可行。7-2x 的层压缩偏差与重构层符号与掩码无关，跨视图共享。"""

    def __init__(self, su, mt):
        self.su, self.mt = su, mt
        self.grid = {}
        self.shared72 = dict(delta={}, shat={})
        self.sc = {}
        self.cache = {}
        self.n_local = 0

    def state(self, subs_by_prg):
        su = self.su
        st = C.State(su['d'], su['noise'], [mask_of(s, su['N']) for s in subs_by_prg], su['T'], B=su['B'], prg=PRG,
                     D=su['D'])
        st.grid = self.grid
        return st

    def score_for(self, split, subs_by_prg):
        sc = E.Score(self.state(subs_by_prg), split, self.mt['mg'][split], {})
        if split == '7-2x':
            sc.delta = self.shared72['delta']
            sc.shat = self.shared72['shat']
        return sc

    def score(self, split, s):
        k = (split, int(s))
        if k not in self.sc:
            self.sc[k] = self.score_for(split, [int(s)] * self.su['G'])
        return self.sc[k]

    def local(self, split, g, s, qs):
        """PRG g、子集 s、PRB 格式对 qs → (c, 功率可行, 冻结功率样本最大比, 选码样本 PRG 内 SE 之和)。"""
        qs = tuple(tuple(q) for q in qs)
        key = (split, int(g), int(s), qs)
        if key not in self.cache:
            sc = self.score(split, s)
            if qs[0] == qs[1]:
                res = S.local71(sc, g, qs[0]) if split == '7-1' else S.local72(sc, g, qs[0], W72)
            else:
                res = local71_mixed(sc, g, qs) if split == '7-1' else local72_mixed(sc, g, qs, W72)
            c, ok, r, v = res
            self.cache[key] = (float(c), bool(ok), float(r), float(v))
            self.n_local += 1
        return self.cache[key]

    def evaluate(self, split, subs_by_prg, qmap):
        """整状态（逐 PRG 激活 + 逐 PRB 格式）：局部项相加。→ dict(se, ok, c, r, v)。"""
        G = self.su['G']
        out = [self.local(split, g, subs_by_prg[g], (qmap[2 * g], qmap[2 * g + 1])) for g in range(G)]
        return dict(se=sum(x[3] for x in out) / self.su['B'], ok=all(x[1] for x in out), c=[x[0] for x in out],
                    r=[x[2] for x in out], v=[x[3] for x in out])

    def target(self, split, qmap):
        return self.su['T'] * (1 + delta_of(self.mt, split, qmap))

    def feasible(self, split, ev, qmap):
        return bool(ev['ok'] and ev['se'] >= self.target(split, qmap) - TOL)


# ---------------------------------------------------------------- 账单（fast3 快路径，逐 RU 缓存）

class PatState:
    """一个 RU 的图样状态：天线 0…K−1 按 pat（每 PRG 是否活跃）同开，供 exp3.Ledger 的 RU 0 计费。"""

    def __init__(self, pat, B):
        Mm = C.M
        self.masks = [np.r_[np.full(K, bool(p)), np.zeros(Mm - K, bool)] for p in pat]
        self.B, self.prg, self.n_prg, self.qm = B, PRG, len(pat), 6
        self.tmpl = L.SlotTemplate()
        self.groups = env2.prgs(B, PRG)
        self.data_syms = [s for s in self.tmpl.pdsch if s not in self.tmpl.dmrs]

    def prg_of(self, b):
        return b // self.prg

    def act_ant(self, g):
        return np.flatnonzero(self.masks[g])

    def act_ru(self, g):
        return [r for r in range(C.N_RU) if self.masks[g][r * K:(r + 1) * K].any()]


_BILL = {}


def ru_bill(split, pat, qt, B):
    """一个 RU：pat 为各 PRG 是否活跃，qt 为所载 PRB（升序）的格式序列。→ (frame_bytes, 帧数)。"""
    key = (split, pat, qt, B)
    if key not in _BILL:
        if not any(pat):
            _BILL[key] = (0, 0)
        else:
            ps = PatState(pat, B)
            carried = [b for b in range(B) if pat[b // PRG]]
            assert len(carried) == len(qt)
            qmap = [BFP9] * B
            for b, q in zip(carried, qt):
                qmap[b] = q
            wmap = None if split == '7-1' else [W72] * len(pat)
            fb, frames = E.Ledger(ps, split, E.P0).ru_bytes(0, qmap, wmap)
            _BILL[key] = (int(fb), len(frames))
    return _BILL[key]


def ru_pat(subs_by_prg, r):
    return tuple(int((int(s) >> r) & 1) for s in subs_by_prg)


def bill(split, subs_by_prg, qmap, B, N):
    """→ dict(frame, frames, wire, per_ru [(frame, frames, wire)], peak_wire)。"""
    per = []
    for r in range(N):
        pat = ru_pat(subs_by_prg, r)
        qt = tuple(tuple(qmap[b]) for b in range(B) if pat[b // PRG])
        f, n = ru_bill(split, pat, qt, B)
        per.append((f, n, f + PREAMBLE_IFG * n))
    fr = sum(x[0] for x in per)
    nf = sum(x[1] for x in per)
    return dict(frame=fr, frames=nf, wire=fr + PREAMBLE_IFG * nf, per_ru=per, peak_wire=max(x[2] for x in per))


def uniform(q, B):
    return [tuple(q)] * B


def wmap_of(split, G):
    return None if split == '7-1' else [W72] * G


# ---------------------------------------------------------------- 完整序列化、反解析与接收端核对

def serialize(sc, sol, enc):
    """用复核样本的真实编码整数构造完整 P0 帧（ledger3.build_slot），parse3 逐帧独立反解析，并核对：
    逐帧位数、U/C-plane 每个 (eAxC, 符号, PRB) 恰好一次（漏发、重复、意外额外位置分别计数）且 udCompHdr/参数/IQ 整数与编码器一致、
    DL C-plane udCompHdr = 0（CUS §7.5.2.10）、同一 C-plane 消息所引用 U-plane 段同一格式（§8.1.2）、
    7-2x 的 SE 11：bundle 不跨 PRG、beamId = 基址 + PRG、首次出现带权值、复用的 beamId 已定义、
    O-RU 按 beamId 查到的权值整数与编码器一致、已有 beamId 不被改值；disableBFWs 作用于整个 section，
    含新旧 bundle 的 section 会合法重发同值权值（只计次数与字节，不算错误）；另比较快路径与完整构造的帧字节与帧数。"""
    st, split = sc.st, sc.split
    prof = E.P0
    led = E.Ledger(st, split, prof)
    cfg = dict(vlan=prof.vlan, static_comp=None, udcomplen=prof.udcomplen, n_trx=K, min_payload=prof.min_payload)
    qmap, wmap = sol['qmap'], sol['wmap']
    chk = new_checks()
    per_ru = []
    for r in range(C.N_RU):
        bp = build_parse(sc, sol, enc, r, led=led, cfg=cfg)
        if bp is None:
            per_ru.append(None)
            continue
        res, msgs, bit_diff, n_eaxc = bp
        chk['bit_diff_max'] = max(chk['bit_diff_max'], bit_diff)
        chk['n_frames'] += len(res.frames)
        chk['n_msgs'] += len(msgs)
        _check_msgs(st, split, r, qmap, enc, msgs, chk)
        fb, frames = led.ru_bytes(r, qmap, wmap)
        chk['fast_frame_diff'] = max(chk['fast_frame_diff'], abs(int(fb) - int(res.totals['frame_bytes'])))
        chk['fast_frames_diff'] = max(chk['fast_frames_diff'], abs(len(frames) - int(res.totals['frames'])))
        per_ru.append(dict(r=r, n_eaxc=n_eaxc, totals=res.totals, by_plane=res.by_plane,
                           stats={k: v for k, v in res.stats.items() if k != 'capability'},
                           capability=res.stats.get('capability'), fast_frame_bytes=int(fb), fast_frames=len(frames)))
    tot = dict(frame=sum(x['totals']['frame_bytes'] for x in per_ru if x),
               wire=sum(x['totals']['wire_bytes'] for x in per_ru if x),
               frames=sum(x['totals']['frames'] for x in per_ru if x),
               c_frame=sum(x['by_plane'].get('C', {}).get('frame_bytes', 0) for x in per_ru if x),
               u_frame=sum(x['by_plane'].get('U', {}).get('frame_bytes', 0) for x in per_ru if x),
               c_wire=sum(x['by_plane'].get('C', {}).get('wire_bytes', 0) for x in per_ru if x),
               u_wire=sum(x['by_plane'].get('U', {}).get('wire_bytes', 0) for x in per_ru if x),
               peak_wire=max((x['totals']['wire_bytes'] for x in per_ru if x), default=0))
    bad = bad_of(chk)
    return dict(per_ru=per_ru, total=tot, checks=chk, ok=not bad, bad=bad)


INFO_CHECKS = ('n_frames', 'n_msgs', 'bfw_resent', 'bfw_resent_bundles_bytes')


def new_checks():
    return dict(bit_diff_max=0, u_fmt_mismatch=0, u_iq_mismatch=0, u_param_mismatch=0, u_cover_missing=0, u_cover_dup=0,
                u_cover_extra=0, c_cover_missing=0, c_cover_dup=0, c_cover_extra=0, c_udcomphdr_nonzero=0,
                c_msg_mixed_format=0, bfw_mismatch=0, bfw_value_changed=0, bfw_undefined_ref=0, bfw_resent=0,
                bfw_resent_bundles_bytes=0, bundle_cross_prg=0, beamid_wrong=0, fast_frame_diff=0, fast_frames_diff=0,
                n_frames=0, n_msgs=0)


def bad_of(chk):
    """错误项（信息项除外）：合法的同值权重重发只计次数与字节，不算错误（Codex 代码审查补记）。"""
    return {k: v for k, v in chk.items() if k not in INFO_CHECKS and v}


def build_parse(sc, sol, enc, r, led=None, cfg=None):
    """一个 RU 的完整 P0 构造（真实编码整数）与逐帧反解析 → (build 结果, 消息列表, 逐帧位差最大值, eAxC 数)；RU 无流时为 None。"""
    st, split = sc.st, sc.split
    prof = E.P0
    led = led or E.Ledger(st, split, prof)
    cfg = cfg or dict(vlan=prof.vlan, static_comp=None, udcomplen=prof.udcomplen, n_trx=K, min_payload=prof.min_payload)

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
    sts = led.streams(r, sol['qmap'], sol['wmap'], payload=lambda k: None, bfw_enc=enc.get('bfw'))
    if not sts:
        return None
    for s_ in sts:
        s_.payload = payload_for(s_.eaxc if split == '7-1' else s_.eaxc % 100)
    res = L.build_slot(sts, st.B, st.prg, st.tmpl, prof, split, static=None, symbol_mode='messages')
    msgs, bit_diff = [], 0
    for f in res.frames:
        cnt, ms = Q.parse_frame(f['bytes'], cfg)
        bit_diff = max(bit_diff, abs(sum(cnt.values()) - 8 * f['record']['frame_bytes']))
        msgs += ms
    return res, msgs, bit_diff, len(sts)


def _expected_cover(st, split, r):
    """该 RU 每个 eAxC 应承载的 (符号, PRB) 集合，以及 PRB → PRG。"""
    out = {}
    syms = list(st.tmpl.pdsch)
    if split == '7-1':
        for j in range(r * K, (r + 1) * K):
            cov = {(s_, b) for b in range(st.B) if st.masks[st.prg_of(b)][j] for s_ in syms}
            if cov:
                out[j] = cov
    else:
        on = [st.masks[g][r * K:(r + 1) * K].any() for g in range(st.n_prg)]
        if any(on):
            for u in range(U):
                out[100 * r + u] = {(s_, b) for b in range(st.B) if on[st.prg_of(b)] for s_ in syms}
    return out


def _check_msgs(st, split, r, qmap, enc, msgs, chk):
    exp = _expected_cover(st, split, r)
    useen = {e: {} for e in exp}
    sec_fmt = {}
    for m in msgs:
        if m['plane'] != 'U':
            continue
        e = m['eaxc']
        sym = m['hdr']['symbol']
        cls_ = st.tmpl.cls(sym)
        key = e if split == '7-1' else e % 100
        for s in m['sections']:
            fmt = (s['meth'], s['width'])
            sec_fmt.setdefault((e, s['section_id']), set()).add(fmt)
            for p in range(s['num_prb']):
                b = s['start_prb'] + p
                useen.setdefault(e, {})
                useen[e][(sym, b)] = useen[e].get((sym, b), 0) + 1
                c = E.comp_of(qmap[b], cls_, st.qm)
                if (c.meth, c.width) != fmt:
                    chk['u_fmt_mismatch'] += 1
                par, iq = enc[(key, b)]
                if not np.array_equal(np.asarray(s['iq'][p], np.int64), np.asarray(iq[sym], np.int64)):
                    chk['u_iq_mismatch'] += 1
                if c.meth in (1, 2, 3):
                    want = int(par[sym]) & (0x0F if c.meth == 1 else 0xFF)
                    if int(s['params'][p]) != want:
                        chk['u_param_mismatch'] += 1
    for e in set(exp) | set(useen):
        cov, got = exp.get(e, set()), useen.get(e, {})
        chk['u_cover_missing'] += len(cov - set(got))
        chk['u_cover_dup'] += sum(1 for v in got.values() if v > 1)
        chk['u_cover_extra'] += len(set(got) - cov)
    cseen = {e: {} for e in exp}
    table = {}
    n_prg = st.n_prg
    for m in msgs:
        if m['plane'] != 'C':
            continue
        e = m['eaxc']
        if m['hdr']['ud_comp_hdr'] != 0:
            chk['c_udcomphdr_nonzero'] += 1
        fmts = set()
        s0 = m['hdr']['start_symbol']
        for s in m['sections']:
            fmts |= sec_fmt.get((e, s['section_id']), set())
            for s_ in range(s0, s0 + s['num_symbol']):
                for p in range(s['num_prb']):
                    b = s['start_prb'] + p
                    cseen.setdefault(e, {})
                    cseen[e][(s_, b)] = cseen[e].get((s_, b), 0) + 1
            if split == '7-2x':
                u = e % 100
                base = 1 + u * n_prg
                for x in s['exts']:
                    if x['type'] != 11:
                        continue
                    nbp = x['num_bund_prb']
                    for k_, bd in enumerate(x['bundles']):
                        prbs = list(range(s['start_prb'] + k_ * nbp, min(s['start_prb'] + (k_ + 1) * nbp,
                                                                         s['start_prb'] + s['num_prb'])))
                        gs = {b // PRG for b in prbs}
                        if len(gs) != 1:
                            chk['bundle_cross_prg'] += 1
                            continue
                        g = gs.pop()
                        if bd['beam_id'] != base + g:
                            chk['beamid_wrong'] += 1
                        tk = (e, bd['beam_id'])
                        if not x['disable']:
                            w_new = np.asarray(bd['w'], np.int64)
                            if tk in table:
                                chk['bfw_resent'] += 1
                                chk['bfw_resent_bundles_bytes'] += 2 + 2 * w_new.size     # beamId 2 B + 每个 I/Q 16 bit
                                if not np.array_equal(table[tk], w_new):
                                    chk['bfw_value_changed'] += 1
                            table[tk] = w_new
                        elif tk not in table:
                            chk['bfw_undefined_ref'] += 1
                            continue
                        want = np.asarray(enc['bfw'][(g, r)]['iq'][u, 0], np.int64)
                        if not np.array_equal(table[tk], want):
                            chk['bfw_mismatch'] += 1
        if len(fmts) > 1:
            chk['c_msg_mixed_format'] += 1
    for e in set(exp) | set(cseen):
        cov, got = exp.get(e, set()), cseen.get(e, {})
        chk['c_cover_missing'] += len(cov - set(got))
        chk['c_cover_dup'] += sum(1 for v in got.values() if v > 1)
        chk['c_cover_extra'] += len(set(got) - cov)


# ---------------------------------------------------------------- 盲评（复核样本 'chk' 与独立功率流 128 slot）

def make_sol(split, qmap, c, G):
    return dict(qmap=[tuple(q) for q in qmap], wmap=wmap_of(split, G), c=[float(x) for x in c])


def blind_se(sc, sol):
    """复核样本上逐 PRB 的估计侧/真实侧 SE（与 exp3.blind 同一计算）。→ (se_est, se_true, 逐 PRB est, enc)。"""
    st = sc.st
    Sg = st.layer_grid('chk')[0]
    xh_b, enc = E.recon_slot(sc, sol, Sg)
    pe, pt = [], []
    for b in range(st.B):
        Sd = C.data_cols(st, Sg[:, :, 12 * b:12 * b + 12].transpose(1, 0, 2))
        xd = C.data_cols(st, xh_b[b])
        pe.append(C.se_prb(st, b, xd, Sd, 'est'))
        pt.append(C.se_prb(st, b, xd, Sd, 'true'))
    return sum(pe) / st.B, sum(pt) / st.B, pe, enc


def blind(sc, sol, T, power=True, ser=True, n_ind=128):
    se_e, se_t, pe, enc = blind_se(sc, sol)
    out = dict(se_est=se_e, se_true=se_t, attain_est=bool(se_e >= T - TOL), attain_true=bool(se_t >= T - TOL),
               se_prb_est=pe)
    if power:
        pmax, pse, n = E.indep_power(sc, sol, n_ind)
        out.update(power_max_ratio=float(pmax), power_se=pse, power_n=n, power_ok=bool(pmax <= 1 + 1e-6))
    if ser:
        out['ser'] = serialize(sc, sol, enc)
    return out
