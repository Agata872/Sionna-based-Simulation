"""DFH-20261203-02 · 64 个单天线 O-RU、逐 PRB 激活与压缩的模型层（plan.md「DFH-20261203-02」节；登记见主题根 experiments.md）。

场景（复用 env2，K = 1）：env2.drop(d, M = 64, K = 1, U = 4, B = 50, ε = 0)。64 个六角格点各放一个单天线 O-RU（RU r = 天线 r），
  β[u, r] 逐站点独立（LOS/阴影种子 [20261129, d, 1, K = 1, 64]）；UE 位置 [20261129, d, 0, 64] 与小尺度 [20261129, d, 2, 64]
  与 K = 4 的 M = 64 布局相同（验收核对）。四径频选、完美 CSI（Ĥ ≡ H）、64QAM、P_max = 10 mW/天线/PRB、噪声 −90/−70/−50 dBm。
逐 PRB（无 PRG）：cand3.State 以 prg = 1 构造，每个 PRB 用自己的 CSI 求 ZF（zf2.zf_weights：W̃ = Ĥ_Sᴴ(Ĥ_S Ĥ_Sᴴ)⁻¹，
  逐天线上限 c² = P_max / max_j q_j），自己的激活集合、自己的功率标定 c_b；无成组选择或共享权值。四流 ZF（U = 4），N ≥ 4。
链：每个 (布局, 噪声, PRB) 从全开 64 根天线逐级删去一根，保留删后该 PRB 理想 ZF sum SE（zf2.eval_masks 估计侧，σ² 为该噪声档）
  最大者，并列按删后掩码整数升序取最小（⇔ 删去序号最大的天线）。N 时的掩码 = 全开去掉前 64 − N 个被删天线，逐 PRB 嵌套。
  掩码以 Python 整数 / 16 位十六进制串保存（全开 = 2^64 − 1 超出有符号 64 位，旧代码的 np.int64 掩码不可用）。
压缩与功率（沿用 m3/m4 冻结口径，逐 PRB 调用 score4.local71 / local72，g = PRB）：
  Cat A（'7-1'）：O-DU 预编码后的天线 IQ x = c_b W_b s，按 PRB 的 12 RE 成块真实编解码（标称 P_max）。
  Cat B（'7-2x'）：层 IQ 逐 PRB 编解码（或固定 64QAM 调制压缩），权值 c_b W_b / √P_max 以 fx16（Q1.15）逐 RU、逐层下发
    （K = 1：每个 bundle 1 个 TRX），O-RU 重构 x̂ = Ŵ ŝ。
  冻结功率规程：冻结功率样本 16 slot（种子 [3, d, |噪声|, i]），限值 1 − k·m_q（k = 3，m_q 为 model_dfh.margin_table 的历史值），
    超限按比值收缩 c_b（最多 7 次，第 8 次只复核）；记录 c_b、冻结样本最大比与是否可行。
  SE：Y_b = Σ_u log2(1 + SINR_u)（se3.se_prb：相关增益 G = Y Sᴴ(S Sᴴ)⁻¹ 与残差失真 D，σ² 解析计入），
    主值用复核样本 'chk'（种子 [2, d, |噪声|, 0]，独立于功率样本），另存选码样本 'sel'（[1, d, |噪声|, 0]）上的值。
  独立功率：独立流 128 slot（种子 [194, d, |噪声|, i]），7-1 为逐 PRB、逐天线比率估计（cand3.power71_full），
    7-2x 为 diag(Ŵ(I + Δ)Ŵᴴ)/P_max（Δ 为独立流上的层压缩偏差，与掩码无关，每格式一次）；逐 PRB 记最大比，>1 + 1e-6 记超限。
  所有切分、格式与 N 共用同一信道、同一链掩码与同一组随机符号流（共享 st.grid）。
账本（主题内适配，K = 1）：exp3.Ledger.streams（读 C.K = 1：7-1 每 RU 1 个 eAxC，7-2x 每 RU 4 个层 eAxC，SE 11 每 bundle 1 个 TRX，
  beamId = 1 + u·50 + PRB）+ fast64.ru_frames（n_trx = 1）。wire_bytes = frame_bytes + 20·帧数。完整核对 serialize64：
  ledger3.build_slot 真实编码整数 + parse3（n_trx = 1）逐帧反解析，覆盖、格式、IQ、参数、SE 11 权值与快路径 0 B。
"""

import math

import numpy as np

import common_dfh as cd                                           # noqa: F401  （sys.path：m2/m3/m4/仓库根）
import cand3 as C
import exp3 as E
import ledger3 as L
import parse3 as Q
import score4 as S
import env2
import zf2
import fast64 as F64
import model_dfh as MD                                            # 只用 margin_table、name 与 K 无关的核对工具

M64, K1, U, B50, PRB1 = 64, 1, 4, 50, 1
NS = (4, 8, 16, 24, 32, 48, 64)
NOISES = (-90, -70, -50)
FAMS = ('bfp', 'bs', 'mu')
WIDTHS = tuple(range(9, 2, -1))
W72 = ('fx', 16)
MOD = ('mod', 0)
SPLITS = ('7-1', '7-2x')
N_IND = 128
PREAMBLE_IFG = 20
P_TOL = 1e-6
ROOT = 20261129
LAY = dict(pilot=[4400, 4401], formal=list(range(4410, 4422)))


# ---------------------------------------------------------------- 维度

def set_dims64():
    """本进程：M = 64 根天线、K = 1 天线/RU、N_RU = 64、U = 4（cand3 模块级常量，exp3 在调用时读取）。"""
    assert C.U == U
    C.M, C.K, C.N_RU = M64, K1, M64 // K1
    return dims()


def dims():
    return dict(M=C.M, K=C.K, U=C.U, N_RU=C.N_RU)


def check_dims():
    if (C.M, C.K, C.U, C.N_RU) != (M64, K1, U, M64):
        raise RuntimeError(f'进程维度 {dims()} 不是 M = 64、K = 1（先调用 set_dims64）')


# ---------------------------------------------------------------- 掩码（Python 整数，不经 np.int64）

def full_mask(M=M64):
    return (1 << M) - 1


def int_to_bool(k, M=M64):
    k = int(k)
    if k < 0 or k >> M:
        raise ValueError('掩码超出 M 位')
    return np.array([(k >> j) & 1 for j in range(M)], bool)


def bool_to_int(m):
    return sum(1 << int(j) for j in np.flatnonzero(np.asarray(m, bool)))


def to_hex(k, M=M64):
    return format(int(k), f'0{M // 4}x')


def from_hex(s):
    return int(s, 16)


# ---------------------------------------------------------------- 逐 PRB 后向删除链

def chain_prb(Hh_b, H_b, s2, n_min=min(NS)):
    """一个 PRB：Hh_b、H_b [U, M]。返回 dict(order 被删天线序号（依次）, vals {n: 理想 ZF 估计侧 sum SE}, gap 每步最大与次大的相对间隔,
    ties 每步精确并列数)。"""
    M = Hh_b.shape[1]
    cur = np.ones(M, bool)
    e, _, _, _ = zf2.eval_masks(Hh_b[None], H_b[None], cur[None], env2.P_MAX, [s2], 'zf', 1)
    vals = {M: float(e[0, 0])}
    order, gaps, ties = [], [], []
    for n in range(M, n_min, -1):
        on = np.flatnonzero(cur)
        masks = np.repeat(cur[None], len(on), 0)
        masks[np.arange(len(on)), on] = False
        e, _, _, _ = zf2.eval_masks(Hh_b[None], H_b[None], masks, env2.P_MAX, [s2], 'zf', 1)
        v = e[0]
        best = float(v.max())
        tie = on[v == best]
        r = int(tie.max())                         # 删后整数 = 当前 − 2^r，最小 ⇔ r 最大
        srt = np.sort(v)[::-1]
        gaps.append(float((srt[0] - srt[1]) / abs(srt[0])) if len(srt) > 1 and srt[0] != 0 else None)
        ties.append(int(len(tie)))
        cur[r] = False
        order.append(r)
        vals[n - 1] = best
    return dict(order=order, vals=vals, gap=gaps, ties=ties)


def mask_at(order, N, M=M64):
    """全开去掉前 M − N 个被删天线 → Python 整数掩码。"""
    k = full_mask(M)
    for r in order[:M - N]:
        k &= ~(1 << int(r))
    return k


def chain_layout(d, noises=NOISES, B=B50):
    """一个布局三档噪声的逐 PRB 链。→ dict（可 JSON）。"""
    D = env2.drop(d, M64, K1, U, B, 0.0)
    out = dict(d=d, M=M64, K=K1, U=U, B=B, NS=list(NS), noises={})
    for noise in noises:
        s2 = env2.noise_mw(noise)
        prbs = []
        for b in range(B):
            ch = chain_prb(D['Hh'][b], D['H'][b], s2)
            prbs.append(dict(b=b, order=ch['order'], gap=ch['gap'], ties=ch['ties'],
                             vals={str(n): ch['vals'][n] for n in NS},
                             vals_all=[ch['vals'][n] for n in range(min(NS), M64 + 1)],
                             masks={str(n): to_hex(mask_at(ch['order'], n)) for n in NS}))
        gaps = [g for p in prbs for g in p['gap'] if g is not None]
        out['noises'][str(noise)] = dict(
            noise=noise, prbs=prbs,
            masks={str(n): [p['masks'][str(n)] for p in prbs] for n in NS},
            ideal_se={str(n): float(np.mean([p['vals'][str(n)] for p in prbs])) for n in NS},
            gap_min=float(min(gaps)), ties_max=int(max(t for p in prbs for t in p['ties'])),
            ideal_peak_n=[int(min(NS) + int(np.argmax(p['vals_all']))) for p in prbs])
    return out


# ---------------------------------------------------------------- 状态上下文（一个布局 × 噪声）

class Ctx:
    """共享：信道、链掩码、符号网格（st.grid）、各 N 的 C.State 与各切分 Score；7-2x 的层压缩偏差与重构层符号跨 N 共享。"""

    def __init__(self, d, noise, chain_noise, D=None):
        check_dims()
        self.d, self.noise = d, noise
        self.D = D if D is not None else env2.drop(d, M64, K1, U, B50, 0.0)
        self.grid = {}
        self.mask_hex = {int(n): list(v) for n, v in chain_noise['masks'].items()}
        self.st, self.sc = {}, {}
        self.shared72 = dict(delta={}, shat={})
        self.dl_ind = {}

    def masks(self, N):
        return [int_to_bool(from_hex(h)) for h in self.mask_hex[N]]

    def state(self, N):
        if N not in self.st:
            st = C.State(self.d, self.noise, self.masks(N), float('nan'), B=B50, prg=PRB1, D=self.D)
            st.grid = self.grid
            self.st[N] = st
        return self.st[N]

    def score(self, split, N, mg):
        k = (split, N)
        if k not in self.sc:
            sc = E.Score(self.state(N), split, mg, {})
            if split == '7-2x':
                sc.delta = self.shared72['delta']
                sc.shat = self.shared72['shat']
            self.sc[k] = sc
        return self.sc[k]

    def clear(self, split=None):
        """释放各 Score 的逐格式缓存（功率比、SE、权值），不动共享网格与 7-2x 共享偏差。"""
        for (sp, _), sc in self.sc.items():
            if split is None or sp == split:
                sc.r1.clear()
                sc.sec.clear()
                sc.Wc.clear()
                sc.x1c.clear()


# ---------------------------------------------------------------- 逐点评估

def sol_of(split, q, c):
    return dict(qmap=[tuple(q)] * B50, wmap=None if split == '7-1' else [W72] * B50, c=[float(x) for x in c])


def frozen(sc, split, q):
    """冻结功率规程（逐 PRB）→ c、可行、冻结样本最大比、选码样本 SE。"""
    out = [S.local71(sc, b, tuple(q)) if split == '7-1' else S.local72(sc, b, tuple(q), W72) for b in range(sc.st.B)]
    return ([float(x[0]) for x in out], [bool(x[1]) for x in out], [float(x[2]) for x in out],
            [float(x[3]) for x in out])


def se_chk(sc, sol):
    """复核样本上逐 PRB 的 SE（真实信道；完美 CSI 下与估计侧相同）。→ (逐 PRB SE, 编码结果)。"""
    st = sc.st
    Sg = st.layer_grid('chk')[0]
    xh_b, enc = E.recon_slot(sc, sol, Sg)
    out = []
    for b in range(st.B):
        Sd = C.data_cols(st, Sg[:, :, 12 * b:12 * b + 12].transpose(1, 0, 2))
        out.append(float(C.se_prb(st, b, C.data_cols(st, xh_b[b]), Sd, 'true')))
    return out, enc, xh_b


def indep_power_prb(ctx, sc, sol, n=N_IND):
    """独立功率流 n slot：逐 PRB 的最大天线比（与 exp3.indep_power 同一计算，另保留逐 PRB 值）。→ (pmax [B], 最坏天线的标准误或 None)。"""
    st = sc.st
    q = sol['qmap'][0]
    assert all(x == q for x in sol['qmap'])
    if sc.split == '7-1':
        P_, per = C.power71_full(st, q, list(sol['c']), n, 'ind')
        pm = P_.max(1)
        j = P_.argmax(1)
        with np.errstate(invalid='ignore'):
            sd = [float(np.nanstd(per[:, b, j[b]], ddof=1) / math.sqrt(n)) for b in range(st.B)]
        return [float(x) for x in pm], sd
    key = str(q)
    if key not in ctx.dl_ind:
        ctx.dl_ind[key] = C.layer_delta(st, q, n, 'ind')
    dl = ctx.dl_ind[key]
    pm = [float(C.power72(sc.weights(b, W72, sol['c'][b])[0], dl[b]).max()) for b in range(st.B)]
    return pm, None


def eval_point(ctx, split, q, N, mt, ser=False):
    """一个 (切分, 格式, N) 点：冻结功率规程、逐 PRB SE（复核/选码样本）、独立功率、账本；ser=True 另做完整序列化核对。"""
    mg = mt['mg'][split]
    sc = ctx.score(split, N, mg)
    st = sc.st
    c, fok, fr, se_sel = frozen(sc, split, q)
    sol = sol_of(split, q, c)
    y, enc, _ = se_chk(sc, sol)
    pm, psd = indep_power_prb(ctx, sc, sol)
    bl = bill64(st, split, q)
    p_ok = [bool(x <= 1 + P_TOL) for x in pm]
    out = dict(N=N, fmt=MD.name(q), split=split, se=float(np.mean(y)), se_sel=float(np.mean(se_sel)),
               frozen_ok=bool(all(fok)), n_frozen_fail=int(sum(not x for x in fok)), frozen_rmax=float(max(fr)),
               indep_pmax=float(max(pm)), indep_ok=bool(all(p_ok)), n_indep_fail=int(sum(not x for x in p_ok)),
               c_min=float(min(c)), wire=bl['wire'], frame=bl['frame'], frames=bl['frames'], peak_wire=bl['peak_wire'],
               n_ru_active=bl['n_ru_active'], ant_prb=int(sum(int(m.sum()) for m in st.masks)),
               prb=dict(se=y, se_sel=se_sel, c=c, frozen_ok=fok, frozen_r=fr, p_ind=pm, p_ind_se=psd),
               ru_wire=bl['ru_wire'])
    out['status'] = 'ok' if (out['frozen_ok'] and out['indep_ok']) else \
        ('frozen_infeasible' if not out['frozen_ok'] and out['indep_ok'] else
         ('indep_power_exceed' if out['frozen_ok'] else 'frozen_infeasible+indep_power_exceed'))
    if ser:
        s = serialize64(sc, sol, enc)
        out['ser'] = dict(ok=s['ok'], bad=s['bad'], checks=s['checks'], total=s['total'],
                          fast_equal=bool(s['total']['wire'] == bl['wire'] and s['total']['frame'] == bl['frame']
                                          and s['total']['frames'] == bl['frames']))
    return out


# ---------------------------------------------------------------- 账本（fast64，逐 RU 缓存）

_BILL = {}


def fast_eaxcs(led, r, qmap, wmap):
    """exp3.Ledger.fast_eaxcs 的同一构造（不依赖 K），供 fast64 使用。"""
    out = []
    for s_ in led.streams(r, qmap, wmap):
        bfw = s_.bfw
        out.append(dict(cfg=s_.cfg, beam_base=s_.beam_base,
                        bfw_fmt=(lambda g, bfw=bfw: bfw[g]['comp']) if bfw else None,
                        mod_ext_bytes=(lambda comp, tag, dm=s_.dmrs_remask: 8 if (tag == 'dmrs' and dm is not None) else 4)))
    return out


def ru_bill64(st, split, r, q, led=None, cache=True):
    """一个单天线 O-RU（= 天线 r）在统一格式 q 下的帧字节与帧数。缓存键：(切分, 该 RU 的逐 PRB 激活图样, 格式)。"""
    check_dims()
    pat = tuple(bool(st.masks[b][r]) for b in range(st.B))
    key = (split, pat, tuple(q), st.B)
    if cache and key in _BILL:
        return _BILL[key]
    if not any(pat):
        res = (0, 0)
    else:
        led = led or E.Ledger(st, split, E.P0)
        qmap = [tuple(q)] * st.B
        wmap = None if split == '7-1' else [W72] * st.n_prg
        fr = F64.ru_frames(fast_eaxcs(led, r, qmap, wmap), st.B, st.prg, st.tmpl, E.P0, split, n_trx=C.K)
        res = (int(sum(fr)), len(fr))
    if cache:
        _BILL[key] = res
    return res


def bill64(st, split, q):
    led = E.Ledger(st, split, E.P0)
    per = [ru_bill64(st, split, r, q, led) for r in range(C.N_RU)]
    fr = sum(x[0] for x in per)
    nf = sum(x[1] for x in per)
    rw = [x[0] + PREAMBLE_IFG * x[1] for x in per]
    return dict(frame=fr, frames=nf, wire=fr + PREAMBLE_IFG * nf, peak_wire=max(rw), ru_wire=rw,
                n_ru_active=int(sum(1 for x in per if x[1])))


# ---------------------------------------------------------------- 完整序列化与逐帧反解析（model_dfh 同名函数的 K、PRB 参数化副本）

def serialize64(sc, sol, enc):
    """真实编码整数构造完整 P0 帧（ledger3.build_slot），parse3（n_trx = C.K）逐帧反解析并核对：逐帧位数；U/C-plane 每个
    (eAxC, 符号, PRB) 恰好一次且 udCompHdr/参数/IQ 整数与编码器一致；DL C-plane udCompHdr = 0；同一 C-plane 消息所引用 U-plane 段同一格式；
    7-2x 的 SE 11：bundle 不跨 PRB（prg = 1）、beamId = 1 + u·n_prb + PRB、首次出现带权值、复用的 beamId 已定义、O-RU 查到的权值整数与编码器一致、
    已有 beamId 不被改值（同值重发只计信息项）；另与 fast64 快路径逐 RU 比较帧字节与帧数。"""
    check_dims()
    st, split = sc.st, sc.split
    prof = E.P0
    led = E.Ledger(st, split, prof)
    cfg = dict(vlan=prof.vlan, static_comp=None, udcomplen=prof.udcomplen, n_trx=C.K, min_payload=prof.min_payload)
    qmap, wmap = sol['qmap'], sol['wmap']
    chk = MD.new_checks()
    per_ru = []
    for r in range(C.N_RU):
        bp = build_parse64(sc, sol, enc, r, led, cfg)
        if bp is None:
            per_ru.append(None)
            continue
        res, msgs, bit_diff, n_eaxc = bp
        chk['bit_diff_max'] = max(chk['bit_diff_max'], bit_diff)
        chk['n_frames'] += len(res.frames)
        chk['n_msgs'] += len(msgs)
        _check_msgs64(st, split, r, qmap, enc, msgs, chk)
        fb, nfr = ru_bill64(st, split, r, qmap[0], led, cache=False)
        chk['fast_frame_diff'] = max(chk['fast_frame_diff'], abs(int(fb) - int(res.totals['frame_bytes'])))
        chk['fast_frames_diff'] = max(chk['fast_frames_diff'], abs(int(nfr) - int(res.totals['frames'])))
        per_ru.append(dict(r=r, n_eaxc=n_eaxc, totals=res.totals, by_plane=res.by_plane))
    ok_ru = [x for x in per_ru if x]
    tot = dict(frame=sum(x['totals']['frame_bytes'] for x in ok_ru), wire=sum(x['totals']['wire_bytes'] for x in ok_ru),
               frames=sum(x['totals']['frames'] for x in ok_ru),
               c_wire=sum(x['by_plane'].get('C', {}).get('wire_bytes', 0) for x in ok_ru),
               u_wire=sum(x['by_plane'].get('U', {}).get('wire_bytes', 0) for x in ok_ru),
               n_eaxc=sum(x['n_eaxc'] for x in ok_ru), n_ru=len(ok_ru))
    bad = MD.bad_of(chk)
    return dict(per_ru=per_ru, total=tot, checks=chk, ok=not bad, bad=bad)


def build_parse64(sc, sol, enc, r, led, cfg):
    st, split = sc.st, sc.split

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
    res = L.build_slot(sts, st.B, st.prg, st.tmpl, E.P0, split, static=None, symbol_mode='messages')
    msgs, bit_diff = [], 0
    for f in res.frames:
        cnt, ms = Q.parse_frame(f['bytes'], cfg)
        bit_diff = max(bit_diff, abs(sum(cnt.values()) - 8 * f['record']['frame_bytes']))
        msgs += ms
    return res, msgs, bit_diff, len(sts)


def _expected_cover64(st, split, r):
    out = {}
    syms = list(st.tmpl.pdsch)
    K = C.K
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


def _check_msgs64(st, split, r, qmap, enc, msgs, chk):
    exp = _expected_cover64(st, split, r)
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
                        gs = {b // st.prg for b in prbs}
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
                                chk['bfw_resent_bundles_bytes'] += 2 + 2 * w_new.size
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


# ---------------------------------------------------------------- 格式

def fam_formats(split, fam):
    if fam == 'mod':
        assert split == '7-2x', '调制压缩只用于 Cat B（层符号为原始 64QAM 星座）'
        return [MOD]
    return [(fam, w) for w in WIDTHS]


def jobs_fams(split):
    return list(FAMS) + (['mod'] if split == '7-2x' else [])
