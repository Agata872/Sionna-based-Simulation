"""M3-02 固定激活下逐 PRB 选码实验（任务书 tasks/brief_M3_02.md；plan §3、§3.1、§5；D20–D22）。

激活：D05 共同 T 下的 greedy_back（与 M2 同一调用路径；未找到时用精确解补，记回退），另有裕度激活：
  同一算法以 T + 0.01·SE_max 为目标，压缩结果仍按共同 T 判定。
策略（每个切分）：
  static_bfp9  静态格式（无 udCompHdr）BFP9；7-2x 权值 BFP9
  dyn_bfp9     同上但带动态头
  mod_bfp9     （7-2x）层符号调制压缩 + 权值 BFP9
  val_static   验证集选定的统一配置（能静态时用静态格式）
  uniform_opt  逐状态最优统一动态配置（一槽一个 IQ 配置，7-2x 另加一个权值配置）
  per_prb      逐 PRB 的 IQ 配置（7-2x 另加逐 PRG 的权值配置）；带证书的分支定界，初解为 uniform_opt
  closed_form  旧闭式逐 RU、频域固定位宽（studies/dynamic_split/closed_form.py 的命题 3 映射到本模型）
  统一与逐 PRB 共用同一配置族 cand3.IQ71 / IQ72 / W72。无候选达标时回退到能力内最高精度（16 位定点），仍不达标记为“高精度仍不可行”。
打分只用估计侧（选码样本 'sel'）与冻结功率样本（16 slot）及验证集冻结的裕度；
盲测复核用独立样本 'chk'（估计/真实侧 SE）、独立功率流（128 slot），并用完整序列化账本与解析器逐帧核对快路径。
"""

import argparse
import hashlib
import itertools
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import common3 as cm
import cand3 as C
import ledger3 as L
import proto3 as P
import parse3 as Q

sys.path.insert(0, str(cm.STUDY_DIR / 'm2'))
import env2  # noqa: E402
import zf2   # noqa: E402

NOISES = (-90, -80, -70, -60, -50)
KAPPA = 0.98
TOL = 1e-9
FROZEN = cm.RESULTS_DIR / 'm2_d05_reeval_20261129' / 'full' / 'm3_frozen_inputs_d05.json'
FROZEN_SHA = '269d24cc61f53edad865255c9d7828e9c2e368b6bd8a1934c9a300e2a5316258'
STRATS = ('static_bfp9', 'dyn_bfp9', 'mod_bfp9', 'val_static', 'uniform_opt', 'per_prb', 'closed_form')
DMRS_REMASK = {0: 0xAAA, 1: 0x555}         # CDM 组 0 = RE 0,2,…,10；组 1 = RE 1,3,…,11（reMask 最高位为最低频 RE）
HIGH = {'7-1': ('fx', 16), '7-2x': (('fx', 16), ('fx', 16))}
P0 = P.Profile()
PROFILES = {'P0': P0, 'SE6': P0, 'noconcat': P.Profile(name='noconcat', concat=False),
            'min68': P.Profile(name='min68', min_payload_literal=True),
            'resend': P.Profile(name='resend', beam_contention_control=True)}


def sha256(path):
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


# ---------------------------------------------------------------- 激活（与 M2 同一调用路径）

def activations(d, B=4, prg=2):
    import methods2 as mt
    import run_exact2 as RE
    D = env2.drop(d, C.M, C.K, C.U, B, 0.0)
    groups = env2.prgs(B, prg)
    masks, keys, row = RE.mask_table(C.M, C.U)
    sizes = masks.sum(1)
    ru = zf2.is_ru_level(masks, C.K)
    ru_idx = np.flatnonzero(ru)
    sig = [env2.noise_mw(n) for n in NOISES]
    tabs = [zf2.eval_masks(D['Hh'][g], D['H'][g], masks, env2.P_MAX, sig, 'zf', C.K)[:3] for g in groups]
    mrt = [zf2.eval_masks(D['Hh'][g], D['H'][g], masks[ru_idx], env2.P_MAX, sig, 'mrt', C.K)[:3] for g in groups]
    mrt_legal = all(bool(np.any(m[2])) for m in mrt)
    out = {}
    for k, nd in enumerate(NOISES):
        ref_zf = sum(float(np.max(np.where(ru, t[0][k], -np.inf))) for t in tabs)
        zmax = sum(float(np.max(t[0][k])) for t in tabs)
        ref_mrt = sum(float(np.max(m[0][k])) for m in mrt) if mrt_legal else -np.inf
        ref = max(ref_zf, ref_mrt)
        target = KAPPA * ref
        gb_opts, ex_opts = [], []
        for gi, g in enumerate(groups):
            est, tru, ok = tabs[gi][0][k], tabs[gi][1][k], tabs[gi][2]
            sc = mt.PRGScorer(D['Hh'][g], D['H'][g], env2.P_MAX, sig[k], 'zf', C.K, table=(row, est, tru))
            gb_opts.append(mt.options_from(sc, mt.greedy_back(sc, C.M, C.U), len(g)))
            best, arg = zf2.best_per_size(est[None], sizes, C.M)
            ex_opts.append([(len(g) * m, best[0, m], masks[arg[0, m]]) for m in range(C.M + 1) if arg[0, m] >= 0])

        def solve(opts, tgt):
            cost, tags = mt.solve_state(opts, tgt)
            if cost is None:
                return None
            return [int(zf2.masks_to_keys(opts[gi][t][2][None])[0]) for gi, t in enumerate(tags)]
        gb = solve(gb_opts, target)
        ex = solve(ex_opts, target)
        t2 = target + 0.01 * ref                         # 裕度：Σ_b 尺度上 + 0.01·SE_max·B
        gb2 = solve(gb_opts, t2)
        ex2 = solve(ex_opts, t2)
        out[str(nd)] = dict(T=target / B, se_max=ref / B, feasible=bool(zmax >= target - TOL), gb=gb, exact=ex,
                            act=gb if gb is not None else ex, fallback_exact=gb is None and ex is not None,
                            gb_margin=gb2, exact_margin=ex2,
                            act_margin=gb2 if gb2 is not None else ex2, se_max_zf_ant=zmax / B)
    return d, out


# ---------------------------------------------------------------- 配置与账本

def comp_of(q, cls, qm):
    if q[0] == 'mod':
        return P.Comp(4, 1 if cls == 'dmrs' else qm // 2)
    return P.Comp(C.METH[q[0]], q[1])


def prb_bytes(q, cls, qm):
    c = comp_of(q, cls, qm)
    return P.UD_PARAM_BYTES[c.meth] + (24 * c.width + 7) // 8


def wcomp(w):
    return P.Comp(C.METH[w[0]], w[1])


def bundle_payload(w):
    return P.BFW_PARAM_BYTES[wcomp(w).meth] + (2 * C.K * w[1] + 7) // 8


class Ledger:
    """一个状态的快路径（size_only）账本，逐 RU 缓存。qmap：每 PRB 的 IQ 配置（或 RU → 配置的 dict，闭式用）；
    wmap：每 PRG 的权值配置（或 RU → 配置的 dict）。"""

    def __init__(self, st, split, profile=P0, symbol_mode='messages', static=False):
        self.st, self.split, self.profile, self.symbol_mode, self.static = st, split, profile, symbol_mode, static
        self.cache = {}

    def streams(self, r, qmap, wmap, payload=None, bfw_enc=None):
        st, B = self.st, self.st.B
        out = []
        if self.split == '7-1':
            for j in range(r * C.K, (r + 1) * C.K):
                if not any(st.masks[g][j] for g in range(st.n_prg)):
                    continue

                def cfg(b, cls, j=j):
                    if not st.masks[st.prg_of(b)][j]:
                        return None
                    q = qmap[b] if isinstance(qmap, (list, tuple)) else qmap[r]
                    return comp_of(q, cls, st.qm)
                out.append(L.Stream(eaxc=j, cfg=cfg, payload=(payload(j) if payload else None)))
            return out
        if not any(st.masks[g][r * C.K:(r + 1) * C.K].any() for g in range(st.n_prg)):
            return out
        for u in range(C.U):
            def cfg(b, cls):
                if not st.masks[st.prg_of(b)][r * C.K:(r + 1) * C.K].any():
                    return None
                return comp_of(qmap[b], cls, st.qm)
            bfw = {}
            for g in range(st.n_prg):
                w = wmap[g] if isinstance(wmap, (list, tuple)) else wmap[r]
                if bfw_enc is not None and (g, r) in bfw_enc:
                    e = bfw_enc[(g, r)]
                    bfw[g] = dict(comp=wcomp(w), param=0 if e['param'] is None else int(e['param'][u, 0]), w=e['iq'][u, 0])
                else:
                    bfw[g] = dict(comp=wcomp(w), param=0, w=np.zeros((C.K, 2), int))
            out.append(L.Stream(eaxc=100 * r + u, cfg=cfg, payload=(payload(u) if payload else None), bfw=bfw,
                                beam_base=1 + u * st.n_prg, dmrs_remask=DMRS_REMASK[u // 2]))
        return out

    def ru_key(self, r, qmap, wmap):
        st = self.st
        if isinstance(qmap, dict):
            qk = ('ru', qmap[r]) if r in qmap else None
        else:
            if self.split == '7-1':
                carried = [b for b in range(st.B) if st.masks[st.prg_of(b)][r * C.K:(r + 1) * C.K].any()]
            else:
                carried = [b for b in range(st.B) if st.masks[st.prg_of(b)][r * C.K:(r + 1) * C.K].any()]
            qk = tuple(qmap[b] for b in carried)
        if self.split == '7-1':
            return (r, qk)
        if isinstance(wmap, dict):
            wk = ('ru', wmap.get(r))
        else:
            wk = tuple(wmap[g] for g in range(st.n_prg) if st.masks[g][r * C.K:(r + 1) * C.K].any())
        return (r, qk, wk)

    def static_comp(self, qmap):
        if not self.static:
            return None
        cs = {comp_of(q, cls, self.st.qm) for q in (qmap if isinstance(qmap, (list, tuple)) else qmap.values())
              for cls in ('data', 'dmrs')}
        return cs.pop() if len(cs) == 1 else None

    def fast_eaxcs(self, r, qmap, wmap):
        import fast3  # noqa: F401
        out = []
        for s_ in self.streams(r, qmap, wmap):
            bfw = s_.bfw
            out.append(dict(cfg=s_.cfg, beam_base=s_.beam_base,
                            bfw_fmt=(lambda g, bfw=bfw: bfw[g]['comp']) if bfw else None,
                            mod_ext_bytes=(lambda comp, tag, dm=s_.dmrs_remask: 8 if (tag == 'dmrs' and dm is not None) else 4)))
        return out

    def ru_bytes(self, r, qmap, wmap, method='fast'):
        """一个 O-RU 的帧字节。method='fast' 为算术快路径（fast3），'ledger' 为 ledger3 的 size_only 构造。"""
        import fast3
        if method == 'fast':
            es = self.fast_eaxcs(r, qmap, wmap)
            if not es:
                return 0, []
            fr = fast3.ru_frames(es, self.st.B, self.st.prg, self.st.tmpl, self.profile, self.split,
                                 static=self.static_comp(qmap) is not None, symbol_mode=self.symbol_mode)
            return sum(fr), fr
        sts = self.streams(r, qmap, wmap)
        if not sts:
            return 0, []
        res = L.build_slot(sts, self.st.B, self.st.prg, self.st.tmpl, self.profile, self.split,
                           static=self.static_comp(qmap), symbol_mode=self.symbol_mode, size_only=True)
        return res.totals['frame_bytes'], [f['record']['frame_bytes'] for f in res.frames]

    def bytes(self, qmap, wmap=None):
        tot = 0
        for r in range(C.N_RU):
            key = self.ru_key(r, qmap, wmap)
            if key not in self.cache:
                self.cache[key] = self.ru_bytes(r, qmap, wmap)[0]
            tot += self.cache[key]
        return tot

    def oh_min(self):
        """完整帧字节的下界中与配置无关的部分（每个字段只计一次，不计任何填充）：
        每个存在的 eAxC 每符号至少 eCPRI 8 + 应用头 4 + 一个动态段头 6；每 eAxC 至少一条 C-plane 消息 8 + 8 + 一段 8，
        7-2x 另加 SE 11 头 6 与每个所载 PRG 的 beamId 2；每个有 eAxC 的 RU 每符号至少一帧、C-plane 至少一帧，每帧 22。"""
        st = self.st
        pr = self.profile
        eth = pr.eth_overhead
        n_sym = len(st.tmpl.pdsch)
        tot = 0
        for r in range(C.N_RU):
            n_e = len(self.streams(r, [('bfp', 9)] * st.B, [('bfp', 9)] * st.n_prg))
            if n_e == 0:
                continue
            n_prg_r = sum(1 for g in range(st.n_prg) if st.masks[g][r * C.K:(r + 1) * C.K].any())
            per_e = n_sym * (8 + 4 + 6) + 24 + (5 + 2 * n_prg_r if self.split == '7-2x' else 0) + \
                (8 if self.symbol_mode == 'se6' else 0)
            # 帧数下界：串接时每符号至少 1 帧、C-plane 至少 1 帧；不串接时每条消息 1 帧（每 eAxC 每符号与每 eAxC 的 C-plane）
            n_frames = (n_sym + 1) if pr.concat else n_e * (n_sym + 1)
            tot += n_e * per_e + eth * n_frames
        return tot


def struct_extra(led, qs4, ws):
    """下界的结构项（只计必有字段）：每个 eAxC 比单一配置多出的 C-plane 消息（每条 ≥ 24 字节，7-2x 另加只发 beamId 的
    SE 11 ≥ 8）、多出的 U-plane 段（每段每符号 6 字节）、调制压缩的 SE 4/5（数据段 4、DMRS 段 8）。按配置相等模式缓存。"""
    st = led.st
    lab, labels = {}, []
    for q in qs4:
        lab.setdefault(q, len(lab))
        labels.append(lab[q])
    key = (tuple(labels), tuple(q[0] == 'mod' for q in qs4), None if ws is None else (ws[0] == ws[1]))
    cache = led.__dict__.setdefault('_struct', {})
    if key in cache:
        return cache[key]
    n_sym = len(st.tmpl.pdsch)
    n_data_runs = len(_sym_runs([s for s in st.tmpl.pdsch if s not in st.tmpl.dmrs]))
    n_dmrs_runs = len(_sym_runs(list(st.tmpl.dmrs)))
    tot = 0
    for r in range(C.N_RU):
        for e in led.streams(r, list(qs4), ws if ws is not None else None):
            carried = [b for b in range(st.B) if e.cfg(b, 'data') is not None]
            if not carried:
                continue
            keys = {labels[b] for b in carried}
            mods = {labels[b] for b in carried if qs4[b][0] == 'mod'}
            if led.symbol_mode == 'se6':
                n_msgs = len(keys) + len(mods)
            else:
                n_msgs = (len(keys) - len(mods)) + len(mods) * (n_data_runs + n_dmrs_runs)
            runs = 1
            for b0, b1 in zip(carried[:-1], carried[1:]):
                if b1 != b0 + 1 or labels[b1] != labels[b0]:
                    runs += 1
                elif ws is not None and b1 % st.prg == 0 and ws[st.prg_of(b1)] != ws[st.prg_of(b0)]:
                    runs += 1
            per_msg = 24 + (8 if led.split == '7-2x' else 0)
            extra = (n_msgs - 1) * per_msg + (runs - 1) * 6 * n_sym
            if mods:
                extra += len(mods) * (4 * (n_data_runs if led.symbol_mode != 'se6' else 1) +
                                      8 * (n_dmrs_runs if led.symbol_mode != 'se6' else 1))
            tot += extra
    cache[key] = tot
    return tot


def _sym_runs(syms):
    out = []
    for s in sorted(syms):
        if out and s == out[-1][-1] + 1:
            out[-1].append(s)
        else:
            out.append([s])
    return out


def payload_bytes(st, split, qs_by_prb, w_by_prg=None):
    """配置相关、在任何合法账本中都必然出现的净荷字节（I/Q 与 udCompParam；7-2x 另加每个权值至少下发一次）。"""
    n_data, n_dmrs = len(st.data_syms), len(st.tmpl.dmrs)
    tot = 0
    for b, q in enumerate(qs_by_prb):
        g = st.prg_of(b)
        n_e = len(st.act_ant(g)) if split == '7-1' else C.U * len(st.act_ru(g))
        tot += n_e * (n_data * prb_bytes(q, 'data', st.qm) + n_dmrs * prb_bytes(q, 'dmrs', st.qm))
    if split == '7-2x':
        for g, w in enumerate(w_by_prg):
            tot += C.U * len(st.act_ru(g)) * bundle_payload(w)
    return tot


# ---------------------------------------------------------------- 打分

class Score:
    """一个状态、一个切分的估计侧打分缓存（选码样本 + 冻结功率样本 + 验证集冻结的裕度）。
    候选打分（搜索用）：SE 在候选自身的 c 下真实编解码；7-1 的功率比取 c²·比(1) 的近似，7-2x 的功率按真实重编码的 Ŵ(c)
    用二次型复核。精确复打分（exact）在 c 下真实重编码，复核冻结功率样本上的功率（7-1 必要时收缩 c）并重算 SE；
    搜索中凡是改进当前最优的组合、以及所有固定策略与闭式的最终解都经精确复打分。"""

    def __init__(self, st, split, margin, se_margin=None):
        self.st, self.split, self.margin = st, split, margin
        self.se_margin = se_margin or {}
        self.S = st.layer_grid('sel')[0]
        self.r1, self.sec, self.delta, self.shat, self.Wc, self.x1c = {}, {}, {}, {}, {}, {}

    def dse(self, qmap, wmap):
        """组合的相对 SE 裕度：所用（IQ 配置[, 权值配置]）对的验证集相对裕度的最大值（缺省 0），要求 SE ≥ T·(1 + 裕度)。"""
        st = self.st
        vals = [0.0]
        for b in range(st.B):
            qa = qmap[b] if isinstance(qmap, (list, tuple)) else qmap
            qs = list(qa.values()) if isinstance(qa, dict) else [qa]
            if self.split == '7-1':
                vals += [self.se_margin.get(str(q), 0.0) for q in qs]
            else:
                wa = wmap[st.prg_of(b)] if isinstance(wmap, (list, tuple)) else wmap
                ws = list(wa.values()) if isinstance(wa, dict) else [wa]
                vals += [self.se_margin.get(str((q, w)), 0.0) for q in qs for w in ws]
        return max(vals)

    def lim(self, qs):
        flat = []
        for qa in qs:
            flat += list(qa.values()) if isinstance(qa, dict) else [qa]
        return 1.0 - max(self.margin.get(str(q), 0.0) for q in flat)

    def Sdata(self, b, S=None):
        S = self.S if S is None else S
        return C.data_cols(self.st, S[:, :, 12 * b:12 * b + 12].transpose(1, 0, 2))

    # 7-1 ------------------------------------------------------------
    def ratio1(self, q):
        k = str(q)
        if k not in self.r1:
            self.r1[k] = C.power71(self.st, q, [1.0] * self.st.n_prg)
        return self.r1[k]

    def recon71(self, b, qa, c, S=None):
        """qa：单一配置或 RU → 配置的 dict。返回 x̂ [n_sym, M, 12]、各组编码结果、理想 x。"""
        st = self.st
        S = self.S if S is None else S
        if not isinstance(qa, dict):
            return C.ant_recon(st, b, qa, S, c)
        x = C.ant_iq(st, b, S, c)
        xh = np.zeros_like(x)
        enc = {}
        act = st.act_ant(st.prg_of(b))
        for r, q in qa.items():
            ja = [j for j in act if j // C.K == r]
            if not ja:
                continue
            cod = C.ucodec(q, env2.P_MAX)
            xa = x[:, ja, :].transpose(1, 0, 2).reshape(len(ja), -1)
            rr = cod.roundtrip(xa, 12)
            xh[:, ja, :] = rr['x_hat'].reshape(len(ja), x.shape[0], 12).transpose(1, 0, 2)
            enc[r] = (ja, rr)
        return xh, enc, x

    def ratio_prg71(self, g, qas):
        st = self.st
        r = 0.0
        for b, qa in zip(st.groups[g], qas):
            for j in st.act_ant(g):
                q = qa if not isinstance(qa, dict) else qa[j // C.K]
                r = max(r, float(self.ratio1(q)[b, j]))
        return r

    def scale71(self, g, qas):
        r, lim = self.ratio_prg71(g, qas), self.lim(qas)
        return 1.0 if r <= lim else math.sqrt(lim / r) * (1 - 1e-6)

    def se71(self, b, qa, c):
        """候选打分的 SE：在候选自身的 c 下真实编解码（M3-A3 第一次运行中，x̂(c) ≈ c·x̂(1) 的近似在门限附近造成 1/40 的漏解）。"""
        k2 = (b, str(qa), round(c, 12))
        if k2 not in self.sec:
            xh, _, _ = self.recon71(b, qa, c)
            self.sec[k2] = C.se_prb(self.st, b, C.data_cols(self.st, xh), self.Sdata(b))
        return self.sec[k2]

    # 7-2x -----------------------------------------------------------
    def dlt(self, q):
        k = str(q)
        if k not in self.delta:
            self.delta[k] = C.layer_delta(self.st, q)
        return self.delta[k]

    def sh(self, q):
        k = str(q)
        if k not in self.shat:
            self.shat[k] = C.layer_recon(self.st, q, 'sel')[0]
        return self.shat[k]

    def weights(self, g, wa, c):
        """真实编码的 Ŵ（c 下），按 (g, wa, c) 缓存。"""
        key = (g, str(wa), round(c, 12))
        if key not in self.Wc:
            if isinstance(wa, dict):
                Wh = np.zeros((C.M, C.U), complex)
                enc = {}
                for r, w in wa.items():
                    if r not in self.st.act_ru(g):
                        continue
                    blk = (c * self.st.W[g][r * C.K:(r + 1) * C.K, :]).T / C.S_W
                    rr = C.wcodec(w).roundtrip(blk, C.K)
                    Wh[r * C.K:(r + 1) * C.K, :] = rr['x_hat'].reshape(C.U, C.K).T * C.S_W
                    enc[r] = rr
                self.Wc[key] = (Wh, enc)
            else:
                self.Wc[key] = C.enc_weights(self.st, g, wa, c)
        return self.Wc[key]

    def ratio_prg72(self, g, qs, Wh):
        return max(float(C.power72(Wh, self.dlt(q)[b]).max()) for b, q in zip(self.st.groups[g], qs))

    def scale72(self, g, qs, wa):
        """候选打分：c 由 Ŵ(1) 的比值按 c² 缩放给出初值，然后在 c 下真实重编码权值、用二次型复核功率，
        超限时收缩（最多 6 次）。返回 (c, Ŵ(c), 比值, 可行)，Ŵ 为真实重编码结果。"""
        W1, _ = self.weights(g, wa, 1.0)
        r1, lim = self.ratio_prg72(g, qs, W1), self.lim(qs)
        if r1 <= lim:
            return 1.0, W1, r1, True
        c = math.sqrt(lim / r1) * (1 - 1e-6)
        for it in range(8):                      # M3-03 起：第 8 次只复核不再收缩，返回同一轮的 c、Ŵ 与比值
            Wh, _ = self.weights(g, wa, c)
            r = self.ratio_prg72(g, qs, Wh)
            if r <= lim or it == 7:
                break
            c = c * math.sqrt(lim / r) * (1 - 1e-6 * 4 ** it)
        return c, Wh, r, bool(r <= lim)

    def se72(self, b, q, Wh, key):
        k = (b, str(q), key)
        if k not in self.sec:
            sh = self.sh(q)
            xh = np.einsum('ju,usk->sjk', Wh, sh[:, :, 12 * b:12 * b + 12])
            self.sec[k] = C.se_prb(self.st, b, C.data_cols(self.st, xh), self.Sdata(b))
        return self.sec[k]

    # 精确复打分 -------------------------------------------------------
    def exact(self, qmap, wmap, cs):
        """在给定 c 下真实重编码：复核冻结功率样本上的比值（超过 1 − m 时按比值收缩 c，最多 6 次），
        再在选码样本上用真实重构算 SE。返回 (c 列表, 平均 SE, 功率可行, 逐 PRG 比值)。"""
        st = self.st
        cs_out, se, ok_all, rs = [], 0.0, True, []
        for g in range(st.n_prg):
            qas = [qmap[b] if isinstance(qmap, (list, tuple)) else qmap for b in st.groups[g]]
            lim = self.lim(qas)
            c = cs[g]
            for it in range(8):                  # M3-03 起：第 8 次只复核不再收缩（同一轮返回）
                if self.split == '7-1':
                    r = 0.0
                    for b, qa in zip(st.groups[g], qas):
                        cc = [1.0] * st.n_prg
                        cc[g] = c
                        P_, _ = C.power71_full(st, qa, cc, prbs=[b])      # 只算本 PRB（值与全算相同）
                        r = max(r, float(P_[b].max()))
                else:
                    wa = wmap[g] if isinstance(wmap, (list, tuple)) else wmap
                    Wh, _ = self.weights(g, wa, c)
                    r = self.ratio_prg72(g, [q for q in qas], Wh)
                if r <= lim or it == 7:
                    break
                c = c * math.sqrt(lim / r) * (1 - 1e-6 * 4 ** it)
            ok_all &= r <= lim
            rs.append(r)
            if self.split == '7-1':
                for b, qa in zip(st.groups[g], qas):
                    xh, _, _ = self.recon71(b, qa, c)
                    se += C.se_prb(st, b, C.data_cols(st, xh), self.Sdata(b))
            else:
                for b, q in zip(st.groups[g], qas):
                    sh = self.sh(q)
                    xh = np.einsum('ju,usk->sjk', Wh, sh[:, :, 12 * b:12 * b + 12])
                    se += C.se_prb(st, b, C.data_cols(st, xh), self.Sdata(b))
            cs_out.append(c)
        return cs_out, se / st.B, bool(ok_all), rs


def prg_candidates(sc, g, uniform_only=False, fam=None):
    """PRG g 的候选：(配置元组, 权值, c, SE 之和, 净荷字节)。"""
    st = sc.st
    out = []
    if sc.split == '7-1':
        fam = fam or C.IQ71
        combos = [(q,) * len(st.groups[g]) for q in fam] if uniform_only else list(itertools.product(fam, repeat=len(st.groups[g])))
        for qs in combos:
            c = sc.scale71(g, qs)
            se = sum(sc.se71(b, q, c) for b, q in zip(st.groups[g], qs))
            d = max([0.0] + [sc.se_margin.get(str(q), 0.0) for q in qs])
            out.append(dict(qs=qs, w=None, c=c, se=se, ok=True, d=d))
        return out
    fam_q, fam_w = fam if fam else (C.IQ72, C.W72)
    qcombos = [(q,) * len(st.groups[g]) for q in fam_q] if uniform_only else list(itertools.product(fam_q, repeat=len(st.groups[g])))
    for qs in qcombos:
        for w in fam_w:
            c, Wh, r, ok = sc.scale72(g, qs, w)
            key = (g, str(w), round(c, 12), 'approx')
            se = sum(sc.se72(b, q, Wh, key) for b, q in zip(st.groups[g], qs))
            d = max([0.0] + [sc.se_margin.get(str((q, w)), 0.0) for q in qs])
            out.append(dict(qs=qs, w=w, c=c, se=se, ok=ok, d=d))
    return out


def search(sc, led, cands, T, uniform=False):
    """一个或两个 PRG：枚举 PRG 候选（对），按下界（净荷 + 配置无关的必有头）排序；逐个加结构项（多出的消息与段），
    结构下界仍低于已知最优时用快路径账本精算，改进最优者再做精确复打分；净荷下界 ≥ 已知最优时停止（证书）。
    uniform=True 时只取各 PRG 同一配置的组合。"""
    st = sc.st
    n_g = len(cands)
    if n_g not in (1, 2):
        raise ValueError('search 只支持 1 或 2 个 PRG（B = 1 或 4、PRG = 2）')

    def pay_g(g, x):
        n_data, n_dmrs = len(st.data_syms), len(st.tmpl.dmrs)
        tot = 0
        for b, q in zip(st.groups[g], x['qs']):
            n_e = len(st.act_ant(g)) if sc.split == '7-1' else C.U * len(st.act_ru(g))
            tot += n_e * (n_data * prb_bytes(q, 'data', st.qm) + n_dmrs * prb_bytes(q, 'dmrs', st.qm))
        if sc.split == '7-2x':
            tot += C.U * len(st.act_ru(g)) * bundle_payload(x['w'])
        return tot
    arr = []
    for g, cg in enumerate(cands):
        arr.append(dict(se=np.array([x['se'] for x in cg]), ok=np.array([x['ok'] for x in cg]),
                        d=np.array([x['d'] for x in cg]), pay=np.array([pay_g(g, x) for x in cg])))
    oh = led.oh_min()
    if n_g == 1:
        a0 = arr[0]
        se_t, ok_t, dmax, lb = a0['se'], a0['ok'], a0['d'], a0['pay'] + oh
        feas = (se_t >= st.B * T * (1 + dmax) - TOL) & ok_t
        idx = [(i,) for i in np.flatnonzero(feas)]
        lbv = lb[feas]
    else:
        a0, a1 = arr
        dmax2 = np.maximum(a0['d'][:, None], a1['d'][None, :])
        feas = (a0['se'][:, None] + a1['se'][None, :] >= st.B * T * (1 + dmax2) - TOL) & a0['ok'][:, None] & a1['ok'][None, :]
        if uniform:
            same = np.array([[x['qs'][0] == y['qs'][0] and x['w'] == y['w'] for y in cands[1]] for x in cands[0]])
            feas &= same
        lb2 = a0['pay'][:, None] + a1['pay'][None, :] + oh
        idx = [tuple(t) for t in np.argwhere(feas)]
        lbv = lb2[feas]
    n_space = int(np.prod([len(c) for c in cands]))
    if len(idx) == 0:
        return None, dict(n_feasible=0, n_eval=0, n_exact=0, n_rejected=0, n_scan=0, certified=True, lb_min=None,
                          n_space=n_space)
    order = np.argsort(lbv, kind='stable')
    best, best_b, n_eval, n_exact, n_rejected, n_scan = None, None, 0, 0, 0, 0
    for k in order:
        ij = idx[k]
        lbk = float(lbv[k])
        if best_b is not None and lbk >= best_b:
            break
        n_scan += 1
        xs = [cands[g][ij[g]] for g in range(n_g)]
        qmap = [q for x in xs for q in x['qs']]
        wmap = None if sc.split == '7-1' else [x['w'] for x in xs]
        dm = max(x['d'] for x in xs)
        lb_full = lbk + (struct_extra(led, qmap, wmap) if st.B == 4 else 0)
        if best_b is not None and lb_full >= best_b:
            continue
        b_ = led.bytes(qmap, wmap)
        n_eval += 1
        if b_ < lb_full:
            raise AssertionError('快路径字节低于下界：下界不成立')
        if best_b is None or b_ < best_b:
            cs, se_x, okx, _ = sc.exact(qmap, wmap, [x['c'] for x in xs])
            n_exact += 1
            if okx and se_x >= T * (1 + dm) - TOL:
                best_b, best = b_, dict(qmap=qmap, wmap=wmap, c=cs, se=se_x, bytes=int(b_),
                                        se_approx=float(sum(x['se'] for x in xs)) / st.B, se_margin=float(dm))
            else:
                n_rejected += 1
    info = dict(n_feasible=int(len(idx)), n_eval=n_eval, n_exact=n_exact, n_rejected=n_rejected, n_scan=n_scan,
                certified=best is not None, lb_min=float(lbv.min()), n_space=n_space)
    return best, info


# ---------------------------------------------------------------- 固定策略与闭式

def fixed_eval(sc, led, qmap, wmap, exact=True):
    """固定配置（每 PRB/PRG 或 RU dict）在选码样本上的估计侧 SE 与预缩放、字节；exact=True 时用真实重编码复打分。"""
    st = sc.st
    cs, se = [], 0.0
    for g in range(st.n_prg):
        qas = [qmap[b] if isinstance(qmap, (list, tuple)) else qmap for b in st.groups[g]]
        if sc.split == '7-1':
            c = sc.scale71(g, qas)
            se += sum(sc.se71(b, qa, c) for b, qa in zip(st.groups[g], qas))
        else:
            wa = wmap[g] if isinstance(wmap, (list, tuple)) else wmap
            c, Wh, r, ok = sc.scale72(g, qas, wa)
            se += sum(sc.se72(b, q, Wh, (g, str(wa), round(c, 12), 'approx')) for b, q in zip(st.groups[g], qas))
        cs.append(c)
    res = dict(qmap=qmap, wmap=wmap, c=cs, se=se / st.B, bytes=int(led.bytes(qmap, wmap)), ok=True, se_approx=se / st.B)
    if exact:
        cs2, se2, ok2, _ = sc.exact(qmap, wmap, cs)
        res.update(c=cs2, se=se2, ok=ok2)
    return res


def closed_form(sc, led_dyn, T):
    """命题 3（studies/dynamic_split/propositions.md §3）：w_r = t + ½ log₂(g_r/a_r)，取整并限制在 4..12，t 全网一个标量。
    7-1：g_r = Σ_{b,u} |∂SE/∂D_bu| Σ_{m∈S_r(b)} |ĥ_um|² P_m，a_r = 336·Σ_b n_r(b)；IQ 用 BFP w_r。
    7-2x：层符号用调制压缩，权值 BFP b_r；g'_r 计其他 UE 波束经 RU r 的泄漏 Σ|ĥ_um|² Σ_{v≠u}|W_mv|²，a'_r = 2·K·U·（所载 PRG 数）
    （SE 11 按固定 profile 发全部 K 个 TRX）。t 在 2..14 以 0.25 为步长扫描，取达到 T 的最少字节解。"""
    st = sc.st
    Hh = st.D['Hh']
    gr, ar = {}, {}
    for b in range(st.B):
        g = st.prg_of(b)
        G = Hh[b] @ st.W[g]
        S_ = np.abs(np.diag(G)) ** 2
        I_ = np.sum(np.abs(G) ** 2, axis=1) - S_
        dsd = S_ / ((I_ + st.s2) * (I_ + st.s2 + S_) * math.log(2))          # |∂SE/∂D|，每 UE
        Pm = np.sum(np.abs(st.W[g]) ** 2, axis=1)                             # 天线功率
        for r in range(C.N_RU):
            ant = [j for j in range(r * C.K, (r + 1) * C.K) if st.masks[g][j]]
            if not ant:
                continue
            if sc.split == '7-1':
                val = float(np.sum(dsd[:, None] * np.abs(Hh[b][:, ant]) ** 2 * Pm[ant][None]))
                gr[r] = gr.get(r, 0.0) + val
                ar[r] = ar.get(r, 0.0) + 336 * len(ant)
            else:
                Wa = np.abs(st.W[g][ant]) ** 2                                # [n, U]
                leak = Wa.sum(1)[None, :] - Wa.T                              # Σ_{v≠u}|W_mv|² [U, n]
                val = float(np.sum(dsd[:, None] * np.abs(Hh[b][:, ant]) ** 2 * leak))
                gr[r] = gr.get(r, 0.0) + val
                if b == st.groups[g][0]:
                    ar[r] = ar.get(r, 0.0) + 2 * C.K * C.U
    rus = sorted(gr)
    x = {r: 0.5 * math.log2(max(gr[r], 1e-300) / ar[r]) for r in rus}
    med = float(np.median([x[r] for r in rus]))
    best, tried = None, []
    for t in np.arange(2.0, 14.01, 0.25):
        widths = {r: int(np.clip(np.round(t + x[r] - med), 4, 12)) for r in rus}
        if sc.split == '7-1':
            qa = {r: ('bfp', w) for r, w in widths.items()}
            res = fixed_eval(sc, led_dyn, qa, None, exact=False)
        else:
            wa = {r: ('bfp', w) for r, w in widths.items()}
            res = fixed_eval(sc, led_dyn, [('mod', 0)] * st.B, wa, exact=False)
        dm = sc.dse(res['qmap'], res['wmap'])
        tried.append(dict(res, t=float(t), widths=widths, se_margin=dm, attain=bool(res['se'] >= T * (1 + dm) - TOL)))
    # 近似达标者按字节升序做精确复打分，取第一个精确达标者
    seen = set()
    for cand in sorted([x for x in tried if x['attain']], key=lambda x: x['bytes']):
        k = str(cand['widths'])
        if k in seen:
            continue
        seen.add(k)
        cs, se_x, okx, _ = sc.exact(cand['qmap'], cand['wmap'], cand['c'])
        if okx and se_x >= T * (1 + cand['se_margin']) - TOL:
            best = dict(cand, c=cs, se=se_x, ok=okx)
            break
    return best, dict(g=gr, a=ar, med=med, n_t=len(tried))


# ---------------------------------------------------------------- 盲测复核

def recon_slot(sc, sol, S):
    """按解的配置与 c_g 在给定符号样本上重构发射信号。返回 (x̂ 逐 PRB [B][n_sym, M, 12]，账本净荷所需的编码结果)。"""
    st = sc.st
    xh_b, enc = [], {}
    if sc.split == '7-1':
        for b in range(st.B):
            g = st.prg_of(b)
            qa = sol['qmap'][b] if isinstance(sol['qmap'], (list, tuple)) else sol['qmap']
            xh, e, _ = sc.recon71(b, qa, sol['c'][g], S)
            xh_b.append(xh)
            act = st.act_ant(g)
            if isinstance(qa, dict):
                for r, (ja, rr) in e.items():
                    for a, j in enumerate(ja):
                        enc[(j, b)] = (None if rr['param'] is None else rr['param'][a], rr['iq'][a])
            elif e is not None:
                for a, j in enumerate(act):
                    enc[(j, b)] = (None if e['param'] is None else e['param'][a], e['iq'][a])
        return xh_b, enc
    shat = {}
    for q in set(sol['qmap']):
        shat[q] = layer_recon_on(st, q, S)
    Whs, benc = [], {}
    for g in range(st.n_prg):
        wa = sol['wmap'][g] if isinstance(sol['wmap'], (list, tuple)) else sol['wmap']
        Wh, e = sc.weights(g, wa, sol['c'][g])
        Whs.append(Wh)
        for r, rr in e.items():
            benc[(g, r)] = rr
    for b in range(st.B):
        q = sol['qmap'][b]
        sh, rr = shat[q]
        xh_b.append(np.einsum('ju,usk->sjk', Whs[st.prg_of(b)], sh[:, :, 12 * b:12 * b + 12]))
        for u in range(C.U):
            if q[0] == 'mod':
                enc[(u, b)] = (None, rr[u]['iq'][:, 12 * b:12 * b + 12])
            else:
                iq = rr['iq'].reshape(C.U, -1, st.B, 12, 2)[u, :, b]
                par = None if rr['param'] is None else rr['param'].reshape(C.U, -1, st.B)[u, :, b]
                enc[(u, b)] = (par, iq)
    enc['bfw'] = benc
    return xh_b, enc


def layer_recon_on(st, q, S):
    """在给定的层网格（复核样本）上做层符号编解码；调制压缩需要该样本的逐 RE 星座信息。"""
    S_, width, unit, data, occ = st.layer_grid('chk')
    if S is not S_:
        raise ValueError('layer_recon_on 只用于复核样本')
    if q[0] == 'mod':
        mc = C.ucodec(q, 1.0)
        out = np.zeros_like(S)
        rr = {}
        for u in range(C.U):
            r = mc.roundtrip(S[u], width[u], unit[u], width[u].max(axis=1, keepdims=True).clip(min=1))
            out[u] = r['x_hat']
            rr[u] = r
        return out, rr
    cod = C.ucodec(q, 1.0)
    r = cod.roundtrip(S.reshape(C.U * S.shape[1], -1), 12)
    return r['x_hat'].reshape(S.shape), r


def indep_power(sc, sol, n=128):
    """独立符号流（基种子 194，n 个 slot）上逐 PRB、逐天线的功率比，返回最大比与逐 slot 比值的标准误。"""
    st = sc.st
    if sc.split == '7-1':
        import warnings
        cache, worst, se_w = {}, 0.0, 0.0
        use = {}
        for b in range(st.B):
            qa = sol['qmap'][b] if isinstance(sol['qmap'], (list, tuple)) else sol['qmap']
            use.setdefault(str(qa), (qa, []))[1].append(b)
        for b in range(st.B):
            qa = sol['qmap'][b] if isinstance(sol['qmap'], (list, tuple)) else sol['qmap']
            k = str(qa)
            if k not in cache:
                cache[k] = C.power71_full(st, qa, list(sol['c']), n, 'ind', prbs=use[k][1])   # 只算用该配置的 PRB
            P_, per = cache[k]
            j = int(np.argmax(P_[b]))
            if P_[b, j] > worst:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    sd = float(np.nanstd(per[:, b, j], ddof=1))
                worst, se_w = float(P_[b, j]), sd / math.sqrt(n)
        return worst, se_w, n
    dl = {}
    for q in set(sol['qmap']):
        dl[q] = C.layer_delta(st, q, n, 'ind')
    worst, se_w = 0.0, 0.0
    for g in range(st.n_prg):
        wa = sol['wmap'][g] if isinstance(sol['wmap'], (list, tuple)) else sol['wmap']
        Wh, _ = sc.weights(g, wa, sol['c'][g])
        for b in st.groups[g]:
            r = float(C.power72(Wh, dl[sol['qmap'][b]][b]).max())
            worst = max(worst, r)
    return worst, None, n


def full_ledger(sc, sol, enc, profile=P0, static=False, symbol_mode='messages'):
    """用复核样本的真实编码整数构造完整序列化账本，逐帧用 parse3 独立解析；返回 (完整字节, 逐帧位差最大值, 快路径字节)。"""
    st = sc.st
    led = Ledger(st, sc.split, profile, symbol_mode, static)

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
    total, worst = 0, 0.0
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
            stat = comp_of(q0, 'data', st.qm) if q0 is not None and q0[0] != 'mod' else None
        res = L.build_slot(sts, st.B, st.prg, st.tmpl, profile, sc.split, static=stat, symbol_mode=symbol_mode)
        cfg = dict(vlan=profile.vlan, static_comp=(stat.meth, stat.width) if stat else None, udcomplen=profile.udcomplen,
                   n_trx=C.K, min_payload=profile.min_payload)
        for f in res.frames:
            cnt, _ = Q.parse_frame(f['bytes'], cfg)
            worst = max(worst, abs(sum(cnt.values()) - 8 * f['record']['frame_bytes']))
        total += res.totals['frame_bytes']
    return total, worst, led.bytes(sol['qmap'], sol['wmap'])


def blind(sc, sol, T, static=False, n_ind=128):
    st = sc.st
    S = st.layer_grid('chk')[0]
    xh_b, enc = recon_slot(sc, sol, S)
    se_e = se_t = 0.0
    for b in range(st.B):
        Sd = C.data_cols(st, S[:, :, 12 * b:12 * b + 12].transpose(1, 0, 2))
        xd = C.data_cols(st, xh_b[b])
        se_e += C.se_prb(st, b, xd, Sd, 'est')
        se_t += C.se_prb(st, b, xd, Sd, 'true')
    se_e, se_t = se_e / st.B, se_t / st.B
    pmax, pse, n = indep_power(sc, sol, n_ind)
    full, bitdiff, fast = full_ledger(sc, sol, enc, static=static)
    return dict(se_est=se_e, se_true=se_t, attain_est=bool(se_e >= T - TOL), attain_true=bool(se_t >= T - TOL),
                power_max_ratio=pmax, power_se=pse, power_n_slots=n, power_ok=bool(pmax <= 1 + 1e-6),
                bytes_full=int(full), bytes_fast=int(fast), parse_bit_diff=float(bitdiff))


# ---------------------------------------------------------------- 一个状态

def solve_state_all(st, split, margin, val_choice, profiles=True, do_blind=True, se_margin=None):
    sc = Score(st, split, margin, se_margin)
    led = Ledger(st, split, P0)
    led_s = Ledger(st, split, P0, static=True)
    T = st.T
    out, tim = {}, {}
    t0 = time.perf_counter()
    uni_c = [prg_candidates(sc, g, uniform_only=True) for g in range(st.n_prg)]
    t_uni_score = time.perf_counter() - t0
    t0 = time.perf_counter()
    uni, uni_info = search(sc, led, uni_c, T, uniform=True)
    t_uni_search = time.perf_counter() - t0
    t0 = time.perf_counter()
    cands = [prg_candidates(sc, g) for g in range(st.n_prg)]
    t_all_score = time.perf_counter() - t0
    t0 = time.perf_counter()
    per, per_info = search(sc, led, cands, T)
    t_per_search = time.perf_counter() - t0
    hq = HIGH[split]
    high = fixed_eval(sc, led, [hq if split == '7-1' else hq[0]] * st.B, None if split == '7-1' else [hq[1]] * st.n_prg)

    def finish(name, sol, info, fallback_ok=True, t=None):
        fb = False
        if sol is None:
            sol, fb = high, True
        sol = dict(sol)
        sol.update(fallback=fb, attain_score=bool(sol['se'] >= T - TOL), info=info)
        if t is not None:
            tim[name] = t
        out[name] = sol

    bfp9 = ('bfp', 9)
    t0 = time.perf_counter()
    fs = fixed_eval(sc, led_s, [bfp9] * st.B, None if split == '7-1' else [bfp9] * st.n_prg)
    finish('static_bfp9', fs, None, t=time.perf_counter() - t0)
    t0 = time.perf_counter()
    fd = fixed_eval(sc, led, [bfp9] * st.B, None if split == '7-1' else [bfp9] * st.n_prg)
    finish('dyn_bfp9', fd, None, t=time.perf_counter() - t0)
    if split == '7-2x':
        t0 = time.perf_counter()
        fm = fixed_eval(sc, led, [('mod', 0)] * st.B, [bfp9] * st.n_prg)
        finish('mod_bfp9', fm, None, t=time.perf_counter() - t0)
    vq, vw = val_choice
    t0 = time.perf_counter()
    vstatic = vq[0] != 'mod'
    fv = fixed_eval(sc, led_s if vstatic else led, [vq] * st.B, None if split == '7-1' else [vw] * st.n_prg)
    finish('val_static', fv, None, t=time.perf_counter() - t0)
    finish('uniform_opt', uni, uni_info, t=t_uni_score + t_uni_search)
    if per is not None and uni is not None and per['bytes'] > uni['bytes']:
        raise AssertionError('逐 PRB 的最优字节高于统一配置：搜索域应包含统一配置')
    finish('per_prb', per, per_info, t=t_all_score + t_per_search)
    t0 = time.perf_counter()
    cf, cf_info = closed_form(sc, led, T)
    finish('closed_form', cf, dict(cf_info, g={str(k): v for k, v in cf_info['g'].items()},
                                   a={str(k): v for k, v in cf_info['a'].items()}), t=time.perf_counter() - t0)
    # 盲测
    if do_blind:
        for name, sol in out.items():
            t0 = time.perf_counter()
            bl = blind(sc, sol, T, static=name in ('static_bfp9',) or (name == 'val_static' and vstatic))
            sol['blind'] = bl
            tim[name] = tim.get(name, 0.0) + (time.perf_counter() - t0)
    # profile 敏感性：同一打分缓存，只换账本与搜索
    prof = {}
    if profiles:
        for pname in ('SE6', 'noconcat', 'min68', 'resend'):
            pr = PROFILES[pname]
            lp = Ledger(st, split, pr, symbol_mode='se6' if pname == 'SE6' else 'messages')
            lps = Ledger(st, split, pr, symbol_mode='se6' if pname == 'SE6' else 'messages', static=True)
            u2, _ = search(sc, lp, uni_c, T, uniform=True)
            p2, _ = search(sc, lp, cands, T)
            prof[pname] = dict(
                static_bfp9=lps.bytes([bfp9] * st.B, None if split == '7-1' else [bfp9] * st.n_prg),
                dyn_bfp9=lp.bytes([bfp9] * st.B, None if split == '7-1' else [bfp9] * st.n_prg),
                uniform_opt=None if u2 is None else u2['bytes'], per_prb=None if p2 is None else p2['bytes'],
                high=lp.bytes([hq if split == '7-1' else hq[0]] * st.B, None if split == '7-1' else [hq[1]] * st.n_prg))
            if split == '7-2x':
                prof[pname]['mod_bfp9'] = lp.bytes([('mod', 0)] * st.B, [bfp9] * st.n_prg)
    # 代理（加性失真）对照：统一候选上的代理 SE 与真实编解码 SE（估计侧、选码样本）
    proxy = proxy_eval(sc, uni_c, margin.get('__rho__', {}))
    if split == '7-1':
        n_eaxc = int(sum(1 for j in range(C.M) if any(st.masks[g][j] for g in range(st.n_prg))))
    else:
        n_eaxc = int(C.U * sum(1 for r in range(C.N_RU) if any(st.masks[g][r * C.K:(r + 1) * C.K].any() for g in range(st.n_prg))))
    return dict(strategies={k: _clean(v) for k, v in out.items()}, timing=tim, profiles=prof, proxy=proxy,
                n_cand=[len(c) for c in cands], ideal_se=ideal_se(sc), high=_clean(high), n_eaxc=n_eaxc)


def ideal_se(sc):
    st = sc.st
    se = 0.0
    for b in range(st.B):
        xh, _, _ = C.ant_recon(st, b, 'ideal', sc.S, 1.0) if sc.split == '7-1' else (None, None, None)
        if sc.split == '7-2x':
            xh = np.einsum('ju,usk->sjk', st.W[st.prg_of(b)], sc.S[:, :, 12 * b:12 * b + 12])
        se += C.se_prb(st, b, C.data_cols(st, xh), sc.Sdata(b))
    return se / st.B


def proxy_eval(sc, uni_c, rho):
    """加性失真代理：7-1 为逐天线独立噪声 ρ_q·P_j；7-2x 为层噪声 ρ_q 经有效信道传播加权值误差 ρ_w。
    与同一候选的真实编解码 SE 比较。rho 为验证集拟合值（缺省时跳过）。"""
    if not rho:
        return None
    st = sc.st
    out = []
    for g_c in [uni_c[0]]:
        for x in g_c:
            q = x['qs'][0]
            key_q = str(q)
            if key_q not in rho:
                continue
            se_p = 0.0
            for g in range(st.n_prg):
                c = [y for y in uni_c[g] if y['qs'][0] == q and y['w'] == x['w']][0]['c']
                for b in st.groups[g]:
                    H = st.D['Hh'][b]
                    W = c * st.W[g]
                    G = H @ W
                    S_ = np.abs(np.diag(G)) ** 2
                    I_ = np.sum(np.abs(G) ** 2, axis=1) - S_
                    if sc.split == '7-1':
                        Pj = np.sum(np.abs(W) ** 2, axis=1)
                        D_ = rho[key_q] * np.sum(np.abs(H) ** 2 * Pj[None], axis=1)
                    else:
                        rw = rho.get(str(x['w']), 0.0)
                        D_ = rho[key_q] * np.sum(np.abs(G) ** 2, axis=1) + rw * np.sum(np.abs(H) ** 2 @ (np.abs(W) ** 2), axis=1)
                    se_p += float(np.sum(np.log2(1 + S_ / (I_ + D_ + st.s2))))
            se_p /= st.B
            real = (x['se'] + [y for y in uni_c[1] if y['qs'][0] == q and y['w'] == x['w']][0]['se']) / st.B
            out.append(dict(q=q, w=x['w'], proxy=se_p, real=real))
    return out


def _clean(sol):
    o = {}
    for k, v in sol.items():
        if k in ('qmap', 'wmap') and isinstance(v, dict):
            o[k] = {str(a): b for a, b in v.items()}
        elif k == 'widths' and isinstance(v, dict):
            o[k] = {str(a): b for a, b in v.items()}
        else:
            o[k] = v
    return o


# ---------------------------------------------------------------- 作业与阶段

def act_job(d):
    cm.single_thread()
    return activations(d)


def test_job(args):
    item, margins, choices, flags = args
    cm.single_thread()
    import torch
    torch.set_num_threads(1)
    d, n = item['layout'], item['noise']
    st = C.State(d, n, [np.array([(int(k) >> j) & 1 for j in range(C.M)], bool) for k in item['masks']], item['T'],
                 qm=flags.get('qm', 6))
    row = dict(layout=d, noise=n, T=item['T'], se_max=item.get('se_max'), tag=item.get('tag'))
    t0 = time.perf_counter()
    for split in ('7-1', '7-2x'):
        row[split] = solve_state_all(st, split, margins[split], choices[split], profiles=flags.get('profiles', True),
                                     do_blind=flags.get('blind', True), se_margin=margins.get('__se__', {}).get(split))
        if flags.get('no_se_margin_too'):
            sc0 = Score(st, split, margins[split], {})
            led = Ledger(st, split, P0)
            uc = [prg_candidates(sc0, g, uniform_only=True) for g in range(st.n_prg)]
            ca = [prg_candidates(sc0, g) for g in range(st.n_prg)]
            u0, _ = search(sc0, led, uc, st.T, uniform=True)
            p0, _ = search(sc0, led, ca, st.T)
            extra = {}
            for name, sol in (('uniform_opt', u0), ('per_prb', p0)):
                if sol is None:
                    extra[name] = None
                    continue
                sol = dict(sol)
                sol['blind'] = blind(sc0, sol, st.T)
                extra[name] = _clean(sol)
            row[split]['no_se_margin'] = extra
    row['seconds'] = time.perf_counter() - t0
    return row


CF_BFP = [('bfp', w) for w in range(4, 13)]


def val1_job(args):
    """验证集第一遍（m = 0，无 SE 裕度）：
    - 功率裕度：每个 IQ 配置在打分缩放下的比值（冻结功率样本）与独立功率流（128 slot）的配对差；7-2x 用 16 位权值；
    - SE 裕度：每个统一配置（7-2x 为 IQ 与权值配置对）选码样本精确复打分 SE 与复核样本估计侧 SE 的配对差；
    - 代理拟合：编解码误差功率比（IQ）与权值误差功率比。
    配置族含闭式所需的 BFP 4–12。"""
    item, n_ind = args
    cm.single_thread()
    import torch
    torch.set_num_threads(1)
    d, n = item['layout'], item['noise']
    st = C.State(d, n, [np.array([(int(k) >> j) & 1 for j in range(C.M)], bool) for k in item['masks']], item['T'])
    out = {}
    S_chk = st.layer_grid('chk')[0]

    def chk_se(sc, sol):
        xh_b, _ = recon_slot(sc, sol, S_chk)
        se = 0.0
        for b in range(st.B):
            Sd = C.data_cols(st, S_chk[:, :, 12 * b:12 * b + 12].transpose(1, 0, 2))
            se += C.se_prb(st, b, C.data_cols(st, xh_b[b]), Sd, 'est')
        return se / st.B
    for split in ('7-1', '7-2x'):
        sc = Score(st, split, {})
        res = []
        if split == '7-1':
            fam = list(dict.fromkeys(C.IQ71 + CF_BFP))
            for f in fam:
                sol = fixed_eval(sc, Ledger(st, split), [f] * st.B, None)
                r_score = max(float(sc.ratio1(f)[b, j]) * sol['c'][st.prg_of(b)] ** 2
                              for b in range(st.B) for j in st.act_ant(st.prg_of(b)))
                pmax, pse, _ = indep_power(sc, sol, n_ind)
                res.append(dict(q=f, w=None, r_score=r_score, r_ind=pmax, se_ind=pse, evm2=codec_err(sc, f),
                                se_sel=sol['se'], se_chk=chk_se(sc, sol)))
        else:
            for q in C.IQ72:
                sol = fixed_eval(sc, Ledger(st, split), [q] * st.B, [('fx', 16)] * st.n_prg)
                r_score = 0.0
                for g in range(st.n_prg):
                    Wh, _ = sc.weights(g, ('fx', 16), sol['c'][g])
                    for b in st.groups[g]:
                        r_score = max(r_score, float(C.power72(Wh, sc.dlt(q)[b]).max()))
                pmax, _, _ = indep_power(sc, sol, n_ind)
                res.append(dict(q=q, w=('fx', 16), r_score=r_score, r_ind=pmax, evm2=codec_err(sc, q), kind='power'))
            for q in C.IQ72:
                for w in list(dict.fromkeys(C.W72 + CF_BFP)):
                    sol = fixed_eval(sc, Ledger(st, split), [q] * st.B, [w] * st.n_prg)
                    res.append(dict(q=q, w=w, se_sel=sol['se'], se_chk=chk_se(sc, sol), kind='se'))
            res.append(dict(weights={str(w): wcodec_err(sc, w) for w in dict.fromkeys(C.W72 + CF_BFP)}))
        out[split] = res
    return dict(layout=d, noise=n, res=out)


def codec_err(sc, q):
    st = sc.st
    if sc.split == '7-1':
        e = x = 0.0
        for b in range(st.B):
            xh, _, x0 = C.ant_recon(st, b, q, sc.S, 1.0)
            e += float(np.sum(np.abs(xh - x0) ** 2))
            x += float(np.sum(np.abs(x0) ** 2))
        return e / x
    S = sc.S
    sh = sc.sh(q)
    return float(np.sum(np.abs(sh - S) ** 2) / np.sum(np.abs(S) ** 2))


def wcodec_err(sc, w):
    st = sc.st
    e = x = 0.0
    for g in range(st.n_prg):
        Wh, _ = sc.weights(g, w, 1.0)
        e += float(np.sum(np.abs(Wh - st.W[g]) ** 2))
        x += float(np.sum(np.abs(st.W[g]) ** 2))
    return e / x


def val2_job(args):
    """验证集第二遍：用冻结裕度的统一候选（估计侧打分 + 复核样本的估计/真实达标 + 字节），选定静态配置。"""
    item, margins, se_margins = args
    cm.single_thread()
    import torch
    torch.set_num_threads(1)
    d, n = item['layout'], item['noise']
    st = C.State(d, n, [np.array([(int(k) >> j) & 1 for j in range(C.M)], bool) for k in item['masks']], item['T'])
    out = {}
    for split in ('7-1', '7-2x'):
        sc = Score(st, split, margins[split], se_margins[split])
        res = []
        fam = [(q, None) for q in C.IQ71] if split == '7-1' else [(q, w) for q in C.IQ72 for w in C.W72]
        for q, w in fam:
            static = q[0] != 'mod'
            sol = fixed_eval(sc, Ledger(st, split, static=static), [q] * st.B, None if w is None else [w] * st.n_prg)
            S = st.layer_grid('chk')[0]
            xh_b, _ = recon_slot(sc, sol, S)
            se_e = se_t = 0.0
            for b in range(st.B):
                Sd = C.data_cols(st, S[:, :, 12 * b:12 * b + 12].transpose(1, 0, 2))
                xd = C.data_cols(st, xh_b[b])
                se_e += C.se_prb(st, b, xd, Sd, 'est')
                se_t += C.se_prb(st, b, xd, Sd, 'true')
            res.append(dict(q=q, w=w, bytes=sol['bytes'], score_attain=bool(sol['se'] >= st.T - TOL) and sol['ok'],
                            chk_est=bool(se_e / st.B >= st.T - TOL), chk_true=bool(se_t / st.B >= st.T - TOL)))
        out[split] = res
    return dict(layout=d, noise=n, res=out)


# ---------------------------------------------------------------- 阶段

def load_frozen():
    if sha256(FROZEN) != FROZEN_SHA:
        raise ValueError('冻结输入的 SHA-256 不符')
    return json.loads(FROZEN.read_text())


def state_items(act, layouts, key='act'):
    items = []
    for d in layouts:
        for n in NOISES:
            a = act[str(d)][str(n)]
            items.append(dict(layout=d, noise=n, T=a['T'], se_max=a['se_max'], feasible=a['feasible'],
                              masks=a[key], fallback_exact=a.get('fallback_exact')))
    return items


def phase_act(a, run):
    lays = list(range(300, 700))
    with ProcessPoolExecutor(a.workers) as ex:
        res = dict(ex.map(act_job, lays, chunksize=2))
    act = {str(d): v for d, v in res.items()}
    run.save_json('act.json', act)
    fz = load_frozen()
    mism_T = mism_m = 0
    n = 0
    for it in fz['states']:
        v = act[str(it['layout'])][str(it['noise_dbm'])]
        n += 1
        mism_T += int(v['T'] != it['T'])
        if it['greedy_back']['found']:
            mism_m += int(v['gb'] != [int(k) for k in it['greedy_back']['masks']])
        else:
            mism_m += int(v['gb'] is not None)
    run.log('与冻结表逐状态核对：T 不一致', mism_T, '激活掩码不一致', mism_m, '/', n)
    cnt = dict(val_feasible=sum(act[str(d)][str(x)]['feasible'] for d in range(300, 500) for x in NOISES),
               test_feasible=sum(act[str(d)][str(x)]['feasible'] for d in range(500, 700) for x in NOISES),
               test_margin_gb=sum(act[str(d)][str(x)]['gb_margin'] is not None for d in range(500, 700) for x in NOISES),
               test_margin_exact=sum(act[str(d)][str(x)]['exact_margin'] is not None for d in range(500, 700) for x in NOISES),
               val_gb_missing=sum(act[str(d)][str(x)]['feasible'] and act[str(d)][str(x)]['gb'] is None
                                  for d in range(300, 500) for x in NOISES))
    run.log('计数', cnt)
    run.save_json('act_summary.json', dict(frozen_mismatch_T=mism_T, frozen_mismatch_masks=mism_m, n=n, **cnt))
    return mism_T == 0 and mism_m == 0


def phase_val1(a, run):
    act = json.loads((cm.RESULTS_DIR / a.act / 'act.json').read_text())
    items = [x for x in state_items(act, range(300, 500)) if x['feasible']]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(val1_job, [(x, 128) for x in items], chunksize=1))
    run.save_json('val1_rows.json', res)
    margins, se_m, rho, stats, se_stats = {}, {}, {}, {}, {}
    for split in ('7-1', '7-2x'):
        dl, ev, ew, ds = {}, {}, {}, {}
        for r in res:
            for x in r['res'][split]:
                if 'weights' in x:
                    for k, v in x['weights'].items():
                        ew.setdefault(k, []).append(v)
                    continue
                if 'r_ind' in x:
                    dl.setdefault(str(x['q']), []).append(x['r_ind'] - x['r_score'])
                    ev.setdefault(str(x['q']), []).append(x['evm2'])
                if 'se_chk' in x:
                    key = str(x['q']) if split == '7-1' else str((x['q'], x['w']))
                    ds.setdefault(key, []).append(x['se_sel'] - x['se_chk'])
        margins[split] = {k: float(max(0.0, np.quantile(v, 0.99))) for k, v in dl.items()}
        se_m[split] = {k: float(max(0.0, np.quantile(v, 0.99))) for k, v in ds.items()}
        rho[split] = {k: float(np.median(v)) for k, v in ev.items()}
        rho[split].update({k: float(np.median(v)) for k, v in ew.items()})
        stats[split] = {k: dict(n=len(v), q50=float(np.quantile(v, 0.5)), q99=float(np.quantile(v, 0.99)),
                                max=float(np.max(v))) for k, v in dl.items()}
        se_stats[split] = {k: dict(n=len(v), q50=float(np.quantile(v, 0.5)), q99=float(np.quantile(v, 0.99)),
                                   max=float(np.max(v))) for k, v in ds.items()}
    run.save_json('calibration.json', dict(margins=margins, se_margins=se_m, rho=rho, delta_stats=stats,
                                           se_delta_stats=se_stats, n_states=len(items), quantile=0.99, n_ind=128,
                                           n_pow=C.N_POW))
    run.log('裕度', json.dumps(margins, ensure_ascii=False))
    return True


def phase_val1r(a, run):
    """由 M3-V1 的原始行重新导出校准（只读）：SE 裕度改为相对口径 (SE_选码 − SE_复核)/T 的 99 分位，
    功率裕度与代理 ρ 与 M3-V1 相同。修订原因：绝对口径由 −90 dBm（T 中位数约 29）主导，在 −50 dBm（T 中位数约 0.4）
    时超过 T 本身；相对口径在各噪声档大致稳定（见 M3-V1r 的 by_noise 统计）。"""
    act = json.loads((cm.RESULTS_DIR / a.act / 'act.json').read_text())
    res = json.loads((cm.RESULTS_DIR / a.val1 / 'val1_rows.json').read_text())
    old = json.loads((cm.RESULTS_DIR / a.val1 / 'calibration.json').read_text())
    se_m, se_stats, by_noise = {}, {}, {}
    for split in ('7-1', '7-2x'):
        ds, dn = {}, {}
        for r in res:
            T = act[str(r['layout'])][str(r['noise'])]['T']
            for x in r['res'][split]:
                if 'se_chk' not in x:
                    continue
                key = str(tuple(x['q'])) if split == '7-1' else str((tuple(x['q']), tuple(x['w'])))
                ds.setdefault(key, []).append((x['se_sel'] - x['se_chk']) / T)
                dn.setdefault((key, r['noise']), []).append((x['se_sel'] - x['se_chk']) / T)
        se_m[split] = {k: float(max(0.0, np.quantile(v, 0.99))) for k, v in ds.items()}
        se_stats[split] = {k: dict(n=len(v), q50=float(np.quantile(v, 0.5)), q99=float(np.quantile(v, 0.99)),
                                   max=float(np.max(v))) for k, v in ds.items()}
        by_noise[split] = {f'{k}|{n}': float(np.quantile(v, 0.99)) for (k, n), v in dn.items()}
    cal = dict(old, se_margins=se_m, se_margin_form='relative: SE ≥ T·(1 + δ)', se_delta_stats=se_stats,
               se_delta_q99_by_noise=by_noise, derived_from=a.val1)
    run.save_json('calibration.json', cal)
    run.log('相对 SE 裕度（部分）', {s: dict(list(se_m[s].items())[:6]) for s in se_m})
    return True


def phase_val2(a, run):
    act = json.loads((cm.RESULTS_DIR / a.act / 'act.json').read_text())
    cal = json.loads((cm.RESULTS_DIR / a.val1 / 'calibration.json').read_text())
    items = [x for x in state_items(act, range(300, 500)) if x['feasible']]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(val2_job, [(x, cal['margins'], cal['se_margins']) for x in items], chunksize=1))
    run.save_json('val2_rows.json', res)
    choice, table = {}, {}
    for split in ('7-1', '7-2x'):
        agg = {}
        for r in res:
            for x in r['res'][split]:
                k = (tuple(x['q']), None if x['w'] is None else tuple(x['w']))
                g = agg.setdefault(k, dict(n=0, bytes=0.0, est=0, true=0, score=0))
                g['n'] += 1
                g['bytes'] += x['bytes']
                g['est'] += x['chk_est']
                g['true'] += x['chk_true']
                g['score'] += x['score_attain']
        rows = []
        for k, g in agg.items():
            rows.append(dict(q=list(k[0]), w=None if k[1] is None else list(k[1]), bytes_mean=g['bytes'] / g['n'],
                             est=g['est'] / g['n'], true=g['true'] / g['n'], score=g['score'] / g['n'], n=g['n']))
        ok = [x for x in rows if x['est'] >= 0.99 and x['true'] >= 0.95]
        pick = min(ok, key=lambda x: x['bytes_mean']) if ok else max(rows, key=lambda x: (x['est'], -x['bytes_mean']))
        choice[split] = [pick['q'], pick['w']]
        table[split] = sorted(rows, key=lambda x: x['bytes_mean'])
    run.save_json('choice.json', dict(choice=choice, table=table, rule='验证集复核样本估计达标 ≥ 99% 且真实达标 ≥ 95% 的统一配置中平均字节最少；'
                                                             '没有满足者时取估计达标最高'))
    run.log('静态选择', json.dumps(choice, ensure_ascii=False))
    return True


def phase_test(a, run):
    act = json.loads((cm.RESULTS_DIR / a.act / 'act.json').read_text())
    cal = json.loads((cm.RESULTS_DIR / a.val1 / 'calibration.json').read_text())
    ch = json.loads((cm.RESULTS_DIR / a.val2 / 'choice.json').read_text())['choice']
    choices = {s: (tuple(ch[s][0]), None if ch[s][1] is None else tuple(ch[s][1])) for s in ch}
    margins = {s: dict(cal['margins'][s], __rho__=cal['rho'][s]) for s in cal['margins']}
    margins['__se__'] = {} if a.no_se_margin else cal['se_margins']
    fz = load_frozen()
    noises = [int(x) for x in a.noises.split(',')]
    lays = range(a.first, a.last + 1)
    items, skipped = [], []
    for it in fz['states']:
        if it['layout'] not in lays or it['noise_dbm'] not in noises:
            continue
        if a.margin_act:
            v = act[str(it['layout'])][str(it['noise_dbm'])]
            if not it['exact_feasible']:
                skipped.append(dict(layout=it['layout'], noise=it['noise_dbm'], reason='zf_infeasible'))
                continue
            if v['act_margin'] is None:
                skipped.append(dict(layout=it['layout'], noise=it['noise_dbm'], reason='margin_infeasible'))
                continue
            masks = v['act_margin']
        else:
            if not it['exact_feasible']:
                skipped.append(dict(layout=it['layout'], noise=it['noise_dbm'], reason='zf_infeasible'))
                continue
            src = it['greedy_back'] if it['greedy_back']['found'] else it['exact']
            masks = src['masks']
        items.append(dict(layout=it['layout'], noise=it['noise_dbm'], T=it['T'], se_max=it['T'] / KAPPA, masks=masks,
                          tag='margin' if a.margin_act else 'main'))
    flags = dict(qm=a.qm, profiles=not a.no_profiles, blind=True, no_se_margin_too=a.with_no_margin)
    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(test_job, [(x, margins, choices, flags) for x in items], chunksize=1)):
            rows.append(r)
            if (i + 1) % 50 == 0:
                run.log(f'{i + 1}/{len(items)}，{time.perf_counter() - t0:.0f} s')
    run.save_json('rows.json', dict(rows=rows, skipped=skipped, margins=margins, choices={k: list(v) for k, v in choices.items()},
                                    flags=flags))
    run.log('完成', len(rows), '个状态，跳过', len(skipped), f'{time.perf_counter() - t0:.0f} s')
    return True


def main():
    cm.single_thread()
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=('act', 'val1', 'val1r', 'val2', 'test'), required=True)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--act', default='m3_act_20261129')
    ap.add_argument('--val1', default='m3_val1_20261129')
    ap.add_argument('--val2', default='m3_val2_20261129')
    ap.add_argument('--first', type=int, default=500)
    ap.add_argument('--last', type=int, default=699)
    ap.add_argument('--noises', default='-90,-80,-70,-60,-50')
    ap.add_argument('--qm', type=int, default=6)
    ap.add_argument('--margin-act', action='store_true')
    ap.add_argument('--no-profiles', action='store_true')
    ap.add_argument('--no-se-margin', action='store_true')
    ap.add_argument('--with-no-margin', action='store_true', help='另算不加 SE 裕度的统一 / 逐 PRB 解及其盲测')
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    name = {'act': 'm3_act', 'val1': 'm3_val1', 'val1r': 'm3_val1r', 'val2': 'm3_val2', 'test': 'm3_test'}[a.phase]
    run = cm.Run(name, vars(a), tag=a.tag)
    ok = {'act': phase_act, 'val1': phase_val1, 'val1r': phase_val1r, 'val2': phase_val2, 'test': phase_test}[a.phase](a, run)
    run.finish(bool(ok))


if __name__ == '__main__':
    main()
