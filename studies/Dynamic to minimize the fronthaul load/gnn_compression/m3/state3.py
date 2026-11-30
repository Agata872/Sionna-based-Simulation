"""M3 的状态输入与发射信号（M2-02 的 D05 冻结输入 → 帧账本、重构发射信号、功率与 SE）。

- 信道与 ZF 权值：只读复用 m2/env2（同一原始 CSI）与 m2/zf2.zf_weights。
  - 每个 PRG 用第一个 PRB 的 Ĥ 生成一个 W [M, U]，关闭天线的行为 0；固定 F = ZF。
- 层网格：codec3.layer_grid。
  - 数据 RE 用 qm 阶 QAM（M3-01 的冻结测试输入，M3-02 须另冻结逐状态 MCS）。
  - DMRS 用 Type 1，两个 CDM 组。
- 7-1（Cat A 代理）：
  - eAxC 为在任一 PRG 激活的天线，U-plane 只发该天线激活的 PRG。
  - x_j = Σ_u W_ju s_u（含 DMRS 符号）。
  - 天线流按 PRB 块压缩，标称功率 P_max。
- 7-2x（Cat B）：
  - eAxC 为活跃 RU 的 L = U 个层流，U-plane 只发该 RU 有激活天线的 PRG。
  - 层符号按 PRB 块压缩，或做调制压缩。
  - SE 11 的每个 bundle 为该 RU 该层的 K 个 TRX 权值，关闭天线为 0。发送前先除以 s_w = √P_max，变成 Q1.15 小数。
  - 发射信号 x̂ = Ŵ ŝ。
- 功率（D06，单位平均符号能量）：
  - 估计量：用独立估计样本（n_rep 个独立 slot 的数据 RE，经同一编码器）求比率估计 P̂_j = P_j^理想 · mean|x̂_j|² / mean|x_j|²。
    7-2x 的 P_j^理想 = Σ_u |ŵ_ju|²，即重构权值配单位功率层。
  - 超过 P_max·(1 + tol) 时，对该 PRG 的 W 共同乘 c_g = √(P_max / P̂_max)·(1 − 1e-7)，然后重新编码、重新估计，最多 4 轮。
  - 仍超限时标为不可行。
- SE：se3.se_state，只用数据 RE；估计侧 X = Ĥ，真实侧 X = H。
"""

import json
import math
import sys

import numpy as np

import common3 as cm
import codec3 as C3
import se3

sys.path.insert(0, str(cm.STUDY_DIR / 'm2'))
import env2  # noqa: E402
import zf2   # noqa: E402

FROZEN = cm.RESULTS_DIR / 'm2_d05_reeval_20261129' / 'full' / 'm3_frozen_inputs_d05.json'
M, K, U, B, PRG = 16, 4, 4, 4, 2
S_W = math.sqrt(env2.P_MAX)


def load_frozen():
    return json.loads(FROZEN.read_text())


def key_mask(key):
    return np.array([(int(key) >> j) & 1 for j in range(M)], bool)


def zf_W(Hh0, mask):
    W, c2, ok, _ = zf2.zf_weights(Hh0, mask[None], env2.P_MAX)
    if not ok[0]:
        raise ValueError('掩码秩不足')
    return W[0]


def state_inputs(item, method='greedy_back'):
    D = env2.drop(item['layout'], M, K, U, B, 0.0)
    groups = env2.prgs(B, PRG)
    sol = item[method]
    if not sol['found']:
        return None
    masks = [key_mask(k) for k in sol['masks']]
    Ws = [zf_W(D['Hh'][g[0]], m) for g, m in zip(groups, masks)]
    return dict(D=D, groups=groups, masks=masks, W=Ws, s2=env2.noise_mw(item['noise_dbm']), item=item, method=method)


def prb_prg(b):
    return b // PRG


def transmit(st, split, ucodec, bfwcodec=None, qm=8, rng=None, scale=None, tmpl=None):
    """生成一个 slot 的发射。ucodec：(meth, width) 或 'ideal'；bfwcodec（7-2x）：(meth, width) 或 'ideal'。
    scale：每个 PRG 的预缩放 c_g（None 为 1）。返回 dict(S, xhat [n_sym, M, n_sc], x [同], streams, bfw, data)。"""
    import ledger3 as L
    tmpl = tmpl or L.SlotTemplate()
    rng = rng or np.random.default_rng(0)
    S, width, unit, data, occ = C3.layer_grid(rng, U, B, tmpl, qm)
    c = np.ones(B // PRG) if scale is None else np.asarray(scale)
    Wg = [c[g] * st['W'][g] for g in range(B // PRG)]
    n_sym, n_sc = S.shape[1], S.shape[2]
    x = np.zeros((n_sym, M, n_sc), complex)
    for b in range(B):
        sl = slice(12 * b, 12 * b + 12)
        x[:, :, sl] = np.einsum('ju,usk->sjk', Wg[prb_prg(b)], S[:, :, sl])
    out = dict(S=S, data=data, occ=occ, x=x, width=width, unit=unit, Wg=Wg, c=c, tmpl=tmpl)
    if split == '7-1':
        act = [j for j in range(M) if any(st['masks'][g][j] for g in range(B // PRG))]
        xhat = np.zeros_like(x)
        enc = {}
        for j in act:
            prbs = [b for b in range(B) if st['masks'][prb_prg(b)][j]]
            sc = np.concatenate([np.arange(12 * b, 12 * b + 12) for b in prbs])
            if ucodec == 'ideal':
                xhat[:, j, sc] = x[:, j, sc]
                continue
            cod = C3.BlockCodec(ucodec[0], ucodec[1], env2.P_MAX)
            r = cod.roundtrip(x[:, j, sc], 12)
            xhat[:, j, sc] = r['x_hat']
            enc[j] = dict(prbs=prbs, **r)
        out.update(xhat=xhat, enc=enc, eaxc=act)
        return out
    # 7-2x
    rus = [r_ for r_ in range(M // K) if any(st['masks'][g][r_ * K:(r_ + 1) * K].any() for g in range(B // PRG))]
    shat = np.zeros_like(S)
    lenc = {}
    if ucodec == 'ideal':
        shat = S.copy()
    elif ucodec[0] == 4:
        mc = C3.ModCodec()
        for u in range(U):
            r = mc.roundtrip(S[u], width[u], unit[u], width[u].max(axis=1, keepdims=True).clip(min=1))
            shat[u] = r['x_hat']
            lenc[u] = r
    else:
        cod = C3.BlockCodec(ucodec[0], ucodec[1], 1.0)
        for u in range(U):
            r = cod.roundtrip(S[u], 12)
            shat[u] = r['x_hat']
            lenc[u] = r
    What = [np.zeros((M, U), complex) for _ in range(B // PRG)]
    benc = {}
    for g in range(B // PRG):
        for r_ in rus:
            blk = Wg[g][r_ * K:(r_ + 1) * K, :].T / S_W                # [U, K]，小数
            if bfwcodec == 'ideal':
                What[g][r_ * K:(r_ + 1) * K, :] = blk.T * S_W
                continue
            cod = C3.BlockCodec(bfwcodec[0], bfwcodec[1], 1.0, frac_q15=True)
            rr = cod.roundtrip(blk.reshape(U, K), K)
            What[g][r_ * K:(r_ + 1) * K, :] = rr['x_hat'].reshape(U, K).T * S_W
            benc[(g, r_)] = rr
    xhat = np.zeros_like(x)
    for b in range(B):
        sl = slice(12 * b, 12 * b + 12)
        xhat[:, :, sl] = np.einsum('ju,usk->sjk', What[prb_prg(b)], shat[:, :, sl])
    out.update(xhat=xhat, shat=shat, What=What, lenc=lenc, benc=benc, rus=rus)
    return out


def data_blocks(tx, st, which='est'):
    """按 PRB 取数据 RE：X [B, U, M]（Ĥ 或 H）、xhat [B, M, n]、S [B, U, n]。"""
    X = st['D']['Hh'] if which == 'est' else st['D']['H']
    syms = [s for s in tx['tmpl'].pdsch if s not in tx['tmpl'].dmrs]
    xh, Ss = [], []
    for b in range(B):
        sl = slice(12 * b, 12 * b + 12)
        xh.append(np.concatenate([tx['xhat'][s, :, sl] for s in syms], axis=1))
        Ss.append(np.concatenate([tx['S'][:, s, sl] for s in syms], axis=1))
    return X, np.array(xh), np.array(Ss)


def se(tx, st):
    out = {}
    for which in ('est', 'true'):
        X, xh, Ss = data_blocks(tx, st, which)
        out[which], out[f'{which}_prb'] = se3.se_state(X, xh, Ss, st['s2'])
    return out


def power(st, split, ucodec, bfwcodec, scale, qm=8, n_rep=16, seed=1):
    """逐 PRB、逐天线的辐射功率比率估计 P̂ [B, M]（mW）及其标准误（由各 slot 比值的离散度给出），
    用 n_rep 个独立 slot 的数据 RE（种子 [seed, rep]）。PRG 内各 PRB 可用不同 IQ 格式，所以逐 PRB 核算。"""
    num = np.zeros((n_rep, B, M))
    den = np.zeros((n_rep, B, M))
    ideal = np.zeros((B, M))
    for rep in range(n_rep):
        tx = transmit(st, split, ucodec, bfwcodec, qm, np.random.default_rng([seed, rep]), scale)
        syms = [s_ for s_ in tx['tmpl'].pdsch if s_ not in tx['tmpl'].dmrs]
        for b in range(B):
            sl = slice(12 * b, 12 * b + 12)
            g = prb_prg(b)
            xh = tx['xhat'][syms][:, :, sl]
            if split == '7-1':
                ref = tx['x'][syms][:, :, sl]
                ideal[b] = np.sum(np.abs(tx['Wg'][g]) ** 2, axis=1)
            else:
                ref = np.einsum('ju,usk->sjk', tx['What'][g], tx['S'][:, syms][:, :, sl])
                ideal[b] = np.sum(np.abs(tx['What'][g]) ** 2, axis=1)
            num[rep, b] = np.sum(np.abs(xh) ** 2, axis=(0, 2))
            den[rep, b] = np.sum(np.abs(ref) ** 2, axis=(0, 2))
    tot_d = den.sum(0)
    with np.errstate(invalid='ignore', divide='ignore'):
        ratio = np.where(tot_d > 0, num.sum(0) / np.where(tot_d > 0, tot_d, 1), 0.0)
        per = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    P = ideal * ratio
    if n_rep > 1:
        with np.errstate(invalid='ignore', divide='ignore'):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                sd = np.nanstd(per, axis=0, ddof=1)
        se = ideal * sd / math.sqrt(n_rep)
    else:
        se = np.zeros((B, M))
    return P, np.nan_to_num(se)


def prg_ratio(P):
    """每个 PRG 的最大比值 max_{b ∈ PRG, j} P̂_bj / P_max。"""
    return np.array([P[g * PRG:(g + 1) * PRG].max() / env2.P_MAX for g in range(B // PRG)])


def feasible_scale(st, split, ucodec, bfwcodec, qm=8, tol=1e-6, n_rep=16, seed=1, max_iter=16, target=1.0, scorer=None):
    """按 D06 在拟合样本（n_rep 个 slot，种子 seed）上求每个 PRG 的预缩放 c_g，即在编码前共同缩放该 PRG 的 W（或天线 IQ），
    使 max_{b ∈ PRG, j} P̂_bj ≤ target·P_max·(1 + tol)。
    量化使功率随 c 呈非单调台阶（权值 9 位尾数约 0.4% 一级），二分只给出可行候选，所以返回点的功率总是实测的：
      1) c = 1 评估；不可行的 PRG 按比值缩到 c·√(target/比值)；
      2) 至多 max_iter 次评估：尚无可行点的 PRG 再缩 1%，有可行下界与不可行上界的 PRG 取中点；
      3) 返回各 PRG 已知的最大可行 c（没有可行点的 PRG 取最后一次评估的 c）。若它与最后一次评估的 c 不同，
         则再评估一次（各 PRG 的功率只取决于自己的 c_g），所以返回的 c、P 恒等于 hist[-1] 那一轮。
    scorer：可注入的替代打分器 c → (P [B, M], se)，用于验收。返回 dict(c, P, se, hist, ok, iter)。"""
    n_g = B // PRG
    hist = []
    lim = target * (1 + tol)

    def ev(c):
        P, se = scorer(c) if scorer is not None else power(st, split, ucodec, bfwcodec, c, qm, n_rep, seed)
        r = prg_ratio(P)
        hist.append(dict(iter=len(hist), c=c.tolist(), max_ratio=r.tolist()))
        return P, se, r

    c = np.ones(n_g)
    P, se, r = ev(c)
    last = (c.copy(), P, se, r)
    if np.all(r <= lim):
        return dict(c=c, P=P, se=se, hist=hist, ok=True, iter=0)
    lo = np.where(r <= lim, c, np.nan)                        # 已知可行（取最大）
    hi = np.where(r <= lim, np.nan, c)                        # 已知不可行（取最小）
    cur = np.where(r <= lim, c, c * np.sqrt(target / r))
    for _ in range(max_iter):
        P, se, r = ev(cur)
        last = (cur.copy(), P, se, r)
        okg = r <= lim
        lo = np.where(okg & (np.isnan(lo) | (cur > np.nan_to_num(lo))), cur, lo)
        hi = np.where(~okg & (np.isnan(hi) | (cur < np.nan_to_num(hi, nan=np.inf))), cur, hi)
        gap = np.where(np.isnan(lo) | np.isnan(hi), np.inf, (hi - lo) / np.where(np.isnan(lo), 1.0, lo))
        if np.all(~np.isnan(lo) & ((gap < 1e-6) | np.isnan(hi))):
            break
        nxt = np.where(np.isnan(lo), cur * 0.99, np.where(np.isnan(hi), lo, 0.5 * (np.nan_to_num(lo) + np.nan_to_num(hi))))
        if np.array_equal(nxt, cur):
            break
        cur = nxt
    final = np.where(np.isnan(lo), last[0], lo)
    if not np.array_equal(final, last[0]):
        P, se, r = ev(final)
        last = (final.copy(), P, se, r)
    c, P, se, r = last
    return dict(c=c, P=P, se=se, hist=hist, ok=bool(np.all(r <= lim)), iter=len(hist) - 1)


def check_power(st, split, ucodec, bfwcodec, c, qm=8, n_rep=128, seed=194):
    """独立于缩放求解的符号流（冻结种子 194、128 个 slot）复核：返回逐 PRG 最大比值与对应的标准误比值。"""
    P, se = power(st, split, ucodec, bfwcodec, c, qm, n_rep, seed)
    r = prg_ratio(P)
    se_r = np.array([se[g * PRG:(g + 1) * PRG].max() / env2.P_MAX for g in range(B // PRG)])
    return dict(max_ratio=r.tolist(), se_ratio=se_r.tolist(), n_rep=n_rep, seed=seed, n_re_per_prb=n_rep * 12 * 12)
