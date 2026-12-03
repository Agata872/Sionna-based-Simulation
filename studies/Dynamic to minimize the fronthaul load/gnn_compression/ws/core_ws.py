"""WS 核心：整 RU 激活（每个活跃 RU-PRG 固定开该 RU 的全部 K = 4 根天线）× 统一 IQ 位宽下的最小完整帧账单。

模型与 M4-02 相同（只读复用 m4/m3/m2）：B = 50、PRG = 2（25 个 PRG），M = 16、K = 4、4 个 RU、U = 4，64QAM，完美 CSI，
D05 共同目标 T（κ = 0.98），ZF、逐天线 P_max（D06），完整帧账单 P0（CUS v22 快路径，验收中与完整序列化、反解析核对）。

- 激活域：每个 PRG 选一个非空 RU 子集 A_g（15 种），子集内 4 根天线全开；ZF 权值按该 PRG 的激活天线求。
- 配置（统一，全部 PRB 相同）：
  7-1：IQ = BFP w（主扫描 w = 9…1），参照 BFP 12/11/10 与 fx16（不压缩）；
  7-2x：层 IQ = BFP w（同上），参照 fx16 与调制压缩 mod；权值固定 fx16（只看 IQ 位宽）。
- 局部打分：score4.local71 / local72（exp3.Score.exact 的 PRG 循环），每个 (PRG, 子集, 配置) 给出 (c_g, 功率可行, 比值, v_g)；
  15 个“全 PRG 同子集”的视图共享同一完整业务格与符号样本（种子同 M3/M4）。整状态 SE = Σ_g v_g / B。
- 账单：K(a) = Σ_r f(RU r 的 25 位图样)。BFP（两个切分）与 7-2x 的 mod 下 f 只取决于键
  7-1：(活跃 PRG 数 n, 连续段数 R)；7-2x：(n, R, 偶数长度段数 E)（SE 11 按 4 字节对齐的填充随段长奇偶变化）。
  fx16 有 MTU 分片，按整个图样缓存。键的充分性在验收中用随机图样逐一核对。
- 选码（每个状态 × 配置）：min K(a)，s.t. 25 个 PRG 功率可行、Σ_g v_g ≥ B·(T·(1 + δ) − 1e-9)。
  1) 加性模型 DP：状态为当前 PRG 的子集，代价 = a·|A_g| + b·（A_g 中不在 A_{g−1} 里的 RU 数）（a、b 为该配置的经验斜率，按 16 字节取整），
     对每个总代价求最大 Σv；
  2) 候选池：最便宜的 POOL 个可行代价层各自的最大 SE 解，加纯 RU-PRG 最少的解，按真实账单取最小（并列取 SE 大）；
  3) 4-PRG 滑动窗口穷举改进（真实账单、保持可行），直到一整轮无改进（WS-A v1 后由单 PRG 替换加强）。
  这是近似最优（窗口内局部最优，不是全局证书）；验收另用非连续 PRG 集合的穷举披露邻域外残差。
- 另报：u_min（Σv ≥ 目标所需的最少 RU-PRG，纯计数 DP）、全开 SE、该配置可达的最大 SE。
"""

import itertools
import math

import numpy as np

import common_ws as cw  # noqa: F401  （设置 sys.path）
import cand3 as C
import env2
import exp3 as E
import exp50 as X
import lib4 as Lb
import lib50 as L5
import score4 as S
import w50 as W

M, K, U, N_RU, B, PRG = 16, 4, 4, 4, 50, 2
NG = B // PRG
TOL = 1e-9
SUBSETS = np.arange(1, 16)
NSUB = len(SUBSETS)
POPC = np.array([bin(int(s)).count('1') for s in SUBSETS])
NEWRU = np.array([[bin(int(SUBSETS[i]) & ~int(SUBSETS[j]) & 0xF).count('1') for j in range(NSUB)] for i in range(NSUB)])
NEG = -np.inf
POOL = 40
W72 = ('fx', 16)
CONFIGS = {
    '7-1': [('fx', 16), ('bfp', 12), ('bfp', 11), ('bfp', 10)] + [('bfp', w) for w in range(9, 0, -1)],
    '7-2x': [(('fx', 16), W72), (('mod', 0), W72)] + [(('bfp', w), W72) for w in (12, 11, 10) + tuple(range(9, 0, -1))],
}
SPLITS = ('7-1', '7-2x')


def iq(split, cfg):
    return tuple(cfg) if split == '7-1' else tuple(cfg[0])


def name(split, cfg):
    q = iq(split, cfg)
    return f'{q[0]}{q[1]}' if q[0] != 'mod' else 'mod'


def qw(split, cfg):
    if split == '7-1':
        return [tuple(cfg)] * B, None
    return [tuple(cfg[0])] * B, [tuple(cfg[1])] * NG


def ant_mask(sub):
    m = np.zeros(M, bool)
    for r in range(N_RU):
        if (int(sub) >> r) & 1:
            m[r * K:(r + 1) * K] = True
    return m


# ---------------------------------------------------------------- 状态

def setup(d, noise):
    D = env2.drop(d, M, K, U, B, 0.0)
    groups = env2.prgs(B, PRG)
    s2 = env2.noise_mw(noise)
    ref = L5.d05(D, groups, s2, B)
    vfs = [Lb.PRGValue(D, g, s2) for g in groups]
    masks = np.array([ant_mask(s) for s in SUBSETS])
    vhat = np.array([vfs[g](masks) for g in range(NG)])                 # [NG, 15]，理想前传估计侧 PRG 值（两 PRB 之和）
    vhat = np.where(np.isfinite(vhat), vhat, NEG)
    ideal_max = float(vhat.max(1).sum() / B)
    return dict(d=d, noise=noise, D=D, groups=groups, s2=s2, T=float(ref['T']), ref=ref, vhat=vhat,
                ideal_max=ideal_max, ideal_feasible=bool(ideal_max >= ref['T'] - TOL))


class Views:
    """一个状态的共享符号样本与 15 个“全 PRG 同子集”视图（每个切分各一套 Score）。"""

    def __init__(self, su, mg):
        self.su, self.mg = su, mg                     # mg[split]：{str(q): k·m_q}
        self.grid = {}
        self.shared72 = dict(delta={}, shat={})
        self.sc = {}

    def state(self, masks):
        st = C.State(self.su['d'], self.su['noise'], masks, self.su['T'], B=B, prg=PRG, D=self.su['D'])
        st.grid = self.grid
        return st

    def score_for(self, split, masks):
        sc = E.Score(self.state(masks), split, self.mg[split], {})
        if split == '7-2x':
            sc.delta = self.shared72['delta']
            sc.shat = self.shared72['shat']
        return sc

    def score(self, split, si):
        k = (split, si)
        if k not in self.sc:
            self.sc[k] = self.score_for(split, [ant_mask(SUBSETS[si])] * NG)
        return self.sc[k]

    def table(self, split, cfg):
        """该配置的局部表：c、ok、r、v，各为 [NG, 15]。"""
        out = dict(c=np.zeros((NG, NSUB)), ok=np.zeros((NG, NSUB), bool), r=np.zeros((NG, NSUB)),
                   v=np.full((NG, NSUB), NEG))
        for si in range(NSUB):
            sc = self.score(split, si)
            for g in range(NG):
                if split == '7-1':
                    c, ok, r, v = S.local71(sc, g, tuple(cfg))
                else:
                    c, ok, r, v = S.local72(sc, g, tuple(cfg[0]), tuple(cfg[1]))
                out['c'][g, si], out['ok'][g, si], out['r'][g, si], out['v'][g, si] = c, ok, r, v
        return out


# ---------------------------------------------------------------- 账单

_PAT = {}
_KEY = {}


def runs_of(pat):
    out, L_ = [], 0
    for g in range(NG + 1):
        if g < NG and pat[g]:
            L_ += 1
        else:
            if L_:
                out.append(L_)
            L_ = 0
    return out


def keyed(split, cfg):
    """账单只由键决定的配置：BFP ≤ 9 与 mod（不可能出现 MTU 分片）。BFP ≥ 10 与 fx16 的满带消息超过 MTU，
    分片位置随图样变化（WS-A v1 在 BFP12 上发现 15 次键冲突），按整个图样精确计算。"""
    q = iq(split, cfg)
    return q[0] == 'mod' or (q[0] == 'bfp' and q[1] <= 9)


def bill_key(split, pat):
    rl = runs_of(pat)
    n = int(sum(rl))
    if split == '7-1':
        return (n, len(rl))
    return (n, len(rl), sum(1 for x in rl if x % 2 == 0))


def ru_bill_pat(split, pat, cfg):
    """一个 RU 的帧字节（fast3 快路径），pat 为 25 个 PRG 的活跃位（RU 0 上 4 根天线同开）。"""
    pat = tuple(int(bool(p)) for p in pat)
    k = (split, pat, tuple(cfg))
    if k not in _PAT:
        if not any(pat):
            _PAT[k] = 0
        else:
            masks = []
            for p in pat:
                m = np.zeros(M, bool)
                m[:K] = bool(p)
                masks.append(m)
            ps = W.PatState50(masks, B)
            qmap, wmap = qw(split, cfg)
            _PAT[k] = int(E.Ledger(ps, split, E.P0).ru_bytes(0, qmap, wmap)[0])
    return _PAT[k]


def ru_bill(split, pat, cfg):
    if not keyed(split, cfg):
        return ru_bill_pat(split, pat, cfg)
    if not any(pat):
        return 0
    k = (split, tuple(cfg), bill_key(split, pat))
    if k not in _KEY:
        _KEY[k] = ru_bill_pat(split, pat, cfg)
    return _KEY[k]


def ru_pats(sol):
    return [tuple(int((int(s) >> r) & 1) for s in sol) for r in range(N_RU)]


def bill(split, sol, cfg):
    return int(sum(ru_bill(split, p, cfg) for p in ru_pats(sol)))


def n_runs(sol):
    return int(sum(len(runs_of(p)) for p in ru_pats(sol)))


def ru_prg(sol):
    return int(sum(POPC[int(s) - 1] for s in sol))


_SLOPE = {}


def slopes(split, cfg):
    k = (split, tuple(cfg))
    if k not in _SLOPE:
        f = lambda p: ru_bill_pat(split, p, cfg)                       # noqa: E731
        a = (f([1] * NG) - f([1] + [0] * (NG - 1))) / (NG - 1)
        alt = [1 if g % 2 == 0 else 0 for g in range(NG)]                # 13 个 PRG、13 段（段长 1）
        con = [1] * 13 + [0] * 12                                        # 13 个 PRG、1 段
        b = max(0.0, (f(alt) - f(con)) / 12)
        _SLOPE[k] = (a, b)
    return _SLOPE[k]


# ---------------------------------------------------------------- DP 与选码

def dp(v, ca, cb):
    """v [G, 15]（不可行为 −inf；主实验 G = 25，验收的小实例可更少），整数代价 ca（每 RU-PRG）、cb（每段起点）。
    返回 F [15, Cmax+1]（末 PRG 子集为 i、总代价恰为 c 时的最大 Σv）与回溯表 arg [G, 15, Cmax+1]。"""
    G = v.shape[0]
    Cmax = G * N_RU * (ca + cb)
    F = np.full((NSUB, Cmax + 1), NEG)
    for i in range(NSUB):
        if np.isfinite(v[0, i]):
            F[i, (ca + cb) * POPC[i]] = v[0, i]
    arg = np.full((G, NSUB, Cmax + 1), -1, np.int8)
    for g in range(1, G):
        Fn = np.full_like(F, NEG)
        for i in range(NSUB):
            if not np.isfinite(v[g, i]):
                continue
            best = Fn[i]
            ai = arg[g, i]
            for j in range(NSUB):
                c = ca * POPC[i] + cb * NEWRU[i, j]
                if c > Cmax:
                    continue
                cand = F[j, :Cmax + 1 - c]
                seg = best[c:]
                better = cand > seg
                seg[better] = cand[better]
                ai[c:][better] = j
            fin = np.isfinite(best)
            best[fin] += v[g, i]
        F = Fn
    return F, arg


def backtrack(arg, i, c, ca, cb):
    G = arg.shape[0]
    sol = [0] * G
    for g in range(G - 1, -1, -1):
        sol[g] = int(SUBSETS[i])
        if g == 0:
            break
        j = int(arg[g, i, c])
        c -= ca * POPC[i] + cb * NEWRU[i, j]
        i = j
    assert c == (ca + cb) * POPC[i], '回溯代价不一致'
    return sol


def sol_v(v, sol):
    return float(sum(v[g, int(s) - 1] for g, s in enumerate(sol)))


def u_min(v, vstar):
    """Σv ≥ vstar 所需的最少 RU-PRG（ca = 1, cb = 0）及其中 SE 最大的解。"""
    F, arg = dp(v, 1, 0)
    fin = F.max(0)
    ok = np.flatnonzero(fin >= vstar)
    if not len(ok):
        return None, None
    c = int(ok[0])
    return c, backtrack(arg, int(np.argmax(F[:, c])), c, 1, 0)


COMBOS4 = np.array(list(itertools.product(range(NSUB), repeat=4)))          # [15^4, 4] 子集下标
IDX4 = [(((SUBSETS[COMBOS4] >> r) & 1) << np.arange(4)[None]).sum(1) for r in range(N_RU)]   # 每 RU 的块内 4 位图样


def window_search(split, cfg, sol, v, vstar, W=4, max_pass=50):
    """4-PRG 滑动窗口穷举改进（真实账单）：对每个窗口枚举 15^4 种子集组合，保持 Σv ≥ vstar，
    取账单最小者（并列取 Σv 大），严格改进才接受；遍历全部窗口直到一整轮无改进。
    每个 RU 的账单按“窗口外固定 + 窗口内 16 种图样”查表，向量化求和。"""
    assert W == 4
    cur = [int(x) for x in sol]
    G = len(cur)
    kb = bill(split, cur, cfg)
    sv = sol_v(v, cur)
    moves = 0
    big = np.iinfo(np.int64).max
    for _ in range(max_pass):
        improved = False
        for g0 in range(G - W + 1):
            rest = sv - sum(v[g, cur[g] - 1] for g in range(g0, g0 + W))
            vb = v[g0:g0 + W][np.arange(W)[None], COMBOS4].sum(1) + rest
            feas = vb >= vstar
            if not feas.any():
                continue
            pats = ru_pats(cur)
            tot = np.zeros(len(COMBOS4), np.int64)
            for r in range(N_RU):
                base = list(pats[r])
                tb = np.zeros(16, np.int64)
                for m in range(16):
                    p = list(base)
                    for t in range(W):
                        p[g0 + t] = (m >> t) & 1
                    tb[m] = ru_bill(split, tuple(p), cfg)
                tot += tb[IDX4[r]]
            cb_ = np.where(feas, tot, big)
            bmin = int(cb_.min())
            sel = np.flatnonzero(cb_ == bmin)
            k = int(sel[np.argmax(vb[sel])])
            if bmin < kb or (bmin == kb and vb[k] > sv + 1e-12):
                for t in range(W):
                    cur[g0 + t] = int(SUBSETS[COMBOS4[k, t]])
                kb, sv = bmin, float(vb[k])
                moves += 1
                improved = True
        if not improved:
            break
    assert kb == bill(split, cur, cfg)
    return cur, kb, sv, moves


def select(split, cfg, tab, T, delta, pool=POOL):
    """返回 dict（不可行时 feasible=False，附该配置可达的最大 SE 与全开 SE）。"""
    v = np.where(tab['ok'], tab['v'], NEG)
    vstar = B * (T * (1 + delta) - TOL)
    full = [15] * NG
    out = dict(cfg=name(split, cfg), delta=float(delta), max_se=float(np.where(np.isfinite(v), v, NEG).max(1).sum() / B),
               full_se=float(tab['v'][:, 14].sum() / B), full_ok=bool(tab['ok'][:, 14].all()))
    um, usol = u_min(v, vstar)
    out['u_min'] = um
    if um is None:
        out['feasible'] = False
        return out
    a, b = slopes(split, cfg)
    unit = 16.0
    ca, cb = max(1, int(round(a / unit))), int(round(b / unit))
    F, arg = dp(v, ca, cb)
    fin = F.max(0)
    lv = np.flatnonzero(fin >= vstar)
    cands = {}
    for c in lv[:pool]:
        sol = backtrack(arg, int(np.argmax(F[:, c])), int(c), ca, cb)
        cands[tuple(sol)] = ('dp', int(c))
    cands.setdefault(tuple(usol), ('umin', None))
    rows = []
    for sol, src in cands.items():
        rows.append((bill(split, sol, cfg), -sol_v(v, sol), sol, src))
    rows.sort()
    b0, nsv0, sol0, src0 = rows[0]
    sol1, kb1, sv1, moves = window_search(split, cfg, list(sol0), v, vstar)
    out.update(feasible=True, sol=[int(s) for s in sol1], bill=int(kb1), se_sel=float(sv1 / B), u=ru_prg(sol1),
               runs=n_runs(sol1), pool_bill=int(b0), pool_src=src0, ls_moves=int(moves), n_pool=len(rows),
               add_min=float(lv[0] * unit), add_sel=float((ca * ru_prg(sol1) + cb * n_runs(sol1)) * unit),
               a=float(a), b=float(b), ca=ca, cb=cb, umin_bill=int(bill(split, usol, cfg)),
               c=[float(tab['c'][g, int(s) - 1]) for g, s in enumerate(sol1)])
    return out


# ---------------------------------------------------------------- 复核

def sol_score(views, split, sol):
    return views.score_for(split, [ant_mask(s) for s in sol])


def direct(sc, split, cfg, res):
    """整状态直算（exp50.cs_init + exp3.Score.exact）与局部表比较。"""
    qmap, wmap = qw(split, cfg)
    cs, se, ok, rs = sc.exact(qmap, wmap, X.cs_init(sc, qmap, wmap))
    return dict(se=float(se), se_diff=abs(float(se) - res['se_sel']), c_equal=[float(x) for x in cs] == res['c'],
                ok=bool(ok), max_r=float(max(rs)), c=[float(x) for x in cs])


def chk_se(sc, split, cfg, cs):
    """复核样本（'chk'）上的估计侧与真实侧 SE。"""
    st = sc.st
    qmap, wmap = qw(split, cfg)
    S_ = st.layer_grid('chk')[0]
    xh_b, _ = E.recon_slot(sc, dict(qmap=qmap, wmap=wmap, c=list(cs)), S_)
    se_e = se_t = 0.0
    for b in range(B):
        Sd = C.data_cols(st, S_[:, :, 12 * b:12 * b + 12].transpose(1, 0, 2))
        xd = C.data_cols(st, xh_b[b])
        se_e += C.se_prb(st, b, xd, Sd, 'est')
        se_t += C.se_prb(st, b, xd, Sd, 'true')
    return se_e / B, se_t / B


def indep_power(sc, split, cfg, cs, n=128):
    qmap, wmap = qw(split, cfg)
    return E.indep_power(sc, dict(qmap=qmap, wmap=wmap, c=list(cs)), n)


def blind(sc, split, cfg, cs, T):
    qmap, wmap = qw(split, cfg)
    return E.blind(sc, dict(qmap=qmap, wmap=wmap, c=list(cs)), T)


def ideal_umin(su):
    """理想前传：Σ v̂ ≥ B·T 的最少 RU-PRG 解（功率校准的稀疏激活）。"""
    return u_min(su['vhat'], B * (su['T'] - TOL))
