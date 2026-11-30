"""M4 选码阶段打分（Q 的组成）：PRG 局部表与整状态直算。

统一配置 f（7-1：IQ71 ∪ BFP 4/6/8/10/11，19 个；7-2x：IQ72 × W72，60 对）在 PRG g、库掩码 a_g 上的局部项
  (c_g, 功率可行, 冻结功率样本的 PRG 最大比值, PRG 内 SE 之和 v_g)
与 m3/exp3.Score.exact 中该 PRG 的循环体逐行相同：初始 c 取 cs_init（7-1 scale71、7-2x scale72），按冻结功率样本
（16 slot）真实重编码复核，比值超过 1 − k·m_q 时按比值收缩（最多 7 次，第 8 次只复核），然后在选码样本（1 slot）上
真实重构求 SE。各 PRG 的 W、c、编码块与 SE 只取决于本 PRG 的掩码，所以整状态 SE = (v_0 + v_1)/B、功率可行 = 两 PRG 均可行。
同一状态的全部视图共享同一完整业务格与符号样本（种子同 M3：用途、布局、噪声、序号），局部打分与整状态直算的等价性
在验收中逐组合核对（SE ≤ 1e-8，c 与可行性逐位相同）。
"""

import math

import numpy as np

import common4 as cm  # noqa: F401
import cand3 as C
import exp3 as E
import exp50 as X
import lib4 as Lb

EXTRA = [('bfp', 4), ('bfp', 6), ('bfp', 8), ('bfp', 10), ('bfp', 11)]
FAM = {'7-1': list(dict.fromkeys(C.IQ71 + EXTRA)), '7-2x': [(q, w) for q in C.IQ72 for w in C.W72]}
HIGH_IDX = {s: FAM[s].index(E.HIGH[s]) for s in FAM}
SPLITS = ('7-1', '7-2x')


def qw(split, f, B=4, n_prg=2):
    if split == '7-1':
        return [tuple(f)] * B, None
    return [tuple(f[0])] * B, [tuple(f[1])] * n_prg


def power_margins(m_q, k):
    return {s: {q: k * v for q, v in m_q[s].items()} for s in m_q}


class Base:
    """一个状态的共享输入：信道、完整业务格（选码 'sel'、复核 'chk'、功率 'pow' 样本），按掩码对缓存的 C.State 视图。"""

    def __init__(self, su):
        self.su = su
        self.grid = {}
        self.views = {}
        self.shared72 = dict(delta={}, shat={})
        self.scores = {}

    def view(self, key0, key1):
        k = (int(key0), int(key1))
        if k not in self.views:
            st = C.State(self.su['d'], self.su['noise'], [Lb.mask_of(k[0]), Lb.mask_of(k[1])], self.su['T'],
                         D=self.su['D'])
            st.grid = self.grid
            self.views[k] = st
        return self.views[k]

    def score(self, key0, key1, split, mg):
        """mg：该切分的功率裕度 dict（k·m_q）。SE 裕度不在此处使用（Q 用共同 δ）。"""
        kk = (int(key0), int(key1), split, tuple(sorted(mg.items())))
        if kk not in self.scores:
            sc = E.Score(self.view(key0, key1), split, mg, {})
            if split == '7-2x':
                sc.delta = self.shared72['delta']
                sc.shat = self.shared72['shat']
            self.scores[kk] = sc
        return self.scores[kk]


def local71(sc, g, q):
    """与 exp3.Score.scale71 + exact 的 PRG g 循环相同；功率比只算本 PRG 的 PRB（power71_full 的逐 PRB 计算互不依赖，
    所以与整状态路径的 ratio1（全部 PRB）及逐 PRB 调用逐位相同，验收逐组合核对）。"""
    st = sc.st
    grp = st.groups[g]
    qs = [q] * len(grp)
    lim = sc.lim(qs)
    key = ('r1g', g, str(q))
    if key not in sc.r1:
        sc.r1[key] = C.power71_full(st, q, [1.0] * st.n_prg, prbs=grp)[0]
    R1 = sc.r1[key]
    act = st.act_ant(g)
    r1 = max(float(R1[b, j]) for b in grp for j in act)
    c = 1.0 if r1 <= lim else math.sqrt(lim / r1) * (1 - 1e-6)          # = scale71
    for it in range(8):
        if c == 1.0:
            r = max(float(R1[b].max()) for b in grp)
        else:
            cc = [1.0] * st.n_prg
            cc[g] = c
            P_, _ = C.power71_full(st, q, cc, prbs=grp)
            r = max(float(P_[b].max()) for b in grp)
        if r <= lim or it == 7:
            break
        c = c * math.sqrt(lim / r) * (1 - 1e-6 * 4 ** it)
    v = 0.0
    for b in grp:
        xh, _, _ = sc.recon71(b, q, c)
        v += C.se_prb(st, b, C.data_cols(st, xh), sc.Sdata(b))
    return c, bool(r <= lim), r, v


def local72(sc, g, q, w):
    st = sc.st
    grp = st.groups[g]
    qs = [q] * len(grp)
    c, Wh, r, _ = sc.scale72(g, qs, w)
    lim = sc.lim(qs)
    for it in range(8):
        Wh, _ = sc.weights(g, w, c)
        r = sc.ratio_prg72(g, qs, Wh)
        if r <= lim or it == 7:
            break
        c = c * math.sqrt(lim / r) * (1 - 1e-6 * 4 ** it)
    v = 0.0
    sh = sc.sh(q)
    for b in grp:
        xh = np.einsum('ju,usk->sjk', Wh, sh[:, :, 12 * b:12 * b + 12])
        v += C.se_prb(st, b, C.data_cols(st, xh), sc.Sdata(b))
    return c, bool(r <= lim), r, v


def local(base, split, mg, g, key, f):
    sc = base.score(key, key, split, mg)
    if split == '7-1':
        return local71(sc, g, tuple(f))
    return local72(sc, g, tuple(f[0]), tuple(f[1]))


def tables(base, split, mg, rows=None):
    """全部库掩码 × 配置的局部表：dict(c, ok, r, v)，每项为两个 [L_g, F] 数组。rows：每个 PRG 只算这些行（None 为全部）。"""
    lib = base.su['lib']
    F = len(FAM[split])
    out = {k: [np.full((len(lib[g]['keys']), F), np.nan) for g in range(2)] for k in ('c', 'r', 'v')}
    out['ok'] = [np.zeros((len(lib[g]['keys']), F), bool) for g in range(2)]
    out['done'] = [np.zeros((len(lib[g]['keys']), F), bool) for g in range(2)]
    for g in range(2):
        idx = range(len(lib[g]['keys'])) if rows is None else rows[g]
        for i in idx:
            key = int(lib[g]['keys'][i])
            for fi, f in enumerate(FAM[split]):
                c, ok, r, v = local(base, split, mg, g, key, f)
                out['c'][g][i, fi], out['ok'][g][i, fi], out['r'][g][i, fi], out['v'][g][i, fi] = c, ok, r, v
                out['done'][g][i, fi] = True
    return out


class LazyTable:
    """在线求解用的按需局部表（与 tables 同一计算），记录实际计算的局部项数。"""

    def __init__(self, base, split, mg):
        self.base, self.split, self.mg = base, split, mg
        self.cache = {}

    def get(self, g, i, fi):
        k = (g, i, fi)
        if k not in self.cache:
            key = int(self.base.su['lib'][g]['keys'][i])
            self.cache[k] = local(self.base, self.split, self.mg, g, key, FAM[self.split][fi])
        return self.cache[k]

    @property
    def n_eval(self):
        return len(self.cache)


def direct(base, split, mg, key0, key1, f):
    """整状态直算（被比较的另一路径）：m3/exp50.cs_init + exp3.Score.exact，在 (a_0, a_1) 的整状态视图上。"""
    sc = base.score(key0, key1, split, mg)
    qmap, wmap = qw(split, f)
    cs0 = X.cs_init(sc, qmap, wmap)
    cs, se, ok, rs = sc.exact(qmap, wmap, cs0)
    return dict(c=[float(x) for x in cs], se=float(se), ok=bool(ok), r=[float(x) for x in rs]), sc
