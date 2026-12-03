"""DFH-20261203-03 · ZF 下 GNN v0 与 Girycki 等 TWC 算法 2 的逐 PRB 配对比较：核心与扫描（登记见主题根 experiments.md 的 ZC-*）。

场景（与 DFH-20261203-02 / P64 相同）：env2.drop(d, M = 64, K = 1, U = 4, B = 50, ε = 0)，完美 CSI（Ĥ ≡ H），
  P_max = 10 mW/天线/PRB，各 UE 噪声 σ² = 10^(dBm/10) mW，噪声 −90/−70/−50 dBm，信道根种子 20261129。
  每个 (布局, 噪声, PRB) 是一个独立状态 h = H[b]（[U, M]，h[u, n] 为 AP n → UE u，接收功率 P·|h|²），与 M1 约定相同。
打分（双方共用）：zf2.eval_masks（ZF W̃ = H_Sᴴ(H_S H_Sᴴ)⁻¹，逐天线上限 c² = P_max / max_j q_j，秩判据 Gram 特征值比 ≤ 1e-12 为不可行），
  理想前传 sum SE = Σ_u log2(1 + S_u / (I_u + σ²))；完美 CSI 下等于 Σ_u log2(1 + c²/σ²)。
排序（每个方法给出 64 个 AP 的有序完整排序；N 根激活 = 排序前缀长度 N，N = 4…64，共 61 个前缀，逐 PRB 嵌套）：
  alg2      Girycki 等 TWC 算法 2（m1/algos10.zf_order，只读复用）：第 i 轮取每个 UE 自己的第 i 强 AP（按该 PRB 的 |h|²），
            轮内按接收功率降序，已选的跳过；RAP 取去重序列的前缀。与噪声无关。
  gnn{s}    GNN v0（m1/gnn10，冻结权重 m1_train_20261128/zf_gnn_s{s}，s ∈ {17, 37, 71}）的冻结解码排序：
            act = 模型逐 AP logit（float32，batch = 1），s = 1/(1 + exp(−act))（与 gnn10.decode_zf 相同，float32 运算），
            排序 = np.argsort(−s, kind='stable')（与 algos10.zf_prefix_search 相同）。float32 sigmoid 在 logit ≳ 17 时饱和为 1.0，
            饱和的 AP 之间按 AP 编号排序（冻结行为，主臂保持原样）。
  gnnL{s}   敏感性：同一 logit 按 float64 降序稳定排序（精确 sigmoid 的单调序，去掉饱和并列）。
  alg2u     敏感性：算法 2 的另一种读法——每轮每个 UE 取本轮开始时尚未选中的最强 AP，轮内按功率降序，重复的跳过。
记录（每个 PRB、每个方法）：有序完整排序、61 个前缀的 SE、秩状态、逐天线峰值功率/P_max、κ = Σ_j p_j/(64·P_max)，
  N = 35 与最佳前缀的 64 位掩码十六进制；GNN 另记 logit、饱和数、最大并列组、阈值 0.5 支路的根数、冻结序与 logit 序前缀集合不同的 N、
  与 alg2 在 N = 35 的重叠数和 logit 与每 AP 最强接收功率的 Spearman 秩相关。
最佳前缀（等打分预算 61 次）：每个方法在自己的 61 个前缀上取 SE 最大者，并列取最小 N（np.argmax 的首个）。秩判据未通过的前缀不参与
  最佳前缀，在均值中按该 PRB 不发射记 0（运行前登记），并单列计数。
"""

import os

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'

import argparse                                                   # noqa: E402
import gzip                                                       # noqa: E402
import json                                                       # noqa: E402
import sys                                                        # noqa: E402
import time                                                       # noqa: E402
import traceback                                                  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np                                                # noqa: E402

import common_dfh as cd                                           # noqa: E402

M1_DIR = cd.GC_DIR / 'm1'
if str(M1_DIR) not in sys.path:
    sys.path.append(str(M1_DIR))                                  # 追加在末尾：不遮蔽 m2/m3/m4 的同名模块

import env2                                                       # noqa: E402
import zf2                                                        # noqa: E402

M, K1, U, B = 64, 1, 4, 50
NOISES = (-90, -70, -50)
NMIN = 4
NS_ALL = tuple(range(NMIN, M + 1))                                # 61 个前缀长度
RAP = 35
SEEDS = (17, 37, 71)
TRAIN_DIR = cd.GC_RESULTS / 'm1_train_20261128'
LAY = dict(accept=[4400], pilot=[4400, 4401], formal=list(range(4410, 4422)))
MAIN = ('alg2',) + tuple(f'gnn{s}' for s in SEEDS)
SENS = tuple(f'gnnL{s}' for s in SEEDS) + ('alg2u',)
METHODS = MAIN + SENS


def set_dims():
    """记录用：cand3 的模块级维度设为 M = 64、K = 1（本脚本不调用 cand3 的计算）。"""
    import cand3 as C
    assert C.U == U
    C.M, C.K, C.N_RU = M, K1, M
    return cd.dims()


# ---------------------------------------------------------------- 模型

_MODELS = {}


def ckpt_path(s):
    return TRAIN_DIR / f'zf_gnn_s{s}' / 'model.pt'


def load_models():
    import torch
    import gnn10 as G
    if not _MODELS:
        torch.set_num_threads(1)
        for s in SEEDS:
            ck = torch.load(ckpt_path(s), weights_only=False)
            assert ck['F'] == 'zf' and ck['mix'] and ck['seed'] == s
            m = G.BiGNN(ck['d'], ck['rounds'], ck['mix'])
            m.load_state_dict(ck['state'])
            _MODELS[s] = m.eval()
    return _MODELS


def ckpt_info():
    return {s: dict(path=str(ckpt_path(s).relative_to(cd.REPO_DIR)), sha256=cd.sha256_file(ckpt_path(s))) for s in SEEDS}


def noise_vec(s2):
    return np.full(U, float(s2))


def gnn_logits(model, h, s2):
    """单个状态（batch = 1）→ 逐 AP logit（float32 numpy）。"""
    import torch
    import gnn10 as G
    e, a, u = G.features(h, env2.P_MAX, noise_vec(s2))
    with torch.no_grad():
        act, _ = model(torch.from_numpy(e[None]), torch.from_numpy(a[None]), torch.from_numpy(u[None]))
    return act[0].numpy()


def frozen_scores(act):
    """与 gnn10.decode_zf 相同的表达式（act 为 float32 时在 float32 中计算）。"""
    return 1 / (1 + np.exp(-act))


def frozen_order(act):
    return np.argsort(-np.asarray(frozen_scores(act)), kind='stable')


def logit_order(act):
    return np.argsort(-np.asarray(act, np.float64), kind='stable')


# ---------------------------------------------------------------- 算法 2

def alg2_order(h):
    import algos10 as al
    return np.asarray(al.zf_order(h), int)


def alg2u_order(h):
    """敏感性读法：每轮每个 UE 取本轮开始时未选中的最强 AP，轮内按功率降序（同功率按 UE 序号），重复的跳过。"""
    pw = np.abs(h) ** 2
    Uu, N = pw.shape
    sel, order = np.zeros(N, bool), []
    while len(order) < N:
        cand = []
        for u in range(Uu):
            free = np.flatnonzero(~sel)
            j = int(free[np.argmax(pw[u, free])])
            cand.append((-pw[u, j], u, j))
        for _, _, j in sorted(cand):
            if not sel[j]:
                sel[j] = True
                order.append(j)
    return np.array(order, int)


# ---------------------------------------------------------------- 打分

def prefix_masks(order, ns=NS_ALL):
    out = np.zeros((len(ns), M), bool)
    for i, n in enumerate(ns):
        out[i, order[:n]] = True
    return out


def mask_hex(m):
    k = sum(1 << int(j) for j in np.flatnonzero(m))
    return format(k, '016x')


def order_hex(order, n):
    m = np.zeros(M, bool)
    m[order[:n]] = True
    return mask_hex(m)


def score(h, s2, masks):
    """zf2 共用打分：→ se [C]（秩失败为 nan）、ok [C]、peak [C]（max_j p_j / P_max）、kappa [C]、power [C, M]。"""
    est, tru, ok, pw = zf2.eval_masks(h[None], h[None], masks, env2.P_MAX, [s2], 'zf', 1)
    assert np.array_equal(est, tru)
    se = np.where(ok, tru[0], np.nan)
    peak = np.where(ok, pw.max(1) / env2.P_MAX, np.nan)
    kappa = np.where(ok, pw.sum(1) / (M * env2.P_MAX), np.nan)
    return se, ok, peak, kappa, pw


def best_prefix(se):
    """等预算最大 SE：秩失败不参与；并列取最小 N（首个）。→ (N, SE)；全失败 → (None, None)。"""
    v = np.where(np.isfinite(se), se, -np.inf)
    if not np.isfinite(v).any():
        return None, None
    i = int(np.argmax(v))
    return NS_ALL[i], float(se[i])


def spearman(x, y):
    rx = np.argsort(np.argsort(x, kind='stable'), kind='stable').astype(float)
    ry = np.argsort(np.argsort(y, kind='stable'), kind='stable').astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def tie_groups(s):
    _, cnt = np.unique(s, return_counts=True)
    return int((cnt > 1).sum()), int(cnt.max())


def jf(x):
    """JSON：nan → None。"""
    return [None if not np.isfinite(v) else float(v) for v in np.asarray(x, float)]


def prb_record(h, s2, models, b):
    t0 = time.perf_counter()
    orders = dict(alg2=alg2_order(h), alg2u=alg2u_order(h))
    gnn = {}
    pw_ap = (np.abs(h) ** 2).max(0)
    for s, mdl in models.items():
        act = gnn_logits(mdl, h, s2)
        sg = frozen_scores(act)
        of, ol = frozen_order(act), logit_order(act)
        orders[f'gnn{s}'], orders[f'gnnL{s}'] = of, ol
        ng, gmax = tie_groups(sg)
        diffN = [n for n in NS_ALL if set(of[:n].tolist()) != set(ol[:n].tolist())]
        gnn[str(s)] = dict(logit=[float(x) for x in act], score_dtype=str(sg.dtype), n_sat=int((sg == 1).sum()),
                           n_tie_groups=ng, tie_max=gmax, thresh_n=int((sg > 0.5).sum()), diff_frozen_logit_N=diffN,
                           overlap35_alg2=int(len(set(of[:RAP].tolist()) & set(orders['alg2'][:RAP].tolist()))),
                           spearman_logit_vs_pw=spearman(act.astype(np.float64), pw_ap))
    rec = dict(b=b, orders={k: v.tolist() for k, v in orders.items()}, gnn=gnn, se={}, ok={}, peak={}, kappa={},
               best={}, hex35={}, hexbest={}, n_rank_fail={})
    for k in METHODS:
        se, ok, peak, kappa, _ = score(h, s2, prefix_masks(orders[k]))
        nb, sb = best_prefix(se)
        rec['se'][k], rec['peak'][k], rec['kappa'][k] = jf(se), jf(peak), jf(kappa)
        rec['ok'][k] = bool(ok.all()) if ok.all() else [bool(x) for x in ok]
        rec['n_rank_fail'][k] = int((~ok).sum())
        rec['best'][k] = dict(N=nb, se=sb)
        rec['hex35'][k] = order_hex(orders[k], RAP)
        rec['hexbest'][k] = None if nb is None else order_hex(orders[k], nb)
    rec['seconds'] = time.perf_counter() - t0
    return rec


def layout_job(d, noises=NOISES):
    cd.single_thread()
    t0 = time.perf_counter()
    models = load_models()
    D = env2.drop(d, M, K1, U, B, 0.0)
    assert np.array_equal(D['Hh'], D['H'])
    out = dict(d=d, M=M, K=K1, U=U, B=B, P_max=env2.P_MAX, NS=list(NS_ALL), rap=RAP, methods=list(METHODS),
               seeds=dict(channel_root=env2.ROOT, ue=[env2.ROOT, d, 0, M], los_shadow=[env2.ROOT, d, 1, K1, M],
                          small=[env2.ROOT, d, 2, M]),
               noises={})
    for noise in noises:
        s2 = env2.noise_mw(noise)
        out['noises'][str(noise)] = dict(noise=noise, sigma2_mw=s2,
                                         prbs=[prb_record(D['H'][b], s2, models, b) for b in range(B)])
    out['seconds'] = time.perf_counter() - t0
    return out


def save_rows(run, d, row):
    p = run.dir / 'rows' / f'{d}.json.gz'
    p.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(p, 'wt', encoding='utf-8') as f:
        json.dump(row, f, ensure_ascii=False, default=cd.jd, separators=(',', ':'))


def load_rows(src):
    rows = {}
    for p in sorted((src / 'rows').glob('*.json.gz')):
        with gzip.open(p, 'rt', encoding='utf-8') as f:
            r = json.load(f)
        rows[r['d']] = r
    return rows


# ---------------------------------------------------------------- 扫描

def run_sweep(a, run, layouts):
    t0 = time.perf_counter()
    fails = []
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(layout_job, d): d for d in layouts}
        for f in as_completed(futs):
            d = futs[f]
            try:
                r = f.result()
            except Exception as e:                               # noqa: BLE001
                fails.append(dict(item=d, error=repr(e), tb=traceback.format_exc()))
                run.log('作业失败', d, repr(e))
                continue
            save_rows(run, d, r)
            summ = {k: tuple(round(float(np.mean([p['se'][m][RAP - NMIN] or 0.0 for p in v['prbs']])), 4)
                             for m in ('alg2', 'gnn17')) + (sum(sum(p['n_rank_fail'].values()) for p in v['prbs']),)
                    for k, v in r['noises'].items()}
            run.log('完成', d, f"{r['seconds']:.1f}s", 'N=35 (alg2, gnn17, 秩失败)', summ)
    wall = time.perf_counter() - t0
    run.meta.update(wall_seconds=wall, n_jobs=len(layouts), n_failed=len(fails), layouts=layouts, ckpts=ckpt_info())
    run.save_json('failures.json', fails)
    run.log('墙钟', f'{wall:.1f}s', '失败', len(fails))
    return not fails


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--phase', required=True, choices=('pilot', 'formal'))
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--tag', default=None)
    a = p.parse_args()
    assert a.workers <= 8, '计划：最多 8 个单线程进程'
    layouts = LAY[a.phase]
    set_dims()
    run = cd.Run(f'zfcmp_{a.phase}', vars(a) | dict(layouts=layouts, noises=list(NOISES), methods=list(METHODS),
                                                    NS=[NS_ALL[0], NS_ALL[-1]], rap=RAP, seeds=list(SEEDS),
                                                    train_dir=str(TRAIN_DIR.relative_to(cd.REPO_DIR))), a.tag)
    cd.main_guard(run, lambda r: run_sweep(a, r, layouts))


if __name__ == '__main__':
    main()
