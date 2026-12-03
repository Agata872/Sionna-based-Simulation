"""DFH-20261203-03 · 验收（布局 4400，三档噪声，全部 50 个 PRB；登记见主题根 experiments.md 的 ZC-A1）。

门槛（全部通过 → accept.json 的 all_ok = true）：
  Z1 算法 2：按论文叙述独立实现（Python 列表排序、h.real² + h.imag²），与 algos10.zf_order 的 64 项有序序列逐项相同；
     记录每个 UE 内相邻功率与每轮列表内的最小相对间隔（无精确并列时并列规则不影响结果）。
  Z2 GNN 权重与重放：三个 checkpoint 的 sha256；当前 gnn10.features 与训练快照 m1_train_20261128/src/gnn10.py 的特征逐位相同；
     另建模型实例重算 logit 与扫描记录逐位相同；AP 重编号（倒序）后 logit 等变（最大差 ≤ 1e-4）。
  Z3 冻结解码：扫描记录的最佳前缀掩码与 gnn10.decode_zf(...)['prefix']（score10 打分）相同，或两掩码 SE 相对差 ≤ 1e-8；
     阈值支路根数与 decode_zf 的 thresh 相同。
  Z4 独立 SVD：每个方法在 N = 4、35、64 与最佳前缀，用 SVD 右伪逆、显式接收矩阵与逐 UE 循环重算 SE、逐天线功率与秩判据，
     与扫描记录（zf2）最大相对差 ≤ 1e-8（近零时绝对差 ≤ 1e-8）；峰值功率/P_max 与 1 的差 ≤ 1e-8；ZF 残差记录。
  Z5 全开：N = 64 时 8 个方法掩码均为 ffffffffffffffff，SE 逐位相同。
  Z6 排序与掩码：每个排序是 0…63 的排列；61 个前缀根数恰为 N、逐级嵌套；记录的 hex35/hexbest 与排序重建一致。
  Z7 两个评分器：score10（m1）与 zf2 在 alg2/gnn17 的 N = 4、35、64 上 SE 相对差 ≤ 1e-8。
  Z8 重放：新进程重跑 layout_job(4400)，除耗时外 JSON 逐位相同。
  Z9 P64 一致：全开 SE 与 P64 先导链文件（results/p64_pilot_20261203/chains/4400.json）的 N = 64 理想值相对差 ≤ 1e-12。
描述项（不设门槛）：
  D1 冻结排序并列：饱和数、最大并列组、冻结序与 logit 序前缀集合不同的 N；AP 倒序重编号后冻结序/ logit 序前缀集合不同的 N。
  D2 训练分布差异：m1 训练状态（sim10 8 AP/3 UE/1 PRB，布局 0–299 × 三档噪声，对数正态噪声）与 4400 的特征和 logit 分位。
  D3 算法 2 两种读法在 N = 35 的掩码差异与 SE 差。
"""

import os

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'

import importlib.util                                             # noqa: E402
import json                                                       # noqa: E402
import math                                                       # noqa: E402
from concurrent.futures import ProcessPoolExecutor                # noqa: E402

import numpy as np                                                # noqa: E402

import common_dfh as cd                                           # noqa: E402
import zfcmp as Z                                                 # noqa: E402

import env2                                                       # noqa: E402

D_ACC = 4400
TOL = 1e-8
NCHK = (4, Z.RAP, 64)


# ---------------------------------------------------------------- 独立实现

def alg2_indep(h):
    """论文算法 2 的字面叙述：外循环 i = 1…N；第 i 个列表 = 每个 UE 的第 i 强 AP，按接收功率降序；内循环依次选入，已选的不重复计数。"""
    pw = (h.real ** 2 + h.imag ** 2).tolist()
    Uu, N = len(pw), len(pw[0])
    per_ue = [sorted(range(N), key=lambda n: pw[u][n], reverse=True) for u in range(Uu)]
    chosen, seen = [], set()
    for i in range(N):
        lst = sorted(((pw[u][per_ue[u][i]], per_ue[u][i]) for u in range(Uu)), key=lambda t: t[0], reverse=True)
        for _, n in lst:
            if n not in seen:
                seen.add(n)
                chosen.append(n)
    gaps_ue = min(min((a - b) / a for a, b in zip(r[:-1], r[1:])) for r in (sorted(x, reverse=True) for x in pw))
    gaps_list = []
    for i in range(N):
        v = sorted((pw[u][per_ue[u][i]] for u in range(Uu)), reverse=True)
        gaps_list += [(a - b) / a for a, b in zip(v[:-1], v[1:])]
    return chosen, float(gaps_ue), gaps_list


def svd_zf(h, mask, s2, P):
    """SVD 右伪逆 ZF + 显式接收矩阵与逐 UE 循环。→ dict(se, rank_ok, p_ant [M], peak, kappa, resid)。"""
    S = np.flatnonzero(mask)
    Hs = h[:, S]
    Uu, sv, Vh = np.linalg.svd(Hs, full_matrices=False)
    rank_ok = bool(sv.min() ** 2 > 1e-12 * sv.max() ** 2)
    Wts = Vh.conj().T @ np.diag(1.0 / sv) @ Uu.conj().T
    q = np.sum(np.abs(Wts) ** 2, axis=1)
    c2 = P / q.max()
    W = np.zeros((h.shape[1], h.shape[0]), complex)
    W[S] = math.sqrt(c2) * Wts
    A = h @ W
    se = 0.0
    nU = h.shape[0]
    for u in range(nU):
        sig = abs(A[u, u]) ** 2
        intf = sum(abs(A[u, v]) ** 2 for v in range(nU) if v != u)
        se += math.log2(1 + sig / (intf + s2))
    p_ant = np.sum(np.abs(W) ** 2, axis=1)
    off = np.abs(A - np.diag(np.diag(A)))
    return dict(se=se, rank_ok=rank_ok, p_ant=p_ant, peak=float(p_ant.max() / P), kappa=float(p_ant.sum() / (len(p_ant) * P)),
                resid=float(off.max() / np.abs(np.diag(A)).min()))


def rel(a, b):
    a, b = float(a), float(b)
    return abs(a - b) if max(abs(a), abs(b)) < 1.0 else abs(a - b) / max(abs(a), abs(b))


def popcount_hex(x):
    return bin(int(x, 16)).count('1')


def load_snapshot_gnn10():
    p = Z.TRAIN_DIR / 'src' / 'gnn10.py'
    spec = importlib.util.spec_from_file_location('gnn10_train_snapshot', p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def quant(x):
    x = np.asarray(x, float)
    return dict(min=float(x.min()), p5=float(np.percentile(x, 5)), p50=float(np.percentile(x, 50)),
                p95=float(np.percentile(x, 95)), max=float(x.max()))


# ---------------------------------------------------------------- 验收

def accept(run):
    import torch
    import gnn10 as G
    import algos10 as al
    import score10 as sc
    import sim10
    cd.single_thread()
    res = {}
    P = env2.P_MAX
    D = env2.drop(D_ACC, Z.M, Z.K1, Z.U, Z.B, 0.0)
    row = Z.layout_job(D_ACC)
    run.save_json('row_4400_summary.json', dict(seconds=row['seconds'], methods=row['methods']))
    Z.save_rows(run, D_ACC, row)
    models = Z.load_models()

    # Z8 重放（新进程）
    with ProcessPoolExecutor(1) as ex:
        row2 = ex.submit(Z.layout_job, D_ACC).result()

    def strip(r):
        r = json.loads(json.dumps(r, default=cd.jd))
        r.pop('seconds', None)
        for v in r['noises'].values():
            for p in v['prbs']:
                p.pop('seconds', None)
        return r
    res['Z8_replay'] = dict(ok=strip(row) == strip(row2))

    # Z1 算法 2
    z1 = dict(n=0, mismatch=0, min_gap_ue=np.inf, min_gap_list=np.inf, examples=[])
    for b in range(Z.B):
        h = D['H'][b]
        ind, g_ue, g_list = alg2_indep(h)
        ref = al.zf_order(h).tolist()
        rec = row['noises']['-70']['prbs'][b]['orders']['alg2']
        z1['n'] += 1
        if not (ind == ref == rec):
            z1['mismatch'] += 1
        z1['min_gap_ue'] = min(z1['min_gap_ue'], g_ue)
        z1['min_gap_list'] = min(z1['min_gap_list'], min(g_list))
        if b in (0, 17, 33):
            z1['examples'].append(dict(b=b, first12=ind[:12]))
        for nz in Z.NOISES:                                       # 与噪声无关：三档记录相同
            if row['noises'][str(nz)]['prbs'][b]['orders']['alg2'] != ref:
                z1['mismatch'] += 1
    z1['ok'] = z1['mismatch'] == 0 and z1['min_gap_ue'] > 1e-12 and z1['min_gap_list'] > 1e-12
    res['Z1_alg2'] = z1

    # Z2 GNN 权重与重放
    snap = load_snapshot_gnn10()
    fresh = {}
    for s in Z.SEEDS:
        ck = torch.load(Z.ckpt_path(s), weights_only=False)
        m = G.BiGNN(ck['d'], ck['rounds'], ck['mix'])
        m.load_state_dict(ck['state'])
        fresh[s] = m.eval()
    z2 = dict(ckpt=Z.ckpt_info(), feat_vs_snapshot_maxdiff=0.0, logit_replay_maxdiff=0.0, equivariance_maxdiff=0.0,
              n_states=0)
    rev = np.arange(Z.M)[::-1]
    d1 = {str(s): dict(n_sat=[], tie_max=[], diffN=[], relabel_diffN_frozen=[], relabel_diffN_logit=[], thresh_n=[])
          for s in Z.SEEDS}
    for nz in Z.NOISES:
        s2 = env2.noise_mw(nz)
        for b in range(Z.B):
            h = D['H'][b]
            f_now = G.features(h, P, Z.noise_vec(s2))
            f_snap = snap.features(h, P, Z.noise_vec(s2))
            z2['feat_vs_snapshot_maxdiff'] = max(z2['feat_vs_snapshot_maxdiff'],
                                                 max(float(np.max(np.abs(x - y))) for x, y in zip(f_now, f_snap)))
            z2['n_states'] += 1
            rec = row['noises'][str(nz)]['prbs'][b]
            for s in Z.SEEDS:
                act = Z.gnn_logits(fresh[s], h, s2)
                z2['logit_replay_maxdiff'] = max(z2['logit_replay_maxdiff'],
                                                 float(np.max(np.abs(act.astype(np.float64) - np.array(rec['gnn'][str(s)]['logit'])))))
                act_r = Z.gnn_logits(fresh[s], h[:, rev], s2)
                z2['equivariance_maxdiff'] = max(z2['equivariance_maxdiff'], float(np.max(np.abs(act_r - act[rev]))))
                of, ol = Z.frozen_order(act), Z.logit_order(act)
                ofr, olr = rev[Z.frozen_order(act_r)], rev[Z.logit_order(act_r)]
                g = rec['gnn'][str(s)]
                d1[str(s)]['n_sat'].append(g['n_sat'])
                d1[str(s)]['tie_max'].append(g['tie_max'])
                d1[str(s)]['diffN'].append(g['diff_frozen_logit_N'])
                d1[str(s)]['thresh_n'].append(g['thresh_n'])
                d1[str(s)]['relabel_diffN_frozen'].append(
                    [n for n in Z.NS_ALL if set(of[:n].tolist()) != set(ofr[:n].tolist())])
                d1[str(s)]['relabel_diffN_logit'].append(
                    [n for n in Z.NS_ALL if set(ol[:n].tolist()) != set(olr[:n].tolist())])
                if not (np.array_equal(of, rec['orders'][f'gnn{s}']) and np.array_equal(ol, rec['orders'][f'gnnL{s}'])):
                    z2['order_mismatch'] = z2.get('order_mismatch', 0) + 1
    z2['ok'] = (z2['feat_vs_snapshot_maxdiff'] == 0.0 and z2['logit_replay_maxdiff'] == 0.0
                and z2['equivariance_maxdiff'] <= 1e-4 and z2.get('order_mismatch', 0) == 0)
    res['Z2_gnn'] = z2

    def dsum(v):
        out = {}
        for s, x in v.items():
            nstate = len(x['n_sat'])
            out[s] = dict(n_states=nstate, n_sat=quant(x['n_sat']), tie_max=quant(x['tie_max']), thresh_n=quant(x['thresh_n']),
                          frac_diff_frozen_logit={str(n): sum(n in y for y in x['diffN']) / nstate for n in (4, 8, 16, 24, 35)},
                          max_N_diff_frozen_logit=max(max(y or [0]) for y in x['diffN']),
                          relabel_frac_diff_frozen={str(n): sum(n in y for y in x['relabel_diffN_frozen']) / nstate
                                                    for n in (4, 8, 16, 24, 35)},
                          relabel_frac_diff_logit={str(n): sum(n in y for y in x['relabel_diffN_logit']) / nstate
                                                   for n in (4, 8, 16, 24, 35)},
                          relabel_max_N_diff_frozen=max(max(y or [0]) for y in x['relabel_diffN_frozen']),
                          relabel_max_N_diff_logit=max(max(y or [0]) for y in x['relabel_diffN_logit']))
        return out
    res['D1_ties'] = dsum(d1)

    # Z3 冻结解码；Z4 独立 SVD；Z5 全开；Z6 排序/掩码；Z7 两评分器
    z3 = dict(n=0, mask_mismatch=0, se_reldiff_max_when_mismatch=0.0, thresh_mismatch=0)
    z4 = dict(n=0, se_rel_max=0.0, peak_dev_max=0.0, kappa_rel_max=0.0, p_ant_vs_zf2_max=0.0, resid_max=0.0,
              rank_mismatch=0)
    z5 = dict(n=0, bad=0)
    z6 = dict(n=0, bad=0)
    z7 = dict(n=0, se_rel_max=0.0)
    for nz in Z.NOISES:
        s2 = env2.noise_mw(nz)
        for b in range(Z.B):
            h = D['H'][b]
            rec = row['noises'][str(nz)]['prbs'][b]
            for s in Z.SEEDS:
                act = np.array(rec['gnn'][str(s)]['logit'], np.float32)
                dz = G.decode_zf(h, P, Z.noise_vec(s2), act)
                mine = rec['hexbest'][f'gnn{s}']
                theirs = Z.mask_hex(dz['prefix'])
                z3['n'] += 1
                if mine != theirs:
                    z3['mask_mismatch'] += 1
                    se_a = Z.score(h, s2, np.array([Z.prefix_masks(np.array(rec['orders'][f'gnn{s}']), [popcount_hex(mine)])[0],
                                                    dz['prefix']]))[0]
                    z3['se_reldiff_max_when_mismatch'] = max(z3['se_reldiff_max_when_mismatch'], rel(se_a[0], se_a[1]))
                if int(dz['thresh'].sum()) != rec['gnn'][str(s)]['thresh_n']:
                    z3['thresh_mismatch'] += 1
            full_se = set()
            for k in Z.METHODS:
                order = np.array(rec['orders'][k])
                z6['n'] += 1
                masks = Z.prefix_masks(order)
                if (sorted(order.tolist()) != list(range(Z.M)) or not np.array_equal(masks.sum(1), np.array(Z.NS_ALL))
                        or not np.all(masks[:-1] <= masks[1:]) or rec['hex35'][k] != Z.mask_hex(masks[Z.RAP - Z.NMIN])
                        or (rec['best'][k]['N'] is not None
                            and rec['hexbest'][k] != Z.mask_hex(masks[rec['best'][k]['N'] - Z.NMIN]))):
                    z6['bad'] += 1
                nb = rec['best'][k]['N']
                for n in sorted(set(NCHK) | ({nb} if nb else set())):
                    m = masks[n - Z.NMIN]
                    ind = svd_zf(h, m, s2, P)
                    i = n - Z.NMIN
                    se_rec = rec['se'][k][i]
                    ok_rec = rec['ok'][k] is True or rec['ok'][k][i]
                    z4['n'] += 1
                    if ind['rank_ok'] != ok_rec:
                        z4['rank_mismatch'] += 1
                    if se_rec is not None:
                        z4['se_rel_max'] = max(z4['se_rel_max'], rel(ind['se'], se_rec))
                        z4['peak_dev_max'] = max(z4['peak_dev_max'], abs(ind['peak'] - 1.0), abs(rec['peak'][k][i] - 1.0))
                        z4['kappa_rel_max'] = max(z4['kappa_rel_max'], rel(ind['kappa'], rec['kappa'][k][i]))
                        pw = Z.score(h, s2, m[None])[4][0]
                        z4['p_ant_vs_zf2_max'] = max(z4['p_ant_vs_zf2_max'], float(np.max(np.abs(pw - ind['p_ant'])) / P))
                        z4['resid_max'] = max(z4['resid_max'], ind['resid'])
                z5['n'] += 1
                full_se.add(rec['se'][k][-1])
                if rec['hex35'][k] is None or Z.mask_hex(masks[-1]) != 'f' * 16:
                    z5['bad'] += 1
            if len(full_se) != 1:
                z5['bad'] += 1
            for k in ('alg2', 'gnn17'):
                order = np.array(rec['orders'][k])
                for n in NCHK:
                    m = Z.prefix_masks(order, [n])
                    c2, _, ok = sc.zf_scores(h, m, P)
                    se10 = float(sc.zf_se_from_c2(c2, Z.noise_vec(s2))[0])
                    z7['n'] += 1
                    z7['se_rel_max'] = max(z7['se_rel_max'], rel(se10, rec['se'][k][n - Z.NMIN]))
    z3['ok'] = z3['thresh_mismatch'] == 0 and (z3['mask_mismatch'] == 0 or z3['se_reldiff_max_when_mismatch'] <= TOL)
    z4['ok'] = z4['se_rel_max'] <= TOL and z4['peak_dev_max'] <= TOL and z4['kappa_rel_max'] <= TOL and \
        z4['p_ant_vs_zf2_max'] <= TOL and z4['rank_mismatch'] == 0
    z5['ok'] = z5['bad'] == 0
    z6['ok'] = z6['bad'] == 0
    z7['ok'] = z7['se_rel_max'] <= TOL
    res.update(Z3_decode=z3, Z4_svd=z4, Z5_full_on=z5, Z6_orders=z6, Z7_scorers=z7)

    # Z9 与 P64 链
    ch = json.loads((cd.RESULTS_DIR / 'p64_pilot_20261203' / 'chains' / f'{D_ACC}.json').read_text())
    z9 = dict(n=0, rel_max=0.0, chain_peak_vs_full=[])
    for nz in Z.NOISES:
        for b in range(Z.B):
            v = ch['noises'][str(nz)]['prbs'][b]['vals_all']
            z9['n'] += 1
            z9['rel_max'] = max(z9['rel_max'], rel(v[-1], row['noises'][str(nz)]['prbs'][b]['se']['alg2'][-1]))
    z9['ok'] = z9['rel_max'] <= 1e-12
    res['Z9_p64'] = z9

    # D2 训练分布
    tr_e, tr_a, tr_u, tr_logit = [], [], [], {s: [] for s in Z.SEEDS}
    for d in range(300):
        Dt = sim10.drop(8, 3, 1, d)
        for nd in (-90, -70, -50):
            nzv = sim10.noise_mw(Dt['z'], nd)
            e, a, u = G.features(Dt['h'][0], 10.0, nzv)
            tr_e.append(e.reshape(-1, e.shape[-1]))
            tr_a.append(a)
            tr_u.append(u)
            with torch.no_grad():
                for s in Z.SEEDS:
                    act, _ = models[s](*(torch.from_numpy(x[None]) for x in (e, a, u)))
                    tr_logit[s].append(act[0].numpy())
    now_e, now_a, now_u = [], [], []
    for nz in Z.NOISES:
        for b in range(Z.B):
            e, a, u = G.features(D['H'][b], P, Z.noise_vec(env2.noise_mw(nz)))
            now_e.append(e.reshape(-1, e.shape[-1]))
            now_a.append(a)
            now_u.append(u)
    names_e = ['e1_snr', 'e2_rel_ap', 'e3_rel_ue', 'e4_strongest', 'e5_cos', 'e6_sin', 'e7_logamp']
    names_a = ['a1_q_rel_max', 'a2_q_rel_mean', 'a3_ratio12', 'a4_frac_same_ue']
    names_u = ['u1_best_snr', 'u2_frac_mapped']
    d2 = dict(train=dict(source='sim10.drop(8, 3, 1, d), d = 0…299, 噪声 −90/−70/−50 dBm（对数正态 σ = 4.8 dB），P = 10 mW',
                         n_states=len(tr_a)),
              now=dict(source=f'env2.drop({D_ACC}, 64, 1, 4, 50, 0)，三档噪声 × 50 PRB', n_states=len(now_a)), features={})
    for nm, tr, nw in ((names_e, tr_e, now_e), (names_a, tr_a, now_a), (names_u, tr_u, now_u)):
        T_, N_ = np.concatenate(tr), np.concatenate(nw)
        for j, n_ in enumerate(nm):
            d2['features'][n_] = dict(train=quant(T_[:, j]), now=quant(N_[:, j]))
    d2['logit'] = {str(s): dict(train=quant(np.concatenate(tr_logit[s])),
                                now=quant([x for nz in Z.NOISES for p in row['noises'][str(nz)]['prbs']
                                           for x in p['gnn'][str(s)]['logit']])) for s in Z.SEEDS}
    res['D2_distribution'] = d2

    # D3 算法 2 两种读法
    d3 = {}
    for nz in Z.NOISES:
        ps = row['noises'][str(nz)]['prbs']
        diff = [p['hex35']['alg2u'] != p['hex35']['alg2'] for p in ps]
        dse = [p['se']['alg2u'][Z.RAP - Z.NMIN] - p['se']['alg2'][Z.RAP - Z.NMIN] for p in ps]
        d3[str(nz)] = dict(frac_mask35_differs=float(np.mean(diff)), mean_se35_diff_alg2u_minus_alg2=float(np.mean(dse)))
    res['D3_alg2_readings'] = d3

    gates = ('Z1_alg2', 'Z2_gnn', 'Z3_decode', 'Z4_svd', 'Z5_full_on', 'Z6_orders', 'Z7_scorers', 'Z8_replay', 'Z9_p64')
    res['all_ok'] = all(res[g]['ok'] for g in gates)
    run.save_json('accept.json', res)
    run.log('验收', {g: res[g]['ok'] for g in gates}, 'all_ok', res['all_ok'])
    return res['all_ok']


def main():
    Z.set_dims()
    run = cd.Run('zfcmp_accept', dict(layout=D_ACC, noises=list(Z.NOISES), tol=TOL, n_check=list(NCHK)))
    cd.main_guard(run, accept)


if __name__ == '__main__':
    main()
