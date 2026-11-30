"""M1-E2：[10] 图 5/10/11 与表 I 的锚点（64 AP、10 UE、10 PRB、P_max = 1 mW/PRB）。

布局：验证 1500–1999（选 RAP_val，画 RAP 曲线），测试 A 2000–2499，测试 B 1000–1499（该场景不参与任何训练）。
逐 PRB 决策（假设 1），整载波按 SE_10 评估。噪声 {−90, −80, −70, −60, −50} dBm。
MRT：算法 1（mapped / global）、全开、SLR 前缀、前向贪心、Round Robin。
ZF：全开、算法 2 RAP = 35、算法 2 全部 RAP（曲线，RAP_val 事后只在验证集上选）、增益筛选、后向贪心、q 前缀。
另在验证布局上对 U = 5、20 计算 −80 dBm 的 RAP 曲线（图 4 的口径：相对全开的 SE 与选中 AP 数）。
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import algos10 as al
import common
import score10 as sc
import sim10

N_AP, N_UE, N_PRB = 64, 10, 10
P = sim10.p_max_mw(N_PRB)                       # 1 mW
NOISES = (-90, -80, -70, -60, -50)
SETS = dict(val=range(1500, 2000), testA=range(2000, 2500), testB=range(1000, 1500))
MRT_ALGOS = ('alg1_mapped', 'alg1_global', 'all_on', 'slr_prefix', 'greedy', 'round_robin')
ZF_ALGOS = ('all_on', 'alg2_rap35', 'gain_only', 'backward', 'q_prefix')
RAP_FIXED = 35
FIG11 = {  # 读图（−90, −70, −50 dBm）
    'mrt_alg1_mapped': (58.0, 38.5, 7.0), 'zf_all_on': (97.0, 33.0, 2.0), 'zf_alg2_rap35': (95.5, 32.0, 1.8),
    'mrt_round_robin': (46.5, 24.5, 2.0)}
EXACT = dict(fig10_mrt_heuristic_median_m60=21.5, table1_zf_all_on_kappa=0.137)
REPORTED = dict(fig10_rr_median=9.3, fig10_mrt_rl_median=21.9, table1_rr_kappa=0.146, table1_mrt_heur_kappa=0.802,
                table1_zf_heur_kappa=0.127, mrt_heur_mean_aps=51.3, mrt_rl_mean_aps=62.3)


def se10_from_c2(c2, noise):
    """ZF 完美 CSI：c2 [B, R]（nan 为不可行）→ SE_10 [R]。可行 PRB 上所有 UE 都分配。"""
    ok = np.isfinite(c2)
    num = np.where(ok, c2, 0.0).sum(0)
    nb = ok.sum(0)
    with np.errstate(divide='ignore', invalid='ignore'):
        snr = np.where(nb > 0, num[None] / (nb[None] * np.asarray(noise)[:, None]), 0.0)
    return np.log2(1 + snr).sum(0)


def rap_curve_se10(hB, noise_list, p):
    """算法 2 全部前缀（长度 U..N）的 SE_10 [K, R] 与每前缀的 κ [R]。"""
    B, U, N = hB.shape
    c2 = np.zeros((B, N - U + 1))
    kap = np.zeros(N - U + 1)
    for b in range(B):
        masks = al.prefix_candidates(al.zf_order(hB[b]), N)[U - 1:]
        c2[b], q, _ = sc.zf_scores(hB[b], masks, p)
        kap += np.nansum(c2[b][:, None] * q, axis=1) / (N * B * p)
    return np.stack([se10_from_c2(c2, nz) for nz in noise_list]), kap


def one_layout(args):
    d, U, full = args
    D = sim10.drop(N_AP, U, N_PRB, d)
    hB = D['h']
    noises = [sim10.noise_mw(D['z'], nd) for nd in NOISES]
    out = dict(d=d, U=U)
    rap_se, rap_kappa = rap_curve_se10(hB, noises, P)
    out['rap_se10'] = rap_se
    out['rap_kappa'] = rap_kappa
    if not full:
        return out
    K = len(NOISES)
    rows = {f'mrt_{a}': np.zeros((K, 5)) for a in MRT_ALGOS}
    rows.update({f'zf_{a}': np.zeros((K, 5)) for a in ZF_ALGOS})
    evals = {k: np.zeros(K) for k in rows}
    for k, nz in enumerate(noises):
        acts = {a: [] for a in MRT_ALGOS}
        zacts = {a: [] for a in ZF_ALGOS}
        ev = {a: 0 for a in list(MRT_ALGOS) + list(ZF_ALGOS)}
        for b in range(N_PRB):
            h = hB[b]
            for a, f in (('alg1_mapped', lambda: al.alg1(h, P, nz, 'mapped')),
                         ('alg1_global', lambda: al.alg1(h, P, nz, 'global')),
                         ('all_on', lambda: al.mrt_all_on(h)),
                         ('slr_prefix', lambda: al.mrt_slr_prefix(h, P, nz)),
                         ('greedy', lambda: al.mrt_greedy(h, P, nz))):
                x, e = f()
                acts[a].append(x)
                ev[a] += e
            for a, f in (('all_on', lambda: al.zf_all_on(N_AP)),
                         ('alg2_rap35', lambda: al.alg2(h, RAP_FIXED)),
                         ('gain_only', lambda: al.zf_gain_only(h, P, nz)),
                         ('backward', lambda: al.zf_backward(h, P, nz)),
                         ('q_prefix', lambda: al.zf_q_prefix(h, P, nz))):
                x, e = f()
                zacts[a].append(x)
                ev[a] += e
        acts['round_robin'] = list(al.round_robin(hB))
        for a in MRT_ALGOS:
            r = sc.evaluate(hB, 'mrt', np.stack(acts[a]), P, nz)
            rows[f'mrt_{a}'][k] = (r['se10'], r['se_prb'], r['kappa'], r['n_active'].mean(), r['served'])
            evals[f'mrt_{a}'][k] = ev.get(a, 0)
        for a in ZF_ALGOS:
            r = sc.evaluate(hB, 'zf', np.stack(zacts[a]), P, nz)
            rows[f'zf_{a}'][k] = (r['se10'], r['se_prb'], r['kappa'], r['n_active'].mean(), r['served'])
            evals[f'zf_{a}'][k] = ev[a]
    out['rows'] = rows
    out['evals'] = evals
    return out


def crossover(noises, a, b):
    """a − b 由正变负处的噪声（线性插值）；无交叉返回 None。"""
    diff = np.asarray(a) - np.asarray(b)
    for i in range(len(diff) - 1):
        if diff[i] > 0 >= diff[i + 1]:
            return float(noises[i] + (noises[i + 1] - noises[i]) * diff[i] / (diff[i] - diff[i + 1]))
    return None


def main():
    common.single_thread()
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--tag', default=None, help='同一天再次运行时的新目录后缀（不覆盖旧结果）')
    args = ap.parse_args()
    params = dict(N=N_AP, U=N_UE, B=N_PRB, p_mw=P, noises_dbm=NOISES, sets={k: [v.start, v.stop - 1] for k, v in SETS.items()},
                  rap_fixed=RAP_FIXED, rap_val_rule='最小 RAP，使验证集平均 SE_10 ≥ 0.975 × 全开（[10] 图 4 的 2.5% 损失）',
                  fig11_readings=FIG11, exact_anchors=EXACT, reported=REPORTED, root_seed=sim10.ROOT)
    run = common.Run('m1_anchor', params, tag=args.tag)
    jobs = [(d, N_UE, True) for s in ('val', 'testA', 'testB') for d in SETS[s]]
    jobs += [(d, U, False) for U in (5, 20) for d in SETS['val']]
    res = {}
    with ProcessPoolExecutor(args.workers) as ex:
        for i, out in enumerate(ex.map(one_layout, jobs, chunksize=4)):
            res[(out['d'], out['U'])] = out
            if (i + 1) % 200 == 0:
                run.log(f'{i + 1}/{len(jobs)}')
    # 原始数据
    arrays = {}
    for s in ('val', 'testA', 'testB'):
        ds = list(SETS[s])
        for key in res[(ds[0], N_UE)]['rows']:
            arrays[f'{s}_{key}'] = np.stack([res[(d, N_UE)]['rows'][key] for d in ds])
            arrays[f'{s}_{key}_evals'] = np.stack([res[(d, N_UE)]['evals'][key] for d in ds])
        arrays[f'{s}_rap_se10'] = np.stack([res[(d, N_UE)]['rap_se10'] for d in ds])
        arrays[f'{s}_rap_kappa'] = np.stack([res[(d, N_UE)]['rap_kappa'] for d in ds])
    for U in (5, 20):
        arrays[f'val_U{U}_rap_se10'] = np.stack([res[(d, U)]['rap_se10'] for d in SETS['val']])
    np.savez_compressed(run.dir / 'anchor.npz', **arrays, noises=np.array(NOISES), cols=np.array(
        ['se10', 'se_prb', 'kappa', 'n_active_per_prb', 'served']))
    # RAP_val（只用验证集）与图 4 口径
    rap_val, fig4 = {}, {}
    for k, nd in enumerate(NOISES):
        curve = arrays['val_rap_se10'][:, k].mean(0)                 # R = U..N
        rap_val[str(nd)] = int(N_UE + np.argmax(curve >= 0.975 * curve[-1]))
    k80 = NOISES.index(-80)
    for U, key in ((5, 'val_U5_rap_se10'), (10, 'val_rap_se10'), (20, 'val_U20_rap_se10')):
        curve = arrays[key][:, k80].mean(0)
        rel = curve / curve[-1]
        fig4[str(U)] = dict(rap_for_2p5pct_loss=int(U + np.argmax(rel >= 0.975)), rel_at_35=float(rel[35 - U]),
                            rel_curve=rel.tolist())
    summary = dict(rap_val=rap_val, fig4_like_zf=fig4)
    for s in ('testA', 'testB'):
        S = {}
        for k, nd in enumerate(NOISES):
            row = {}
            for key in res[(SETS[s][0], N_UE)]['rows']:
                x = arrays[f'{s}_{key}'][:, k]
                row[key] = dict(mean_se10=common.bootstrap_ci(x[:, 0]), median_se10=common.bootstrap_ci(x[:, 0], stat=np.median),
                                mean_se_prb=float(x[:, 1].mean()), kappa=common.bootstrap_ci(x[:, 2]),
                                n_active=float(x[:, 3].mean()), served=float(x[:, 4].mean()),
                                evals_per_layout=float(arrays[f'{s}_{key}_evals'][:, k].mean()))
            rv = rap_val[str(nd)]
            xr = arrays[f'{s}_rap_se10'][:, k, rv - N_UE]
            row['zf_alg2_rap_val'] = dict(rap=rv, mean_se10=common.bootstrap_ci(xr),
                                          kappa=float(arrays[f'{s}_rap_kappa'][:, rv - N_UE].mean()))
            S[str(nd)] = row
        k60 = NOISES.index(-60)
        med = S['-60']['mrt_alg1_mapped']['median_se10'][0]
        kap = S['-60']['zf_all_on']['kappa'][0]
        S['exact_anchors'] = dict(
            fig10_mrt_heuristic_median=dict(paper=21.5, ours=med, rel_diff=(med - 21.5) / 21.5,
                                            pass_10pct=abs(med - 21.5) / 21.5 <= 0.10),
            table1_zf_all_on_kappa=dict(paper=0.137, ours=kap, rel_diff=(kap - 0.137) / 0.137,
                                        pass_10pct=abs(kap - 0.137) / 0.137 <= 0.10))
        S['reported_anchors'] = dict(
            fig10_rr_median=(9.3, S['-60']['mrt_round_robin']['median_se10'][0]),
            fig10_mrt_alg1_global_median=(21.5, S['-60']['mrt_alg1_global']['median_se10'][0]),
            table1_rr_kappa=(0.146, S['-60']['mrt_round_robin']['kappa'][0]),
            table1_mrt_heur_kappa=(0.802, S['-60']['mrt_alg1_mapped']['kappa'][0]),
            table1_zf_heur_kappa=(0.127, S['-60']['zf_alg2_rap35']['kappa'][0]),
            mrt_heur_mean_aps=(51.3, S['-60']['mrt_alg1_mapped']['n_active']))
        trend = {}
        for key, vals in FIG11.items():
            ours = [S[str(nd)][key]['mean_se10'][0] for nd in (-90, -70, -50)]
            trend[key] = dict(paper=vals, ours=ours, rel_diff=[(o - v) / v for o, v in zip(ours, vals)])
        mrt_m = [S[str(nd)]['mrt_alg1_mapped']['mean_se10'][0] for nd in NOISES]
        zf_m = [S[str(nd)]['zf_all_on']['mean_se10'][0] for nd in NOISES]
        rr_m = [S[str(nd)]['mrt_round_robin']['mean_se10'][0] for nd in NOISES]
        trend['crossover_zf_all_vs_mrt_heur_dbm'] = dict(paper=-73.0, ours=crossover(NOISES, zf_m, mrt_m))
        trend['orderings'] = {
            '-90: zf_all > mrt_heur > rr': zf_m[0] > mrt_m[0] > rr_m[0],
            '-70: mrt_heur > zf_all > rr': mrt_m[2] > zf_m[2] > rr_m[2],
            '-50: mrt_heur > zf_all, zf_all≈rr': mrt_m[4] > zf_m[4]}
        S['fig11_trends'] = trend
        S['cdf_m60_raw'] = {key: arrays[f'{s}_{key}'][:, k60, 0].tolist() for key in res[(SETS[s][0], N_UE)]['rows']}
        summary[s] = S
    run.save_json('summary.json', summary)
    for s in ('testA', 'testB'):
        run.log(s, json.dumps(summary[s]['exact_anchors'], ensure_ascii=False, default=float))
        run.log(s, json.dumps(summary[s]['reported_anchors'], ensure_ascii=False, default=float))
        run.log(s, json.dumps({k: v for k, v in summary[s]['fig11_trends'].items()}, ensure_ascii=False, default=float))
    run.log('rap_val', rap_val, 'fig4', {U: fig4[U]['rap_for_2p5pct_loss'] for U in fig4})
    run.finish(True)


if __name__ == '__main__':
    main()
