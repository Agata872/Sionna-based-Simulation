"""M1-E1：图 9 小网络（8 AP、3 UE、1 PRB）的复现、全部穷举与训练标签。

对布局 0–2499、P_max ∈ {10 mW（主口径）, 1 mW（敏感性）}、噪声 {−90, −80, −70, −60, −50} dBm：
  穷举：MRT 主域（2^8）、MRT 开放域（4^8）、ZF（|S| ≥ 3 的子集）；
  基线：算法 1（mapped / global）、MRT 全开、SLR 前缀、MRT 前向贪心、Round Robin、
        ZF 全开、算法 2 全部 RAP、ZF 增益筛选、ZF 后向贪心、ZF q 前缀。
近优标签（SE ≥ 最优 − max(1e-9, 1e-3·最优)）：主域逐 AP 激活频率、开放域逐 AP 分配频率、ZF 逐 AP 激活频率。
输出 results/m1_small_<date>/small.npz（逐布局原始值）、summary.json（各口径、各噪声的均值与 95% 区间，及图 9 读图对照）。
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import algos10 as al
import common
import score10 as sc
import sim10

N_AP, N_UE, N_PRB = 8, 3, 1
POWERS = (10.0, 1.0)
NOISES = (-90, -80, -70, -60, -50)
NEAR_REL = 1e-3
MRT_ALGOS = ('exh_open', 'exh_main', 'alg1_mapped', 'alg1_global', 'all_on', 'slr_prefix', 'greedy', 'round_robin')
ZF_ALGOS = ('exh_zf', 'all_on', 'gain_only', 'backward', 'q_prefix')
FIG9 = {  # 读图（−90, −80, −70, −60, −50 dBm），见 experiments.md
    'round_robin': (15.1, 13.5, 10.7, 6.4, 2.2), 'exh_open': (23.5, 19.5, 14.7, 9.5, 4.2),
    'alg1_mapped': (19.4, 17.1, 13.4, 9.3, 4.1), 'zf_all_on': (36.3, 26.4, 16.7, 7.7, 2.0)}


def near_mask(se):
    best = np.max(se)
    return se >= best - max(1e-9, NEAR_REL * abs(best))


def one_layout(d):
    D = sim10.drop(N_AP, N_UE, N_PRB, d)
    h = D['h'][0]
    K = len(NOISES)
    out = {}
    for pi, p in enumerate(POWERS):
        noises = [sim10.noise_mw(D['z'], nd) for nd in NOISES]
        masks, a_main, se_main = al.exhaustive_mrt_main(h, p, noises)
        a_open, se_open = al.exhaustive_mrt_open(h, p, noises)
        zm, se_zf = al.exhaustive_zf(h, p, noises)
        mrt = np.zeros((K, len(MRT_ALGOS)))
        mrt_nact = np.zeros((K, len(MRT_ALGOS)))
        zf = np.zeros((K, len(ZF_ALGOS)))
        zf_nact = np.zeros((K, len(ZF_ALGOS)))
        rap = np.zeros((K, N_AP - N_UE + 1))
        lab_main = np.zeros((K, N_AP))
        lab_open = np.zeros((K, N_AP, N_UE + 1))
        lab_zf = np.zeros((K, N_AP))
        evals = {}
        for k, nz in enumerate(noises):
            i_open, i_main, i_zf = np.argmax(se_open[k]), np.argmax(se_main[k]), np.argmax(se_zf[k])
            acts = dict(exh_open=a_open[i_open], exh_main=a_main[i_main])
            acts['alg1_mapped'], evals['alg1_mapped'] = al.alg1(h, p, nz, 'mapped')
            acts['alg1_global'], evals['alg1_global'] = al.alg1(h, p, nz, 'global')
            acts['all_on'], _ = al.mrt_all_on(h)
            acts['slr_prefix'], evals['slr_prefix'] = al.mrt_slr_prefix(h, p, nz)
            acts['greedy'], evals['greedy'] = al.mrt_greedy(h, p, nz)
            acts['round_robin'] = al.round_robin(D['h'])[0]
            for j, name in enumerate(MRT_ALGOS):
                mrt[k, j] = al.mrt_se_batch(h, p, acts[name][None], [nz])[0, 0]
                mrt_nact[k, j] = (acts[name] >= 0).sum()
            zacts = dict(exh_zf=zm[i_zf])
            zacts['all_on'], _ = al.zf_all_on(N_AP)
            zacts['gain_only'], evals['gain_only'] = al.zf_gain_only(h, p, nz)
            zacts['backward'], evals['backward'] = al.zf_backward(h, p, nz)
            zacts['q_prefix'], evals['q_prefix'] = al.zf_q_prefix(h, p, nz)
            for j, name in enumerate(ZF_ALGOS):
                zf[k, j] = al.zf_se_batch(h, p, zacts[name][None], [nz])[0, 0]
                zf_nact[k, j] = zacts[name].sum()
            rap[k] = al.zf_rap_curve(h, p, nz)
            nm = near_mask(se_main[k])
            lab_main[k] = masks[nm].mean(0)
            no = near_mask(se_open[k])
            lab_open[k] = (a_open[no][:, :, None] == np.arange(-1, N_UE)).mean(0)
            nzf = near_mask(se_zf[k])
            lab_zf[k] = zm[nzf].mean(0)
        out[pi] = dict(mrt=mrt, mrt_nact=mrt_nact, zf=zf, zf_nact=zf_nact, rap=rap, lab_main=lab_main,
                       lab_open=lab_open, lab_zf=lab_zf, evals=evals)
    return d, out


def main():
    common.single_thread()
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--layouts', type=int, default=2500)
    ap.add_argument('--tag', default=None, help='同一天再次运行时的新目录后缀（不覆盖旧结果）')
    args = ap.parse_args()
    params = dict(N=N_AP, U=N_UE, B=N_PRB, powers_mw=POWERS, noises_dbm=NOISES, near_rel=NEAR_REL,
                  layouts=args.layouts, mrt_algos=MRT_ALGOS, zf_algos=ZF_ALGOS, root_seed=sim10.ROOT)
    run = common.Run('m1_small', params, tag=args.tag)
    L = args.layouts
    res = {}
    with ProcessPoolExecutor(args.workers) as ex:
        for i, (d, out) in enumerate(ex.map(one_layout, range(L), chunksize=8)):
            res[d] = out
            if (i + 1) % 250 == 0:
                run.log(f'{i + 1}/{L} 布局完成')
    arrays = {}
    for pi, p in enumerate(POWERS):
        tag = f'p{int(p)}'
        for key in ('mrt', 'mrt_nact', 'zf', 'zf_nact', 'rap', 'lab_main', 'lab_open', 'lab_zf'):
            arrays[f'{tag}_{key}'] = np.stack([res[d][pi][key] for d in range(L)])
    np.savez_compressed(run.dir / 'small.npz', **arrays, noises=np.array(NOISES), powers=np.array(POWERS),
                        mrt_algos=np.array(MRT_ALGOS), zf_algos=np.array(ZF_ALGOS))
    test = np.arange(2000, min(2500, L))
    summary = {}
    for pi, p in enumerate(POWERS):
        tag = f'p{int(p)}'
        mrt, zf = arrays[f'{tag}_mrt'][test], arrays[f'{tag}_zf'][test]
        s = {}
        for k, nd in enumerate(NOISES):
            row = {}
            for j, name in enumerate(MRT_ALGOS):
                row[f'mrt_{name}'] = common.bootstrap_ci(mrt[:, k, j])
            for j, name in enumerate(ZF_ALGOS):
                row[f'zf_{name}'] = common.bootstrap_ci(zf[:, k, j])
            row['mrt_alg1_mapped_rel_gap_to_exh_main'] = common.bootstrap_ci(1 - mrt[:, k, 2] / mrt[:, k, 1])
            row['mrt_domain_gap_main_vs_open'] = common.bootstrap_ci(1 - mrt[:, k, 1] / mrt[:, k, 0])
            row['zf_all_on_rel_gap_to_exh'] = common.bootstrap_ci(1 - zf[:, k, 1] / zf[:, k, 0])
            row['zf_all_on_is_opt_frac'] = float(np.mean(zf[:, k, 1] >= zf[:, k, 0] - 1e-9))
            row['rap_mean_se'] = arrays[f'{tag}_rap'][test][:, k].mean(0).tolist()
            row['mean_nact_mrt'] = dict(zip(MRT_ALGOS, mrt_nact_mean(arrays, tag, test, k)))
            s[str(nd)] = row
        fig9 = {}
        for name, vals in FIG9.items():
            ours = [s[str(nd)][f'mrt_{name}' if not name.startswith('zf_') else 'zf_all_on'][0] for nd in NOISES]
            fig9[name] = dict(paper=vals, ours=ours, rel_diff=[(o - v) / v for o, v in zip(ours, vals)])
        s['fig9_compare'] = fig9
        summary[tag] = s
    run.save_json('summary.json', summary)
    run.log(json.dumps({t: {nd: {k: v for k, v in summary[t][nd].items() if k in (
        'mrt_exh_open', 'mrt_exh_main', 'mrt_alg1_mapped', 'zf_exh_zf', 'zf_all_on', 'mrt_round_robin')}
        for nd in map(str, NOISES)} for t in summary}, ensure_ascii=False, default=float))
    run.finish(True)


def mrt_nact_mean(arrays, tag, test, k):
    return arrays[f'{tag}_mrt_nact'][test][:, k].mean(0).tolist()


if __name__ == '__main__':
    main()
