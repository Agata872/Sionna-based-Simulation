"""DFH-20261203-03 · 汇总、配对统计与两张图（只读扫描行文件，不启动仿真；登记见主题根 experiments.md 的 ZC-S1）。

统计（运行前登记）：
  布局级值 = 50 个 PRB 的均值（秩判据未通过的 PRB 记 0 = 不发射，并单列计数）；再对布局等权平均。
  GNN 主值 'gnn' = 三个权重种子在布局内等权平均（gnn17、gnn37、gnn71 另列）；'gnnL' 为 logit 序敏感性的种子平均。
  区间 = 按布局配对 bootstrap 的 95% 百分位区间（5,000 次，种子 20261203；所有统计量共用同一组重抽样下标）。
  主判定：每档噪声 N = 35 的 GNN − 算法 2；下界 > 0 记“GNN 高”，上界 < 0 记“算法 2 高”，否则“未分辨出方向”。其它 N 只作描述。
  等预算最大 SE：每个方法在自己的 61 个前缀上取最大（并列取最小 N）；报告其均值、N* 分布、全开均值，与固定 RAP 表分开。
  参照线：P64 后向删除链（results/<--p64>/chains，同信道、同 zf2 理想打分，每个 PRB 约 2,000 次打分），只作背景，不参与判定。
产出（results/zfcmp_summary_YYYYMMDD[_tag]/）：
  layouts.csv（每 (噪声, 方法, 布局, N) 的布局级均值、秩失败数、平均峰值功率比与 κ）、points.csv/json（均值与区间）、
  pairs.csv（配对差、区间、判定、布局与 PRB 层面胜负计数）、best.csv（等预算最大 SE）、prb35.csv.gz（逐 PRB 的 N = 35 与最佳前缀掩码、
  SE 与 GNN 诊断）、diagnostics.json、counterexamples.json、tables.md、figcheck.json、replay.md；
  图 fig_se_vs_N.pdf/png（mean sum SE 对 N）与 fig_diff_vs_N.pdf/png（GNN − 算法 2 配对差，上排全范围、下排 N ≥ 24 放大）。
"""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

import common_dfh as cd
import zfcmp as Z

N_BOOT, SEED_BOOT = 5000, 20261203
NS = np.array(Z.NS_ALL)
I35 = Z.RAP - Z.NMIN
TAB_N = (4, 8, 16, 24, 32, 35, 48, 64)
AGG = dict(gnn=tuple(f'gnn{s}' for s in Z.SEEDS), gnnL=tuple(f'gnnL{s}' for s in Z.SEEDS))
ALL_M = Z.METHODS + tuple(AGG)
CONTRASTS = [('gnn', 'alg2'), ('gnn17', 'alg2'), ('gnn37', 'alg2'), ('gnn71', 'alg2'), ('gnnL', 'alg2'), ('alg2u', 'alg2'),
             ('gnn17', 'gnn37'), ('gnn17', 'gnn71'), ('gnn37', 'gnn71'), ('gnn', 'gnnL')]
NAME = dict(alg2='Algorithm 2 (TWC)', gnn='GNN v0 (frozen decode, mean of 3 seeds)', gnnL='GNN v0, logit order (sensitivity)',
            alg2u='Algorithm 2, alt. reading', p64chain='P64 backward chain (reference)')
C_ALG2, C_GNN, C_GNNL, C_REF, TEXT2 = '#257de0', '#f47230', '#00b894', '#888888', '#666666'


# ---------------------------------------------------------------- 读取与布局级表

def extract(rows, chains):
    """→ layouts 排序、Y[m][noise] [L, 61]、RF（秩失败数）、PK/KA（峰值比/κ 布局均值）、BS/BN（最佳 SE/N 布局均值）、
    NSTAR[m][noise] 逐 PRB 的 N* 列表、PRB[m][noise] [L, 50, 61]、CH[noise] [L, 61]。"""
    layouts = sorted(rows)
    L = len(layouts)
    out = dict(layouts=layouts, Y={}, RF={}, PK={}, KA={}, BS={}, BN={}, NSTAR={}, PRB={}, PBS={}, CH={})
    for m in Z.METHODS:
        for k in ('Y', 'RF', 'PK', 'KA', 'BS', 'BN', 'NSTAR', 'PRB', 'PBS'):
            out[k][m] = {}
        for nz in Z.NOISES:
            prb = np.zeros((L, Z.B, len(NS)))
            rf = np.zeros((L, len(NS)), int)
            pk = np.zeros((L, len(NS)))
            ka = np.zeros((L, len(NS)))
            bs = np.zeros((L, Z.B))
            bn = np.zeros((L, Z.B))
            for i, d in enumerate(layouts):
                for p in rows[d]['noises'][str(nz)]['prbs']:
                    se = np.array([np.nan if x is None else x for x in p['se'][m]])
                    prb[i, p['b']] = np.where(np.isfinite(se), se, 0.0)
                    rf[i] += ~np.isfinite(se)
                    pk[i] += np.nan_to_num(np.array([np.nan if x is None else x for x in p['peak'][m]])) / Z.B
                    ka[i] += np.nan_to_num(np.array([np.nan if x is None else x for x in p['kappa'][m]])) / Z.B
                    bs[i, p['b']] = p['best'][m]['se'] if p['best'][m]['se'] is not None else 0.0
                    bn[i, p['b']] = p['best'][m]['N'] if p['best'][m]['N'] is not None else np.nan
            out['PRB'][m][nz] = prb
            out['Y'][m][nz] = prb.mean(1)
            out['RF'][m][nz] = rf
            out['PK'][m][nz] = pk
            out['KA'][m][nz] = ka
            out['PBS'][m][nz] = bs
            out['BS'][m][nz] = bs.mean(1)
            out['BN'][m][nz] = np.nanmean(bn, 1)
            out['NSTAR'][m][nz] = bn
    for a, ms in AGG.items():
        for k in ('Y', 'BS', 'BN', 'PRB', 'PBS'):
            out[k][a] = {nz: np.mean([out[k][m][nz] for m in ms], 0) for nz in Z.NOISES}
        out['NSTAR'][a] = {nz: np.concatenate([out['NSTAR'][m][nz] for m in ms], 1) for nz in Z.NOISES}
        out['RF'][a] = {nz: sum(out['RF'][m][nz] for m in ms) for nz in Z.NOISES}
    for nz in Z.NOISES:
        out['CH'][nz] = np.array([np.mean([p['vals_all'] for p in chains[d]['noises'][str(nz)]['prbs']], 0)
                                  for d in layouts]) if chains else None
    return out


def boot_idx(L):
    return np.random.default_rng(SEED_BOOT).integers(0, L, size=(N_BOOT, L))


def ci(y, idx):
    """y [L] 或 [L, n] → mean, lo, hi（沿布局重抽样）。"""
    y = np.asarray(y, float)
    bm = y[idx].mean(1)
    return y.mean(0), np.percentile(bm, 2.5, axis=0), np.percentile(bm, 97.5, axis=0)


def verdict(lo, hi):
    return 'GNN 高' if lo > 0 else ('算法 2 高' if hi < 0 else '未分辨出方向')


def build(X):
    layouts = X['layouts']
    L = len(layouts)
    idx = boot_idx(L)
    pts, prs, lay, best = [], [], [], []
    for nz in Z.NOISES:
        for m in ALL_M + (('p64chain',) if X['CH'][nz] is not None else ()):
            y = X['CH'][nz] if m == 'p64chain' else X['Y'][m][nz]
            mu, lo, hi = ci(y, idx)
            for j, n in enumerate(NS):
                pts.append(dict(noise=nz, method=m, N=int(n), mean=float(mu[j]), lo=float(lo[j]), hi=float(hi[j]), n_layouts=L,
                                n_rank_fail=(0 if m == 'p64chain' else int(X['RF'][m][nz][:, j].sum()))))
            if m in Z.METHODS:
                for i, d in enumerate(layouts):
                    for j, n in enumerate(NS):
                        lay.append(dict(noise=nz, method=m, d=d, N=int(n), mean_se=float(y[i, j]),
                                        n_rank_fail=int(X['RF'][m][nz][i, j]), mean_peak=float(X['PK'][m][nz][i, j]),
                                        mean_kappa=float(X['KA'][m][nz][i, j])))
        for a, b in CONTRASTS:
            dy = X['Y'][a][nz] - X['Y'][b][nz]
            mu, lo, hi = ci(dy, idx)
            pa, pb = X['PRB'][a][nz], X['PRB'][b][nz]
            for j, n in enumerate(NS):
                prs.append(dict(noise=nz, a=a, b=b, N=int(n), diff=float(mu[j]), lo=float(lo[j]), hi=float(hi[j]),
                                verdict=verdict(lo[j], hi[j]), primary=(a, b) == ('gnn', 'alg2') and n == Z.RAP,
                                n_layout_pos=int((dy[:, j] > 0).sum()), n_layout_neg=int((dy[:, j] < 0).sum()),
                                prb_a_gt_b=int((pa[:, :, j] > pb[:, :, j]).sum()), prb_eq=int((pa[:, :, j] == pb[:, :, j]).sum()),
                                prb_a_lt_b=int((pa[:, :, j] < pb[:, :, j]).sum()), n_prb=int(pa[:, :, j].size)))
        full = X['Y']['alg2'][nz][:, -1]
        for m in ('alg2', 'gnn17', 'gnn37', 'gnn71', 'gnn', 'gnnL', 'alg2u'):
            bs = X['BS'][m][nz]
            bm, blo, bhi = ci(bs, idx)
            fm, flo, fhi = ci(full, idx)
            gm, glo, ghi = ci(bs - full, idx)
            nm, nlo, nhi = ci(X['BN'][m][nz], idx)
            ns = X['NSTAR'][m][nz].ravel()
            ns = ns[np.isfinite(ns)]
            rec = dict(noise=nz, method=m, best_mean=float(bm), best_lo=float(blo), best_hi=float(bhi),
                       full_on_mean=float(fm), full_on_lo=float(flo), full_on_hi=float(fhi),
                       best_minus_full=float(gm), best_minus_full_lo=float(glo), best_minus_full_hi=float(ghi),
                       nstar_mean=float(nm), nstar_lo=float(nlo), nstar_hi=float(nhi), n_prb=int(ns.size),
                       nstar_min=float(ns.min()), nstar_p5=float(np.percentile(ns, 5)), nstar_p25=float(np.percentile(ns, 25)),
                       nstar_p50=float(np.percentile(ns, 50)), nstar_frac_64=float(np.mean(ns == 64)),
                       nstar_frac_ge_48=float(np.mean(ns >= 48)))
            if m != 'alg2':
                dm, dlo, dhi = ci(bs - X['BS']['alg2'][nz], idx)
                pa, pb = X['PBS'][m][nz], X['PBS']['alg2'][nz]
                rec.update(best_diff_vs_alg2=float(dm), best_diff_lo=float(dlo), best_diff_hi=float(dhi),
                           best_verdict=verdict(dlo, dhi), prb_best_gt_alg2=int((pa > pb).sum()),
                           prb_best_eq_alg2=int((pa == pb).sum()), prb_best_lt_alg2=int((pa < pb).sum()))
            best.append(rec)
    return pts, prs, lay, best


# ---------------------------------------------------------------- 诊断与反例

def qd(x):
    x = np.asarray(x, float)
    return dict(min=float(x.min()), p5=float(np.percentile(x, 5)), p50=float(np.percentile(x, 50)),
                p95=float(np.percentile(x, 95)), max=float(x.max()), mean=float(x.mean()))


def diagnostics(rows, X):
    layouts = X['layouts']
    out = dict(gnn={}, rank_fail={}, seed_agreement={}, alg2_noise_independent=True)
    for nz in Z.NOISES:
        out['gnn'][str(nz)] = {}
        for s in Z.SEEDS:
            g = [p['gnn'][str(s)] for d in layouts for p in rows[d]['noises'][str(nz)]['prbs']]
            out['gnn'][str(nz)][str(s)] = dict(
                n_states=len(g), n_sat=qd([x['n_sat'] for x in g]), tie_max=qd([x['tie_max'] for x in g]),
                thresh_n=qd([x['thresh_n'] for x in g]), overlap35_alg2=qd([x['overlap35_alg2'] for x in g]),
                spearman_logit_vs_pw=qd([x['spearman_logit_vs_pw'] for x in g]),
                frac_frozen_vs_logit_set_differs={str(n): float(np.mean([n in x['diff_frozen_logit_N'] for x in g]))
                                                  for n in TAB_N},
                max_N_frozen_vs_logit_differs=int(max(max(x['diff_frozen_logit_N'] or [0]) for x in g)),
                logit=qd([v for x in g for v in x['logit']]))
        ps = [p for d in layouts for p in rows[d]['noises'][str(nz)]['prbs']]
        out['seed_agreement'][str(nz)] = dict(
            frac_hex35_all_three_equal=float(np.mean([len({p['hex35'][f'gnn{s}'] for s in Z.SEEDS}) == 1 for p in ps])),
            frac_hex35_gnn17_eq_alg2=float(np.mean([p['hex35']['gnn17'] == p['hex35']['alg2'] for p in ps])))
        out['rank_fail'][str(nz)] = {m: int(X['RF'][m][nz].sum()) for m in Z.METHODS}
    for d in layouts:
        for b in range(Z.B):
            if len({tuple(rows[d]['noises'][str(nz)]['prbs'][b]['orders']['alg2']) for nz in Z.NOISES}) != 1:
                out['alg2_noise_independent'] = False
    return out


def counterexamples(rows, X):
    layouts = X['layouts']
    out = dict(n35_gnn_loses_most=[], n35_gnn_wins_most=[], spearman_lowest=[], frozen_vs_logit_N4=[],
               layout_sign_opposite_n35=[], gnn_wins35_loses_best=[], rank_failures=[])
    for nz in Z.NOISES:
        g, a = X['PRB']['gnn'][nz][:, :, I35], X['PRB']['alg2'][nz][:, :, I35]
        dif = g - a
        for key, order in (('n35_gnn_loses_most', np.argsort(dif, axis=None)[:3]),
                           ('n35_gnn_wins_most', np.argsort(-dif, axis=None)[:3])):
            for f in order:
                i, b = np.unravel_index(f, dif.shape)
                p = rows[layouts[i]]['noises'][str(nz)]['prbs'][b]
                out[key].append(dict(noise=nz, d=layouts[i], b=int(b), gnn_mean3=float(g[i, b]), alg2=float(a[i, b]),
                                     diff=float(dif[i, b]), gnn17=p['se']['gnn17'][I35],
                                     hex35_alg2=p['hex35']['alg2'], hex35_gnn17=p['hex35']['gnn17'],
                                     overlap35_gnn17=p['gnn']['17']['overlap35_alg2'],
                                     alg2_order_head=p['orders']['alg2'][:12], gnn17_order_head=p['orders']['gnn17'][:12]))
        for s in Z.SEEDS:
            cand = [(p['gnn'][str(s)]['spearman_logit_vs_pw'], d, p['b']) for d in layouts
                    for p in rows[d]['noises'][str(nz)]['prbs']]
            r, d, b = min(cand)
            p = rows[d]['noises'][str(nz)]['prbs'][b]
            out['spearman_lowest'].append(dict(noise=nz, seed=s, d=d, b=b, spearman=r,
                                               se35_gnn=p['se'][f'gnn{s}'][I35], se35_alg2=p['se']['alg2'][I35],
                                               gnn_order_head=p['orders'][f'gnn{s}'][:10], alg2_order_head=p['orders']['alg2'][:10]))
        gl, gf = X['PRB']['gnnL17'][nz][:, :, 0], X['PRB']['gnn17'][nz][:, :, 0]
        f = int(np.argmax(gl - gf))
        i, b = np.unravel_index(f, gl.shape)
        p = rows[layouts[i]]['noises'][str(nz)]['prbs'][b]
        out['frozen_vs_logit_N4'].append(dict(noise=nz, d=layouts[i], b=int(b), seed=17, se4_frozen=float(gf[i, b]),
                                              se4_logit=float(gl[i, b]), se4_alg2=p['se']['alg2'][0],
                                              n_sat=p['gnn']['17']['n_sat'], frozen_head=p['orders']['gnn17'][:6],
                                              logit_head=p['orders']['gnnL17'][:6],
                                              logits_head=[round(p['gnn']['17']['logit'][j], 3) for j in p['orders']['gnn17'][:6]]))
        dy = X['Y']['gnn'][nz][:, I35] - X['Y']['alg2'][nz][:, I35]
        sgn = np.sign(dy.mean())
        out['layout_sign_opposite_n35'] += [dict(noise=nz, d=layouts[i], diff=float(dy[i]), pooled_mean=float(dy.mean()))
                                            for i in range(len(layouts)) if np.sign(dy[i]) == -sgn]
        pb_g, pb_a = X['PBS']['gnn'][nz], X['PBS']['alg2'][nz]
        mask = (dif > 0) & (pb_g < pb_a)
        out['gnn_wins35_loses_best'].append(dict(noise=nz, n_prb=int(mask.sum()), n_total=int(mask.size)))
        for m in Z.METHODS:
            if X['RF'][m][nz].sum():
                out['rank_failures'].append(dict(noise=nz, method=m, n=int(X['RF'][m][nz].sum())))
    return out


# ---------------------------------------------------------------- 图

def style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'legend.fontsize': 7.5,
                         'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'axes.edgecolor': '#999999',
                         'axes.linewidth': 0.6, 'xtick.color': '#444444', 'ytick.color': '#444444',
                         'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.5, 'pdf.fonttype': 42,
                         'ps.fonttype': 42, 'font.family': 'DejaVu Sans', 'savefig.dpi': 200})
    return plt


def ser(pts, nz, m):
    s = sorted([p for p in pts if p['noise'] == nz and p['method'] == m], key=lambda p: p['N'])
    return np.array([p['N'] for p in s]), np.array([p['mean'] for p in s]), np.array([p['lo'] for p in s]), \
        np.array([p['hi'] for p in s])


def fig_se(plt, pts, L, outdir, check):
    fig, axs = plt.subplots(1, 3, figsize=(11.0, 3.8))
    for j, nz in enumerate(Z.NOISES):
        ax = axs[j]
        if any(p['method'] == 'p64chain' for p in pts):
            x, y, _, _ = ser(pts, nz, 'p64chain')
            ax.plot(x, y, color=C_REF, lw=1.0, ls=(0, (1, 1.5)), zorder=2, label=NAME['p64chain'])
            check.append(dict(fig='se_vs_N', noise=nz, line='p64chain', ys=y.tolist()))
        for m, col, ls, lw in (('alg2', C_ALG2, '-', 1.6), ('gnn', C_GNN, '-', 1.6), ('gnnL', C_GNNL, (0, (4, 2)), 1.1)):
            x, y, lo, hi = ser(pts, nz, m)
            if m != 'gnnL':
                ax.fill_between(x, lo, hi, color=col, alpha=0.18, lw=0, zorder=2)
            ax.plot(x, y, color=col, lw=lw, ls=ls, zorder=3, label=NAME[m])
            i35 = int(np.flatnonzero(x == Z.RAP)[0])
            if m != 'gnnL':
                ax.plot([Z.RAP], [y[i35]], marker='o', ms=4.5, color=col, mec='white', mew=0.8, zorder=4)
            check.append(dict(fig='se_vs_N', noise=nz, line=m, ys=y.tolist()))
        ax.axvline(Z.RAP, color='#bbbbbb', lw=0.8, ls=':', zorder=1)
        ax.set_xlim(2, 66)
        ax.set_xticks([4, 8, 16, 24, 35, 48, 64])
        ax.set_title(f'noise {nz} dBm')
        ax.set_xlabel('activated APs per PRB, N (prefix of each method\'s ranking)')
    axs[0].set_ylabel('mean sum SE (bit/s/Hz)')
    h, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h, l_, loc='upper center', ncol=len(l_), frameon=False, bbox_to_anchor=(0.5, 0.955), fontsize=7.2)
    fig.suptitle('ZF, ideal fronthaul: GNN v0 vs Algorithm 2 — 64 single-antenna APs, 4 UE, 50 PRB, same channel, '
                 'power and noise per PRB', y=0.995, fontsize=9)
    fig.text(0.5, 0.005, f'Mean over {L} layouts of the 50-PRB mean; bands: 95% layout bootstrap ({N_BOOT}, seed {SEED_BOOT}). '
             f'Dotted vertical line: pre-registered RAP = 35. GNN frozen decode = float32 sigmoid + stable sort (saturated '
             f'ties fall back to AP index); dashed green = same logits sorted directly (sensitivity).',
             ha='center', va='bottom', fontsize=6.0, color=TEXT2, wrap=True)
    fig.subplots_adjust(left=0.055, right=0.99, top=0.82, bottom=0.2, wspace=0.2)
    for ext in ('pdf', 'png'):
        fig.savefig(outdir / f'fig_se_vs_N.{ext}')
    plt.close(fig)


def fig_diff(plt, prs, L, outdir, check):
    fig, axs = plt.subplots(2, 3, figsize=(11.0, 5.6))
    seeds_ls = {17: (0, (1, 1)), 37: (0, (3, 1.5)), 71: (0, (5, 1.5, 1, 1.5))}
    for j, nz in enumerate(Z.NOISES):
        for r in range(2):
            ax = axs[r, j]
            for (a, b), col, lw, ls, lab in ((('gnn', 'alg2'), C_GNN, 1.6, '-', 'GNN (mean of 3 seeds) − Alg. 2'),
                                             (('gnnL', 'alg2'), C_GNNL, 1.1, (0, (4, 2)), 'GNN logit order − Alg. 2 (sensitivity)')):
                s = sorted([p for p in prs if p['noise'] == nz and p['a'] == a and p['b'] == b], key=lambda p: p['N'])
                x = np.array([p['N'] for p in s])
                y = np.array([p['diff'] for p in s])
                lo, hi = np.array([p['lo'] for p in s]), np.array([p['hi'] for p in s])
                sel = x >= (24 if r == 1 else 0)
                if a == 'gnn':
                    ax.fill_between(x[sel], lo[sel], hi[sel], color=col, alpha=0.2, lw=0, zorder=2, label='95% CI (layouts)')
                ax.plot(x[sel], y[sel], color=col, lw=lw, ls=ls, zorder=3, label=lab)
                if a == 'gnn':
                    i35 = int(np.flatnonzero(x == Z.RAP)[0])
                    ax.errorbar([Z.RAP], [y[i35]], yerr=[[y[i35] - lo[i35]], [hi[i35] - y[i35]]], fmt='o', ms=4.5,
                                color=col, mec='white', mew=0.8, capsize=2.5, lw=1.0, zorder=5)
                    if r == 0:
                        check.append(dict(fig='diff_vs_N', noise=nz, line='gnn-alg2', ys=y.tolist()))
            for sd in Z.SEEDS:
                s = sorted([p for p in prs if p['noise'] == nz and p['a'] == f'gnn{sd}' and p['b'] == 'alg2'],
                           key=lambda p: p['N'])
                x = np.array([p['N'] for p in s])
                y = np.array([p['diff'] for p in s])
                sel = x >= (24 if r == 1 else 0)
                ax.plot(x[sel], y[sel], color=TEXT2, lw=0.7, ls=seeds_ls[sd], zorder=2, label=f'seed {sd} − Alg. 2')
            ax.axhline(0, color='#444444', lw=0.7, zorder=1)
            ax.axvline(Z.RAP, color='#bbbbbb', lw=0.8, ls=':', zorder=1)
            if r == 0:
                ax.set_title(f'noise {nz} dBm')
                ax.set_xlim(2, 66)
                ax.set_xticks([4, 8, 16, 24, 35, 48, 64])
            else:
                ax.set_xlim(23, 65)
                ax.set_xticks([24, 30, 35, 40, 48, 56, 64])
                ax.set_xlabel('activated APs per PRB, N')
        axs[0, j].set_ylabel('Δ mean sum SE (bit/s/Hz)' if j == 0 else '')
        axs[1, j].set_ylabel('zoom N ≥ 24' if j == 0 else '')
    h, l_ = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.965), fontsize=7.2)
    fig.suptitle('Paired difference, GNN v0 − Algorithm 2 (same N, same PRB states)', y=0.997, fontsize=9)
    fig.text(0.5, 0.005, f'Layout-paired bootstrap ({N_BOOT}, seed {SEED_BOOT}) over {L} layouts; seeds averaged within '
             f'layout first. Point with bar: pre-registered primary comparison at N = 35. Bottom row: same data, N ≥ 24.',
             ha='center', va='bottom', fontsize=6.0, color=TEXT2)
    fig.subplots_adjust(left=0.065, right=0.99, top=0.86, bottom=0.1, wspace=0.22, hspace=0.25)
    for ext in ('pdf', 'png'):
        fig.savefig(outdir / f'fig_diff_vs_N.{ext}')
    plt.close(fig)


# ---------------------------------------------------------------- 表

def write_csv(path, recs):
    cols = list(dict.fromkeys(k for r in recs for k in r))
    op = gzip.open if str(path).endswith('.gz') else open
    with op(path, 'wt', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in recs:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})


def prb_rows(rows):
    out = []
    for d in sorted(rows):
        for nz in Z.NOISES:
            for p in rows[d]['noises'][str(nz)]['prbs']:
                for m in Z.METHODS:
                    rec = dict(d=d, noise=nz, b=p['b'], method=m, hex35=p['hex35'][m], se35=p['se'][m][I35],
                               best_N=p['best'][m]['N'], best_se=p['best'][m]['se'], hexbest=p['hexbest'][m],
                               se_full=p['se'][m][-1], n_rank_fail=p['n_rank_fail'][m])
                    if m.startswith('gnn'):
                        g = p['gnn'][m.lstrip('gnnL')]
                        rec.update(n_sat=g['n_sat'], tie_max=g['tie_max'], thresh_n=g['thresh_n'],
                                   overlap35_alg2=g['overlap35_alg2'], spearman=g['spearman_logit_vs_pw'])
                    else:
                        rec.update(n_sat='', tie_max='', thresh_n='', overlap35_alg2='', spearman='')
                    out.append(rec)
    return out


def f4(x):
    return f'{x:.4f}'


def tables_md(src, layouts, pts, prs, best, diag, cex, extra):
    P = {(p['noise'], p['method'], p['N']): p for p in pts}
    R = {(p['noise'], p['a'], p['b'], p['N']): p for p in prs}
    L = [f'# DFH-20261203-03 汇总（源 `{src}`，布局 {layouts[0]}–{layouts[-1]}，共 {len(layouts)} 个）\n',
         '布局级 = 50 PRB 均值；再对布局等权平均。GNN = 三个权重种子在布局内的平均。方括号为按布局配对自举 95% 区间'
         f'（{N_BOOT} 次，种子 {SEED_BOOT}）。\n',
         '## 1. 预登记主对照：N = 35（固定 RAP）\n',
         '| 噪声 | 算法 2 | GNN（冻结） | GNN − 算法 2 | 判定 | 布局 +/− | PRB GNN 高/相等/低 | 种子 17/37/71 − 算法 2 | logit 序 − 算法 2 | 算法 2 另一读法 − 算法 2 |',
         '|---|---|---|---|---|---|---|---|---|---|']
    for nz in Z.NOISES:
        a, g = P[(nz, 'alg2', 35)], P[(nz, 'gnn', 35)]
        r = R[(nz, 'gnn', 'alg2', 35)]
        sd = ' / '.join(f"{R[(nz, f'gnn{s}', 'alg2', 35)]['diff']:+.4f}" for s in Z.SEEDS)
        rl, ru = R[(nz, 'gnnL', 'alg2', 35)], R[(nz, 'alg2u', 'alg2', 35)]
        L.append(f"| {nz} | {f4(a['mean'])} [{f4(a['lo'])}, {f4(a['hi'])}] | {f4(g['mean'])} [{f4(g['lo'])}, {f4(g['hi'])}] | "
                 f"{r['diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] | {r['verdict']} | {r['n_layout_pos']}/{r['n_layout_neg']} | "
                 f"{r['prb_a_gt_b']}/{r['prb_eq']}/{r['prb_a_lt_b']} | {sd} | {rl['diff']:+.4f} [{rl['lo']:+.4f}, {rl['hi']:+.4f}] | "
                 f"{ru['diff']:+.4f} [{ru['lo']:+.4f}, {ru['hi']:+.4f}] |")
    L += ['\n## 2. 固定 RAP 曲线（描述性）：GNN − 算法 2\n', '| 噪声 | ' + ' | '.join(f'N = {n}' for n in TAB_N) + ' |',
          '|---|' + '---|' * len(TAB_N)]
    for nz in Z.NOISES:
        L.append(f'| {nz} | ' + ' | '.join(f"{R[(nz, 'gnn', 'alg2', n)]['diff']:+.4f} [{R[(nz, 'gnn', 'alg2', n)]['lo']:+.4f}, "
                                           f"{R[(nz, 'gnn', 'alg2', n)]['hi']:+.4f}]" for n in TAB_N) + ' |')
    L += ['\n均值（算法 2 / GNN 冻结 / GNN logit 序 / P64 后向链参照）：\n',
          '| 噪声 | ' + ' | '.join(f'N = {n}' for n in TAB_N) + ' |', '|---|' + '---|' * len(TAB_N)]
    for nz in Z.NOISES:
        cells = []
        for n in TAB_N:
            c = (P[(nz, 'p64chain', n)]['mean'] if (nz, 'p64chain', n) in P else float('nan'))
            cells.append(f"{P[(nz, 'alg2', n)]['mean']:.3f} / {P[(nz, 'gnn', n)]['mean']:.3f} / {P[(nz, 'gnnL', n)]['mean']:.3f} / {c:.3f}")
        L.append(f'| {nz} | ' + ' | '.join(cells) + ' |')
    L += ['\n种子间差（N = 35；描述性）：\n', '| 噪声 | 17 − 37 | 17 − 71 | 37 − 71 | 冻结 − logit 序（种子平均） |', '|---|---|---|---|---|']
    for nz in Z.NOISES:
        L.append(f'| {nz} | ' + ' | '.join(f"{R[(nz, a, b, 35)]['diff']:+.4f} [{R[(nz, a, b, 35)]['lo']:+.4f}, {R[(nz, a, b, 35)]['hi']:+.4f}]"
                                           for a, b in (('gnn17', 'gnn37'), ('gnn17', 'gnn71'), ('gnn37', 'gnn71'), ('gnn', 'gnnL'))) + ' |')
    L += ['\n## 3. 等预算最大 SE（每个方法自己的 61 个前缀，并列取最小 N；与固定 RAP 分开）\n',
          '| 噪声 | 方法 | 最佳前缀均值 | 全开均值 | 最佳 − 全开 | 平均 N* | N* 最小/P5/P50 | N* = 64 比例 | 对算法 2 的差 | 判定 |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for b_ in best:
        dd = (f"{b_['best_diff_vs_alg2']:+.5f} [{b_['best_diff_lo']:+.5f}, {b_['best_diff_hi']:+.5f}]" if 'best_diff_vs_alg2' in b_ else '—')
        L.append(f"| {b_['noise']} | {b_['method']} | {b_['best_mean']:.4f} [{b_['best_lo']:.4f}, {b_['best_hi']:.4f}] | "
                 f"{b_['full_on_mean']:.4f} | {b_['best_minus_full']:+.5f} [{b_['best_minus_full_lo']:+.5f}, {b_['best_minus_full_hi']:+.5f}] | "
                 f"{b_['nstar_mean']:.2f} [{b_['nstar_lo']:.2f}, {b_['nstar_hi']:.2f}] | {b_['nstar_min']:.0f}/{b_['nstar_p5']:.0f}/{b_['nstar_p50']:.0f} | "
                 f"{b_['nstar_frac_64']:.3f} | {dd} | {b_.get('best_verdict', '—')} |")
    L += ['\n## 4. GNN 冻结解码诊断（全部 PRB 状态）\n',
          '| 噪声 | 种子 | 饱和数 P50 [最小, 最大] | 冻结序与 logit 序前缀集合不同的比例 N = 4/8/16/35 | 不同的最大 N | 阈值支路根数 P50 [最小, 最大] | 与算法 2 的 N = 35 重叠 P50 [最小] | Spearman(logit, 最强功率) P50 [最小] |',
          '|---|---|---|---|---|---|---|---|']
    for nz in Z.NOISES:
        for s in Z.SEEDS:
            g = diag['gnn'][str(nz)][str(s)]
            fr = g['frac_frozen_vs_logit_set_differs']
            L.append(f"| {nz} | {s} | {g['n_sat']['p50']:.0f} [{g['n_sat']['min']:.0f}, {g['n_sat']['max']:.0f}] | "
                     f"{fr['4']:.3f}/{fr['8']:.3f}/{fr['16']:.3f}/{fr['35']:.3f} | {g['max_N_frozen_vs_logit_differs']} | "
                     f"{g['thresh_n']['p50']:.0f} [{g['thresh_n']['min']:.0f}, {g['thresh_n']['max']:.0f}] | "
                     f"{g['overlap35_alg2']['p50']:.0f} [{g['overlap35_alg2']['min']:.0f}] | "
                     f"{g['spearman_logit_vs_pw']['p50']:.3f} [{g['spearman_logit_vs_pw']['min']:.3f}] |")
    L.append('\n种子一致：' + '；'.join(f"{nz} dBm 三种子 N = 35 掩码相同 {v['frac_hex35_all_three_equal']:.3f}，"
                                      f"gnn17 与算法 2 相同 {v['frac_hex35_gnn17_eq_alg2']:.3f}"
                                      for nz, v in diag['seed_agreement'].items()) + '。')
    L.append('\n秩判据未通过（PRB × 前缀）：' + '；'.join(f'{nz} dBm {sum(v.values())}' for nz, v in diag['rank_fail'].items())
             + f"。算法 2 序列三档噪声相同：{diag['alg2_noise_independent']}。")
    L += ['\n## 5. 反例\n']
    for c in cex['n35_gnn_loses_most']:
        L.append(f"- N = 35 GNN 最差：{c['noise']} dBm 布局 {c['d']} PRB {c['b']}，GNN {c['gnn_mean3']:.4f}，算法 2 {c['alg2']:.4f}"
                 f"（差 {c['diff']:+.4f}），gnn17 与算法 2 重叠 {c['overlap35_gnn17']}/35。")
    for c in cex['n35_gnn_wins_most']:
        L.append(f"- N = 35 GNN 最好：{c['noise']} dBm 布局 {c['d']} PRB {c['b']}，GNN {c['gnn_mean3']:.4f}，算法 2 {c['alg2']:.4f}"
                 f"（差 {c['diff']:+.4f}）。")
    for c in cex['frozen_vs_logit_N4']:
        L.append(f"- 冻结并列（种子 17，N = 4）：{c['noise']} dBm 布局 {c['d']} PRB {c['b']}，饱和 {c['n_sat']} 个，冻结序前 6 "
                 f"{c['frozen_head']}（logit {c['logits_head']}），logit 序前 6 {c['logit_head']}；SE 冻结 {c['se4_frozen']:.3f}、"
                 f"logit 序 {c['se4_logit']:.3f}、算法 2 {c['se4_alg2']:.3f}。")
    for c in cex['spearman_lowest']:
        L.append(f"- 方向（最低 Spearman）：{c['noise']} dBm 种子 {c['seed']} 布局 {c['d']} PRB {c['b']}，ρ = {c['spearman']:.3f}，"
                 f"N = 35 SE GNN {c['se35_gnn']:.4f} / 算法 2 {c['se35_alg2']:.4f}。")
    L.append('- 与总体符号相反的布局（N = 35）：' + ('；'.join(f"{c['noise']} dBm {c['d']} {c['diff']:+.4f}"
                                                  for c in cex['layout_sign_opposite_n35']) or '无'))
    L.append('- N = 35 GNN 高但最佳前缀低的 PRB：' + '；'.join(f"{c['noise']} dBm {c['n_prb']}/{c['n_total']}"
                                                   for c in cex['gnn_wins35_loses_best']))
    L.append('- 秩错误：' + ('；'.join(f"{c['noise']} {c['method']} {c['n']}" for c in cex['rank_failures']) or '无'))
    for k, v in extra.items():
        L += [f'\n## {k}\n', '```json', json.dumps(v, ensure_ascii=False, indent=1)[:6000], '```']
    return '\n'.join(L) + '\n'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', required=True)
    p.add_argument('--p64', default=None, help='P64 运行目录名（读 chains/ 作参照线）')
    p.add_argument('--timing', default=None)
    p.add_argument('--verify', default=None)
    p.add_argument('--tag', default=None)
    a = p.parse_args()
    Z.set_dims()
    run = cd.Run('zfcmp_summary', vars(a), a.tag)

    def body(run):
        src = cd.RESULTS_DIR / a.src
        rows = Z.load_rows(src)
        chains = None
        if a.p64:
            chains = {d: json.loads((cd.RESULTS_DIR / a.p64 / 'chains' / f'{d}.json').read_text()) for d in rows}
        X = extract(rows, chains)
        layouts = X['layouts']
        pts, prs, lay, best = build(X)
        diag = diagnostics(rows, X)
        cex = counterexamples(rows, X)
        out = run.dir
        write_csv(out / 'points.csv', pts)
        run.save_json('points.json', pts)
        write_csv(out / 'pairs.csv', prs)
        write_csv(out / 'layouts.csv', lay)
        write_csv(out / 'best.csv', best)
        write_csv(out / 'prb35.csv.gz', prb_rows(rows))
        run.save_json('diagnostics.json', diag)
        run.save_json('counterexamples.json', cex)
        plt = style()
        check = []
        fig_se(plt, pts, len(layouts), out, check)
        fig_diff(plt, prs, len(layouts), out, check)
        # 图点核对：图中写入的序列与 points/pairs 重算
        P = {(q['noise'], q['method'], q['N']): q['mean'] for q in pts}
        R = {(q['noise'], q['a'], q['b'], q['N']): q['diff'] for q in prs}
        bad = 0
        for c in check:
            ref = ([R[(c['noise'], 'gnn', 'alg2', int(n))] for n in NS] if c['fig'] == 'diff_vs_N'
                   else [P[(c['noise'], c['line'], int(n))] for n in NS])
            bad += int(not np.array_equal(np.array(ref), np.array(c['ys'])))
        run.save_json('figcheck.json', dict(n_series=len(check), n_bad=bad, series=check))
        extra = {}
        if a.verify:
            v = json.loads((cd.RESULTS_DIR / a.verify / 'verify.json').read_text())
            extra['6. 全量独立核查（ZC-V1）'] = {k: x for k, x in v.items() if k not in ('per_layout',)}
        if a.timing:
            t = json.loads((cd.RESULTS_DIR / a.timing / 'timing.json').read_text())
            extra['7. 计时（ZC-T1，毫秒）'] = dict(pooled=t['pooled'], stats=t['stats'], sample=t['sample'],
                                                  mask_mismatch=t['mask_mismatch'], loadavg=t['loadavg'])
        (out / 'tables.md').write_text(tables_md(a.src, layouts, pts, prs, best, diag, cex, extra))
        (out / 'replay.md').write_text(
            '# 重放\n\n平台根目录下（OMP/OPENBLAS/MKL 线程 = 1，由脚本设置）：\n\n```bash\n'
            'S="studies/Dynamic to minimize the fronthaul load/src/dfh_tradeoff"\n'
            '"$S/run64.sh" zfcmp_accept_20261203 1200 accept_zfcmp.py\n'
            '"$S/run64.sh" zfcmp_pilot_20261203 600 zfcmp.py --phase pilot --workers 8\n'
            '"$S/run64.sh" zfcmp_formal_20261203 900 zfcmp.py --phase formal --workers 8\n'
            '"$S/run64.sh" zfcmp_verify_20261203 900 verify_zfcmp.py --src zfcmp_formal_20261203 --workers 8\n'
            '"$S/run64.sh" zfcmp_timing_20261203 900 time_zfcmp.py --src zfcmp_formal_20261203\n'
            f'"$S/run64.sh" {out.name} 600 plot_zfcmp.py ' + ' '.join(
                f'--{k} {v}' for k, v in vars(a).items() if v is not None) + '\n```\n\n'
            '信道：env2.drop(d, 64, 1, 4, 50, 0)，根种子 20261129；GNN 权重 gnn_compression/results/m1_train_20261128/zf_gnn_s{17,37,71}/model.pt'
            '（sha256 见扫描目录 metadata.json 的 ckpts）；bootstrap 5,000 次，种子 20261203。\n')
        run.meta.update(layouts=layouts, n_points=len(pts), n_pairs=len(prs), figcheck_bad=bad)
        run.log('汇总', len(layouts), '个布局；图点核对不一致', bad)
        return bad == 0
    cd.main_guard(run, body)


if __name__ == '__main__':
    main()
