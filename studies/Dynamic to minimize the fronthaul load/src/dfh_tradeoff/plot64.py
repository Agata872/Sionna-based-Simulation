"""DFH-20261203-02 · 汇总与绘图（只读已登记的扫描目录，不启动仿真；登记见主题根 experiments.md 的 P64-S1）。

输入：results/<--src>/rows/*.json 与 chains/*.json（sweep64.py 产出）。
统计：每点 (噪声, 切分, 格式, N) 先在 50 PRB 上取均值（布局级值，行文件中 'se' 即 50 PRB 复核样本 SE 的均值），再对布局等权平均；
  95% 区间 = 按布局自举的百分位区间（5,000 次，种子 20261203；全部点共用同一组重抽样下标，分母不足的点不画区间）。
  三档噪声分开。不设门限、不过滤：冻结规程不可行或独立功率超限的布局照常计入均值，点用空心标记，并在表中给出计数。
产出（results/p64_summary_YYYYMMDD[_tag]/）：
  points.csv / points.json  机器可读绘图点（均值、区间、布局数、非 ok 布局数、理想前传参照、平均线路字节）；
  layouts.csv               布局级（每个布局 × 噪声 × 切分 × 格式 × N）原始值与状态；
  prb.csv.gz                逐 PRB 记录（含掩码十六进制、c_b、冻结比、复核/选码 SE、独立功率最大比、理想 ZF SE）；
  compensation.csv          同布局同噪声的同族降位补偿实例（定义见 compensation()；派生表，不进图）；
  fig_<codec>_cat{A,B}.pdf/png  每 codec 的 Cat A 与 Cat B 独立文件，三档噪声三面板，横轴 N，纵轴 mean sum SE，9…3 bit 各一条线；
                            调制压缩只有 Cat B 一条线，Cat A 为注明原因的对应页；
  figcheck.json             从图对象读回的点与 points.csv 逐点核对；tables.md 可读表；replay.md 重放命令。
"""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

import common_dfh as cd

N_BOOT, SEED_BOOT = 5000, 20261203
NOISES = (-90, -70, -50)
NS = (4, 8, 16, 24, 32, 48, 64)
WIDTHS = tuple(range(9, 2, -1))
CODECS = ('bfp', 'bs', 'mu', 'mod')
LABEL = {'bfp': 'BFP', 'bs': 'Block scaling (BSC)', 'mu': 'μ-law', 'mod': 'Modulation compression (64QAM, 3 bit)'}
SPLIT_LABEL = {'7-1': 'Cat A (O-DU precoding, antenna IQ)', '7-2x': 'Cat B (layer IQ + fx16 SE 11 weights)'}
SPLIT_SHORT = {'7-1': 'catA', '7-2x': 'catB'}
# 参考调色板类别槽（固定顺序，9 bit → 槽 1），经 dataviz validate_palette 校验（浅色、相邻对）
COLORS = {9: '#257de0', 8: '#f47230', 7: '#00b894', 6: '#f2a600', 5: '#ee7fac', 4: '#008a17', 3: '#6a4ce2'}
MARKERS = {9: 'o', 8: 's', 7: '^', 6: 'D', 5: 'v', 4: 'P', 3: 'X'}
MOD_COLOR = '#257de0'
IDEAL_COLOR = '#666666'
TEXT2 = '#666666'


def fmt_of(codec, w):
    return 'mod' if codec == 'mod' else f'{codec}{w}'


def load(src):
    rows = [json.loads(p.read_text()) for p in sorted((src / 'rows').glob('*.json'))]
    chains = {int(p.stem): json.loads(p.read_text()) for p in sorted((src / 'chains').glob('*.json'))}
    return rows, chains


def layout_table(rows):
    out = []
    for r in rows:
        for p in r['points']:
            fam = r['fam']
            w = None if fam == 'mod' else int(p['fmt'][len(fam):])
            out.append(dict(d=r['d'], noise=r['noise'], split=r['split'], codec=fam, fmt=p['fmt'], width=w, N=p['N'],
                            se=p['se'], se_sel=p['se_sel'], ideal_se=r['ideal_se'][str(p['N'])], status=p['status'],
                            frozen_ok=p['frozen_ok'], n_frozen_fail=p['n_frozen_fail'], frozen_rmax=p['frozen_rmax'],
                            indep_ok=p['indep_ok'], n_indep_fail=p['n_indep_fail'], indep_pmax=p['indep_pmax'],
                            c_min=p['c_min'], wire=p['wire'], frame=p['frame'], frames=p['frames'], peak_wire=p['peak_wire'],
                            n_ru_active=p['n_ru_active'], ant_prb=p['ant_prb'],
                            ser=('' if 'ser' not in p else bool(p['ser']['ok'] and p['ser']['fast_equal']))))
    return out


def boot_idx(L):
    return np.random.default_rng(SEED_BOOT).integers(0, L, size=(N_BOOT, L))


def points(lay, layouts):
    """(噪声, 切分, 格式, N) → 均值与区间；理想前传参照同一组重抽样。"""
    L = len(layouts)
    pos = {d: i for i, d in enumerate(layouts)}
    idx = boot_idx(L)
    grp = {}
    for x in lay:
        grp.setdefault((x['noise'], x['split'], x['codec'], x['fmt'], x['width'], x['N']), []).append(x)
    out = []
    for (noise, split, codec, fmt, w, N), xs in sorted(grp.items(), key=lambda t: (t[0][0], t[0][1], t[0][2],
                                                                                   -(t[0][4] or 0), t[0][5])):
        ds = sorted(x['d'] for x in xs)
        full = ds == list(layouts)
        y = np.full(L, np.nan)
        yi = np.full(L, np.nan)
        for x in xs:
            y[pos[x['d']]] = x['se']
            yi[pos[x['d']]] = x['ideal_se']
        rec = dict(noise=noise, split=split, codec=codec, fmt=fmt, width=w, N=N, n_layouts=len(xs), complete=full,
                   mean=float(np.mean([x['se'] for x in xs])), lo=None, hi=None,
                   n_not_ok=int(sum(x['status'] != 'ok' for x in xs)),
                   n_frozen_infeasible=int(sum(not x['frozen_ok'] for x in xs)),
                   n_indep_exceed=int(sum(not x['indep_ok'] for x in xs)),
                   indep_pmax_max=float(max(x['indep_pmax'] for x in xs)),
                   ideal_mean=float(np.mean([x['ideal_se'] for x in xs])), ideal_lo=None, ideal_hi=None,
                   se_sel_mean=float(np.mean([x['se_sel'] for x in xs])),
                   wire_mean=float(np.mean([x['wire'] for x in xs])),
                   layouts=ds)
        if full and L >= 2:
            bm = y[idx].mean(1)
            bi = yi[idx].mean(1)
            rec['lo'], rec['hi'] = float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))
            rec['ideal_lo'], rec['ideal_hi'] = float(np.percentile(bi, 2.5)), float(np.percentile(bi, 97.5))
        out.append(rec)
    return out


def compensation(lay):
    """同 (布局, 噪声, 切分, 族)：基准 = 9 bit 于 N，低位 w < 9 于 N' > N。实例 = 低位 SE ≥ 基准 SE 且低位线路字节 < 基准，
    两点状态均 ok（冻结规程可行且独立功率不超限）。每个 (基准 N, w) 取满足条件的最小 N'。只用已记录值，不做新计算。"""
    idx = {}
    for x in lay:
        if x['codec'] != 'mod':
            idx[(x['d'], x['noise'], x['split'], x['codec'], x['width'], x['N'])] = x
    out = []
    keys = sorted({k[:4] for k in idx})
    for d, noise, split, fam in keys:
        for N in NS:
            b = idx.get((d, noise, split, fam, 9, N))
            if b is None:
                continue
            for w in WIDTHS[1:]:
                same = idx.get((d, noise, split, fam, w, N))
                hit = None
                for N2 in NS:
                    if N2 <= N:
                        continue
                    x = idx.get((d, noise, split, fam, w, N2))
                    if x and x['se'] >= b['se'] and x['wire'] < b['wire'] and x['status'] == 'ok' and b['status'] == 'ok':
                        hit = x
                        break
                out.append(dict(d=d, noise=noise, split=split, codec=fam, N9=N, se9=b['se'], wire9=b['wire'],
                                status9=b['status'], w=w, se_w_sameN=None if same is None else same['se'],
                                se_loss_sameN=None if same is None else b['se'] - same['se'],
                                N_comp=None if hit is None else hit['N'], se_comp=None if hit is None else hit['se'],
                                wire_comp=None if hit is None else hit['wire'],
                                wire_ratio=None if hit is None else hit['wire'] / b['wire'],
                                ser_checked_both=None if hit is None else (b['ser'] is True and hit['ser'] is True)))
    return out


def pairs(lay, layouts):
    """同 (噪声, codec, 位宽, N) 的 Cat A − Cat B 布局配对差：均值与按布局自举 95% 区间（与 points 同一组重抽样下标）。"""
    L = len(layouts)
    pos = {d: i for i, d in enumerate(layouts)}
    idx = boot_idx(L)
    se = {(x['noise'], x['split'], x['fmt'], x['N'], x['d']): x for x in lay}
    out = []
    for noise in NOISES:
        for codec in ('bfp', 'bs', 'mu'):
            for w in WIDTHS:
                f = fmt_of(codec, w)
                for N in NS:
                    a = [se.get((noise, '7-1', f, N, d)) for d in layouts]
                    b = [se.get((noise, '7-2x', f, N, d)) for d in layouts]
                    if any(x is None for x in a + b):
                        continue
                    dv = np.array([x['se'] - y['se'] for x, y in zip(a, b)])
                    bm = dv[idx].mean(1)
                    out.append(dict(noise=noise, codec=codec, width=w, N=N, n_layouts=L, mean_A=float(np.mean([x['se'] for x in a])),
                                    mean_B=float(np.mean([y['se'] for y in b])), diff_A_minus_B=float(dv.mean()),
                                    lo=float(np.percentile(bm, 2.5)), hi=float(np.percentile(bm, 97.5)),
                                    n_A_gt_B=int((dv > 0).sum()), both_ok=int(sum(x['status'] == 'ok' and y['status'] == 'ok'
                                                                                 for x, y in zip(a, b))),
                                    wire_ratio_B_over_A=float(np.mean([y['wire'] / x['wire'] for x, y in zip(a, b)]))))
    return out


def diagnostics(lay, rows, chains, layouts):
    """可追溯的检查量：两个独立符号样本的 SE 差、c_b、状态分布、理想 SE 对 N 的非单调、线路字节对噪声档的依赖、链对噪声档的依赖。"""
    out = {}
    d_sel = [abs(x['se'] - x['se_sel']) for x in lay]
    rel_sel = [abs(x['se'] - x['se_sel']) / max(abs(x['se']), 1e-12) for x in lay]
    out['chk_vs_sel_layout'] = dict(abs_max=float(max(d_sel)), abs_mean=float(np.mean(d_sel)), rel_max=float(max(rel_sel)),
                                    rel_mean=float(np.mean(rel_sel)))
    out['c_min_by_split'] = {sp: float(min(x['c_min'] for x in lay if x['split'] == sp)) for sp in ('7-1', '7-2x')}
    c_all = {sp: [c for r in rows if r['split'] == sp for p in r['points'] for c in p['prb']['c']] for sp in ('7-1', '7-2x')}
    out['c_prb_quantiles'] = {sp: [float(np.quantile(v, q)) for q in (0, 0.01, 0.5, 0.99, 1)] for sp, v in c_all.items() if v}
    out['c_prb_eq_1_fraction'] = {sp: float(np.mean(np.array(v) == 1.0)) for sp, v in c_all.items() if v}
    st = {}
    for x in lay:
        k = f"{x['split']}|{x['fmt']}"
        st.setdefault(k, {}).setdefault(x['status'], 0)
        st[k][x['status']] += 1
    out['status_by_split_fmt'] = st
    out['indep_pmax_max'] = float(max(x['indep_pmax'] for x in lay))
    out['n_indep_exceed_layout_points'] = int(sum(not x['indep_ok'] for x in lay))
    out['n_frozen_infeasible_layout_points'] = int(sum(not x['frozen_ok'] for x in lay))
    out['n_frozen_fail_prbs'] = int(sum(x['n_frozen_fail'] for x in lay))
    out['n_prbs_total'] = int(50 * len(lay))
    # 理想前传 ZF 对 N 的非单调（链上）
    nm = []
    for d, ch in chains.items():
        for nz, cn in ch['noises'].items():
            v = [cn['ideal_se'][str(n)] for n in NS]
            nm.append(dict(d=d, noise=int(nz), argmax_N=int(NS[int(np.argmax(v))]), drop_48_to_64=v[-2] - v[-1]))
    out['ideal_argmax_N_counts'] = {str(n): int(sum(1 for x in nm if x['argmax_N'] == n)) for n in NS}
    out['ideal_drop_48_to_64'] = dict(n_positive=int(sum(x['drop_48_to_64'] > 0 for x in nm)), n=len(nm),
                                      max=float(max(x['drop_48_to_64'] for x in nm)))
    # 链与线路字节对噪声档的依赖
    diff_mask = {}
    for d, ch in chains.items():
        for n in NS:
            ms = [ch['noises'][str(z)]['masks'][str(n)] for z in NOISES]
            diff_mask.setdefault(str(n), []).append(sum(1 for b in range(len(ms[0])) if len({m[b] for m in ms}) > 1))
    out['prbs_with_noise_dependent_mask'] = {n: dict(mean=float(np.mean(v)), max=int(max(v))) for n, v in diff_mask.items()}
    w = {}
    for x in lay:
        w.setdefault((x['d'], x['split'], x['fmt'], x['N']), set()).add(x['wire'])
    out['wire_noise_dependent_fraction'] = float(np.mean([len(v) > 1 for v in w.values()]))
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


def ylims(pts):
    """每 (codec, 噪声) 一个纵轴范围，Cat A 与 Cat B 两个文件共用（含理想前传参照与区间）；mod 用 BFP 的范围。"""
    lim = {}
    for codec in ('bfp', 'bs', 'mu'):
        for noise in NOISES:
            v = []
            for p in pts:
                if p['codec'] in (codec,) and p['noise'] == noise:
                    v += [p['mean'], p['ideal_mean']] + [x for x in (p['lo'], p['hi'], p['ideal_lo'], p['ideal_hi'])
                                                         if x is not None]
            if p_mod := [p for p in pts if p['codec'] == 'mod' and p['noise'] == noise and codec == 'bfp']:
                v += [p['mean'] for p in p_mod] + [p['hi'] for p in p_mod if p['hi'] is not None]
            if v:
                lo, hi = min(v), max(v)
                pad = 0.04 * (hi - lo if hi > lo else 1.0)
                lim[(codec, noise)] = (lo - pad, hi + pad)
    for noise in NOISES:
        if ('bfp', noise) in lim:
            lim[('mod', noise)] = lim[('bfp', noise)]
    return lim


def series(pts, noise, split, codec, w):
    f = fmt_of(codec, w)
    s = sorted([p for p in pts if p['noise'] == noise and p['split'] == split and p['fmt'] == f], key=lambda p: p['N'])
    return s


def ideal_series(pts, noise):
    by = {}
    for p in pts:
        if p['noise'] == noise:
            by.setdefault(p['N'], (p['ideal_mean'], p['ideal_lo'], p['ideal_hi']))
    return sorted(by.items())


def draw(plt, pts, codec, split, lim, layouts, outdir, check):
    fig, axs = plt.subplots(1, 3, figsize=(11.0, 3.9))
    widths = [None] if codec == 'mod' else list(WIDTHS)
    for j, noise in enumerate(NOISES):
        ax = axs[j]
        ide = ideal_series(pts, noise)
        if ide:
            xs = [n for n, _ in ide]
            ax.plot(xs, [v[0] for n, v in ide], ls=(0, (4, 3)), color=IDEAL_COLOR, lw=1.1, zorder=2,
                    label='ideal fronthaul ZF (same masks)')
            check.append(dict(fig=f'{codec}_{SPLIT_SHORT[split]}', noise=noise, line='ideal',
                              xs=xs, ys=[float(v[0]) for n, v in ide]))
        for w in widths:
            s = series(pts, noise, split, codec, w)
            if not s:
                continue
            col = MOD_COLOR if codec == 'mod' else COLORS[w]
            mk = 'o' if codec == 'mod' else MARKERS[w]
            xs = [p['N'] for p in s]
            ys = [p['mean'] for p in s]
            lab = '64QAM mod. comp., 3 bit' if codec == 'mod' else f'{w} bit'
            ax.plot(xs, ys, color=col, lw=1.5, zorder=3, label=lab)
            dx = 0.0 if codec == 'mod' else (w - 6) * 0.45          # 只错开区间竖线，标记与折线在准确的 N 上
            for p in s:
                if p['lo'] is not None:
                    ax.plot([p['N'] + dx, p['N'] + dx], [p['lo'], p['hi']], color=col, lw=0.9, alpha=0.75, zorder=3)
                hollow = p['n_not_ok'] > 0
                ax.plot([p['N']], [p['mean']], marker=mk, ms=5.2, mec=col, mew=1.1,
                        mfc='white' if hollow else col, ls='none', zorder=4)
            check.append(dict(fig=f'{codec}_{SPLIT_SHORT[split]}', noise=noise, line=lab, xs=xs, ys=[float(y) for y in ys],
                              hollow=[p['n_not_ok'] > 0 for p in s]))
        ax.set_xticks(NS)
        ax.set_xlim(0, 68)
        if (codec, noise) in lim:
            ax.set_ylim(*lim[(codec, noise)])
        ax.set_title(f'noise {noise} dBm')
        ax.set_xlabel('active single-antenna O-RUs per PRB, N')
    axs[0].set_ylabel('mean sum SE (bit/s/Hz)')
    h, l_ = axs[0].get_legend_handles_labels()
    order = [i for i, x in enumerate(l_) if x != 'ideal fronthaul ZF (same masks)'] + \
            [i for i, x in enumerate(l_) if x == 'ideal fronthaul ZF (same masks)']
    from matplotlib.lines import Line2D
    hh = []
    for i in order:
        lab = l_[i]
        if lab.endswith(' bit') and codec != 'mod':
            w = int(lab.split()[0])
            hh.append(Line2D([], [], color=COLORS[w], lw=1.5, marker=MARKERS[w], ms=5, mfc=COLORS[w], mec=COLORS[w]))
        elif codec == 'mod' and lab.startswith('64QAM'):
            hh.append(Line2D([], [], color=MOD_COLOR, lw=1.5, marker='o', ms=5))
        else:
            hh.append(h[i])
    hh.append(Line2D([], [], color='#444444', lw=0, marker='o', ms=5, mfc='white', mec='#444444'))
    labs = [l_[i] for i in order] + ['hollow: ≥1 layout not ok (power)']
    fig.legend(hh, labs, loc='upper center', ncol=len(labs), frameon=False, bbox_to_anchor=(0.5, 0.955), fontsize=7.2,
               handlelength=2.2, columnspacing=1.2)
    fig.suptitle(f'{LABEL[codec]} · {SPLIT_LABEL[split]}: 64 single-antenna O-RUs, 4 UE, 50 PRB, per-PRB backward chain',
                 y=0.995, fontsize=9)
    tail = ('y-range per noise as in the BFP figures; the ideal-fronthaul ZF line lies under the curve '
            '(64QAM data at 3 bit is lossless; residual gap from fx16 weights).' if codec == 'mod' else
            'bars drawn slightly offset by bit width; Cat A and Cat B files share the y-range per noise.')
    fig.text(0.5, 0.005, f'Mean over {len(layouts)} layouts of the 50-PRB mean (independent check slot); bars: 95% '
             f'layout bootstrap ({N_BOOT}, seed {SEED_BOOT}). Hollow marker: frozen power procedure infeasible or '
             f'128-slot independent power > 1 in ≥1 layout (raw SE kept); {tail}',
             ha='center', va='bottom', fontsize=6.0, color=TEXT2, wrap=True)
    fig.subplots_adjust(left=0.055, right=0.99, top=0.83, bottom=0.17, wspace=0.17)
    stem = outdir / f'fig_{codec}_{SPLIT_SHORT[split]}'
    fig.savefig(str(stem) + '.pdf')
    fig.savefig(str(stem) + '.png')
    plt.close(fig)


def draw_na(plt, outdir):
    fig, ax = plt.subplots(figsize=(11.0, 3.9))
    ax.axis('off')
    txt = ('Modulation compression · Cat A: not applicable (no curve)\n\n'
           'Cat A carries O-DU-precoded antenna IQ: with general multi-user ZF each antenna sample is a weighted sum of '
           'the 4 UE symbols,\nnot a point of the original 64QAM layer constellation, so the modulation compressor '
           '(O-RAN CUS Annex A.5) cannot represent it exactly.\nIn this model the curve is undefined; no padding, '
           'MCS change or extrapolation is used to construct one.\n'
           'The Cat B curve (layer IQ, 64QAM data at 3 bit per I/Q, DMRS as in the existing reference) is in '
           'fig_mod_catB.')
    ax.text(0.5, 0.5, txt, ha='center', va='center', fontsize=8.5, color='#333333', transform=ax.transAxes)
    stem = outdir / 'fig_mod_catA'
    fig.savefig(str(stem) + '.pdf')
    fig.savefig(str(stem) + '.png')
    plt.close(fig)


# ---------------------------------------------------------------- 表

def write_csv(path, recs, cols=None):
    cols = cols or list(recs[0].keys())
    op = gzip.open if str(path).endswith('.gz') else open
    with op(path, 'wt', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in recs:
            w.writerow({k: (';'.join(map(str, v)) if isinstance(v, list) else v) for k, v in r.items()})


def prb_rows(rows, chains):
    for r in rows:
        cn = chains[r['d']]['noises'][str(r['noise'])]
        for p in r['points']:
            m = cn['masks'][str(p['N'])]
            pr = p['prb']
            for b in range(len(pr['se'])):
                yield dict(d=r['d'], noise=r['noise'], split=r['split'], codec=r['fam'], fmt=p['fmt'], N=p['N'], b=b,
                           mask_hex=m[b], se=pr['se'][b], se_sel=pr['se_sel'][b], ideal_se=r['ideal_prb'][str(p['N'])][b],
                           c=pr['c'][b], frozen_ok=pr['frozen_ok'][b], frozen_r=pr['frozen_r'][b], p_ind=pr['p_ind'][b],
                           p_ind_se='' if pr['p_ind_se'] is None else pr['p_ind_se'][b])


def tables_md(pts, lay, comp, layouts, src, prs=None, diag=None):
    L = []
    L.append(f'# DFH-20261203-02 汇总表（源 `{src}`，布局 {layouts[0]}–{layouts[-1]}，共 {len(layouts)} 个）\n')
    L.append('均值为布局级（50 PRB 均值）的等权平均；方括号为按布局自举 95% 区间（5,000 次，种子 20261203）。'
             '`*k` 表示该点有 k 个布局状态非 ok（冻结功率规程不可行或 128 slot 独立功率 > 1），原始 SE 已计入均值。\n')
    st = {}
    for x in lay:
        st[x['status']] = st.get(x['status'], 0) + 1
    L.append('布局级状态计数：' + '，'.join(f'`{k}` {v}' for k, v in sorted(st.items())) + f'（共 {len(lay)}）。\n')
    for noise in NOISES:
        L.append(f'\n## 噪声 {noise} dBm\n')
        ide = ideal_series(pts, noise)
        L.append('| codec | 切分 | 位宽 | ' + ' | '.join(f'N={n}' for n in NS) + ' |')
        L.append('|' + '---|' * (3 + len(NS)))
        L.append('| 理想前传 ZF | — | — | ' + ' | '.join(f'{v[0]:.3f}' for n, v in ide) + ' |')
        for codec in CODECS:
            for split in ('7-1', '7-2x'):
                for w in ([None] if codec == 'mod' else WIDTHS):
                    s = series(pts, noise, split, codec, w)
                    if not s:
                        continue
                    cells = []
                    for p in s:
                        c = f"{p['mean']:.3f}"
                        if p['lo'] is not None:
                            c += f" [{p['lo']:.3f}, {p['hi']:.3f}]"
                        if p['n_not_ok']:
                            c += f" *{p['n_not_ok']}"
                        cells.append(c)
                    L.append(f"| {codec} | {'A' if split == '7-1' else 'B'} | {'3 (mod)' if w is None else w} | " +
                             ' | '.join(cells) + ' |')
    L.append('\n## 平均线路字节（fast64，每 slot，全部 O-RU 之和；kB = 1000 B）\n')
    L.append('| 噪声 | 切分 | 格式 | ' + ' | '.join(f'N={n}' for n in NS) + ' |')
    L.append('|' + '---|' * (3 + len(NS)))
    for noise in NOISES:
        for split in ('7-1', '7-2x'):
            for f in ('bfp9', 'bfp6', 'bfp3', 'mod'):
                s = sorted([p for p in pts if p['noise'] == noise and p['split'] == split and p['fmt'] == f],
                           key=lambda p: p['N'])
                if s:
                    L.append(f"| {noise} | {'A' if split == '7-1' else 'B'} | {f} | " +
                             ' | '.join(f"{p['wire_mean'] / 1000:.1f}" for p in s) + ' |')
    n_hit = sum(1 for c in comp if c['N_comp'] is not None)
    L.append(f'\n## 同族降位补偿实例（派生，定义见 plot64.compensation）\n\n共 {len(comp)} 个（布局, 噪声, 切分, 族, N9, w）组合，'
             f'其中 {n_hit} 个在更大的 N 上找到 SE 不低于 9 bit 且线路字节更少的低位点（两点状态均 ok）。逐项见 `compensation.csv`。\n')
    by = {}
    for c in comp:
        k = (c['noise'], c['split'], c['codec'])
        a = by.setdefault(k, [0, 0])
        a[0] += 1
        a[1] += c['N_comp'] is not None
    L.append('| 噪声 | 切分 | 族 | 组合数 | 实例数 |')
    L.append('|---|---|---|---|---|')
    for k, (n, h) in sorted(by.items()):
        L.append(f"| {k[0]} | {'A' if k[1] == '7-1' else 'B'} | {k[2]} | {n} | {h} |")
    if prs:
        L.append('\n## Cat A − Cat B 配对差（同布局、同噪声、同 codec 与位宽、同 N；按布局自举 95% 区间）\n')
        L.append('| 噪声 | codec | 位宽 | ' + ' | '.join(f'N={n}' for n in NS) + ' |')
        L.append('|' + '---|' * (3 + len(NS)))
        for noise in NOISES:
            for codec in ('bfp', 'bs', 'mu'):
                for w in WIDTHS:
                    s_ = sorted([x for x in prs if x['noise'] == noise and x['codec'] == codec and x['width'] == w],
                                key=lambda x: x['N'])
                    if s_:
                        L.append(f'| {noise} | {codec} | {w} | ' + ' | '.join(
                            f"{x['diff_A_minus_B']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]" for x in s_) + ' |')
    if diag:
        L.append('\n## 诊断摘要（全文见 diagnostics.json）\n')
        for k in ('chk_vs_sel_layout', 'c_min_by_split', 'c_prb_quantiles', 'c_prb_eq_1_fraction', 'indep_pmax_max',
                  'n_indep_exceed_layout_points', 'n_frozen_infeasible_layout_points', 'n_frozen_fail_prbs', 'n_prbs_total',
                  'ideal_argmax_N_counts', 'ideal_drop_48_to_64', 'prbs_with_noise_dependent_mask',
                  'wire_noise_dependent_fraction'):
            L.append(f'- `{k}`：`{json.dumps(diag[k], ensure_ascii=False)}`')
    return '\n'.join(L) + '\n'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', required=True, help='results/ 下的扫描目录名')
    p.add_argument('--tag', default=None)
    a = p.parse_args()
    import model64 as M6
    M6.set_dims64()
    src = cd.RESULTS_DIR / a.src
    run = cd.Run('p64_summary', vars(a), a.tag)

    def body(run):
        rows, chains = load(src)
        layouts = sorted({r['d'] for r in rows})
        run.log('行文件', len(rows), '布局', layouts)
        lay = layout_table(rows)
        pts = points(lay, layouts)
        comp = compensation(lay)
        write_csv(run.dir / 'layouts.csv', lay)
        write_csv(run.dir / 'points.csv', pts)
        run.save_json('points.json', pts)
        write_csv(run.dir / 'compensation.csv', comp)
        prs = pairs(lay, layouts)
        write_csv(run.dir / 'pairs.csv', prs)
        diag = diagnostics(lay, rows, chains, layouts)
        run.save_json('diagnostics.json', diag)
        write_csv(run.dir / 'prb.csv.gz', list(prb_rows(rows, chains)))
        plt = style()
        lim = ylims(pts)
        check = []
        for codec in CODECS:
            for split in ('7-1', '7-2x'):
                if codec == 'mod' and split == '7-1':
                    draw_na(plt, run.dir)
                    continue
                draw(plt, pts, codec, split, lim, layouts, run.dir, check)
        # 图点核对：从图中读回的线与 points.csv 逐点比较
        P = {(p['noise'], p['split'], p['fmt'], p['N']): p for p in pts}
        n_pts, bad = 0, []
        for c in check:
            codec, sp = c['fig'].rsplit('_', 1)
            split = '7-1' if sp == 'catA' else '7-2x'
            for i, (x, y) in enumerate(zip(c['xs'], c['ys'])):
                n_pts += 1
                if c['line'] == 'ideal':
                    want = [q for q in pts if q['noise'] == c['noise'] and q['N'] == x][0]['ideal_mean']
                else:
                    f = 'mod' if codec == 'mod' else f"{codec}{c['line'].split()[0]}"
                    want = P[(c['noise'], split, f, x)]['mean']
                    if c['hollow'][i] != (P[(c['noise'], split, f, x)]['n_not_ok'] > 0):
                        bad.append(dict(c=c['fig'], noise=c['noise'], line=c['line'], N=x, what='hollow'))
                if y != want:
                    bad.append(dict(c=c['fig'], noise=c['noise'], line=c['line'], N=x, y=y, want=want))
        expect = len(NOISES) * (2 * 3 * len(WIDTHS) + 1) * len(NS) + len(NOISES) * 7 * len(NS)
        run.save_json('figcheck.json', dict(n_points=n_pts, expected=expect, mismatches=bad, ok=not bad and n_pts == expect,
                                            lines=check))
        (run.dir / 'tables.md').write_text(tables_md(pts, lay, comp, layouts, a.src, prs, diag))
        (run.dir / 'replay.md').write_text(
            '# 重放\n\n在 `src/dfh_tradeoff/` 下（Python 为平台根 `.venv/bin/python`）：\n\n'
            f'- 汇总：`plot64.py --src {a.src}' + (f' --tag {a.tag}' if a.tag else '') + '`\n'
            '- 单个扫描作业重算（与行文件逐项比较）：\n\n```python\nimport json, common_dfh as cd, model64 as M6; M6.set_dims64()\n'
            'import sweep64 as SW\nch = json.load(open(cd.RESULTS_DIR / "<扫描目录>" / "chains" / "<布局>.json"))\n'
            'row = SW.sweep_job((ch, <噪声>, "<7-1|7-2x>", "<bfp|bs|mu|mod>", "none"))\n```\n')
        run.log('图点', n_pts, '期望', expect, '不一致', len(bad))
        run.meta.update(n_rows=len(rows), layouts=layouts, n_points=len(pts), figcheck_ok=not bad and n_pts == expect)
        return not bad and n_pts == expect
    cd.main_guard(run, body)


if __name__ == '__main__':
    main()
