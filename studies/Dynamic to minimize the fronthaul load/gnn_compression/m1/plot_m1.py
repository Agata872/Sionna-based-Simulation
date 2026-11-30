"""M1 作图（静态 PNG，白底）。分类色按参考调色板的固定顺序（蓝、橙、青、黄，已用 validate_palette.js 验证），
对比度不足 3:1 的颜色配直接标签与表格（报告里给数值表）。我们的结果画实线实心点，原文读图画空心点。
用法：python plot_m1.py --small <dir> --anchor <dir> --diag <dir> [--eval <dir>] --out <dir>
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                          # noqa: E402
import numpy as np                                                       # noqa: E402

C = ['#257de0', '#f47230', '#00b894', '#f2a600']
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})


def spread(ys, gap):
    """端点标签的纵坐标：按值排序后保证最小间距 gap（数据单位）。"""
    order = np.argsort(ys)
    out = np.array(ys, float)
    for j in range(1, len(order)):
        a, b = order[j - 1], order[j]
        out[b] = max(out[b], out[a] + gap)
    return out


def series_panel(ax, xs, ours, paper, labels, title, paper_x=None):
    paper_x = paper_x or xs
    for i, (o, p, lab) in enumerate(zip(ours, paper, labels)):
        ax.plot(xs, o, color=C[i], lw=1.6, marker='o', ms=4.5, label=lab)
        if p is not None:
            ax.plot(paper_x, p, ls='none', marker='o', ms=6, mfc='white', mec=C[i], mew=1.3)
    top = max(max(o) for o in ours)
    ly = spread([o[0] for o in ours], 0.07 * top)
    for o, lab, y in zip(ours, labels, ly):
        ax.annotate(lab, (xs[0], o[0]), xytext=(xs[0] - 1.2, y), textcoords='data', ha='right', va='center',
                    fontsize=7.5, color=INK, arrowprops=dict(arrowstyle='-', color=GRID, lw=0.6))
    ax.set_title(title, fontsize=9, color=INK, loc='left')
    ax.set_xlabel('Mean noise per PRB (dBm)')
    ax.set_xlim(xs[0] - 11, xs[-1] + 1.5)


def fig_anchor(anchor, diag, out):
    s = json.loads((Path(anchor) / 'summary.json').read_text())['testA']
    dg = json.loads((Path(diag) / 'summary.json').read_text())['big_64x10']
    keys = ['mrt_alg1_mapped', 'zf_all_on', 'zf_alg2_rap35', 'mrt_round_robin']
    labels = ['MRT Alg. 1', 'ZF all', 'ZF Alg. 2', 'RR']
    paper = {'mrt_alg1_mapped': [58.0, 38.5, 7.0], 'zf_all_on': [97.0, 33.0, 2.0], 'zf_alg2_rap35': [95.5, 32.0, 1.8],
             'mrt_round_robin': [46.5, 24.5, 2.0]}
    xs5 = [-90, -80, -70, -60, -50]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True)
    ours = [[s[str(n)][k]['mean_se10'][0] for n in xs5] for k in keys]
    series_panel(axes[0], xs5, ours, [paper[k] for k in keys], labels,
                 '(a) 主口径：噪声按线性均值（测试 A，500 布局）', paper_x=[-90, -70, -50])
    xs4 = [-90, -70, -60, -50]
    ours_d = [[dg[str(n)][k]['mean'] for n in xs4] for k in keys]
    series_panel(axes[1], xs4, ours_d, [paper[k] for k in keys], labels,
                 '(b) 事后诊断：噪声按 dB 均值（+2.65 dB）', paper_x=[-90, -70, -50])
    axes[0].set_ylabel('Mean DL sum SE, SE_10 (bit/s/Hz)')
    fig.text(0.01, 0.005, '64 AP, 10 UE, 10 PRB, P_max = 1 mW/PRB。实心点：本复现；空心点：[10] 图 11 读图（±2 bit/s/Hz）。',
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(Path(out) / 'fig_anchor_64x10.png', dpi=160)
    plt.close(fig)


def fig_small(small, out):
    s = json.loads((Path(small) / 'summary.json').read_text())
    keys = ['mrt_exh_open', 'mrt_alg1_mapped', 'zf_all_on', 'mrt_round_robin']
    labels = ['MRT exh. (open)', 'MRT Alg. 1', 'ZF all', 'RR']
    paper = [[23.5, 19.5, 14.7, 9.5, 4.2], [19.4, 17.1, 13.4, 9.3, 4.1], [36.3, 26.4, 16.7, 7.7, 2.0],
             [15.1, 13.5, 10.7, 6.4, 2.2]]
    xs = [-90, -80, -70, -60, -50]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True)
    for ax, tag, title in ((axes[0], 'p10', '(a) 主口径：单 PRB 用 10 mW'), (axes[1], 'p1', '(b) 敏感性：1 mW/PRB')):
        ours = [[s[tag][str(n)][k][0] for n in xs] for k in keys]
        series_panel(ax, xs, ours, paper, labels, title)
    axes[0].set_ylabel('Mean DL sum SE (bit/s/Hz)')
    fig.text(0.01, 0.005, '8 AP, 3 UE, 1 PRB，测试 500 布局。实心点：本复现；空心点：[10] 图 9 读图（±1 bit/s/Hz）。',
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(Path(out) / 'fig_small_8x3.png', dpi=160)
    plt.close(fig)


def fig_cdf(anchor, out):
    S = json.loads((Path(anchor) / 'summary.json').read_text())
    keys = ['mrt_alg1_mapped', 'zf_all_on', 'mrt_round_robin']
    labels = ['MRT Alg. 1', 'ZF all APs', 'Round Robin']
    med = {'mrt_alg1_mapped': 21.5, 'mrt_round_robin': 9.3}
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), sharey=True)
    for ax, st in zip(axes, ('testA', 'testB')):
        raw = S[st]['cdf_m60_raw']
        for i, k in enumerate(keys):
            x = np.sort(raw[k])
            ax.step(x, np.arange(1, len(x) + 1) / len(x), where='post', color=[C[0], C[1], C[3]][i], lw=1.6, label=labels[i])
            if k in med:
                ax.plot([med[k]], [0.5], marker='o', ms=6, mfc='white', mec=[C[0], C[1], C[3]][i], mew=1.3)
        ax.set_title(f'{st}：−60 dBm（500 布局）', fontsize=9, loc='left', color=INK)
        ax.set_xlabel('DL sum SE, SE_10 (bit/s/Hz)')
        ax.legend(fontsize=7.5, loc='lower right')
    axes[0].set_ylabel('CDF')
    fig.text(0.01, 0.005, '空心点：[10] 图 10 正文中位数（MRT 启发式 21.5，RR 9.3）。', fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(Path(out) / 'fig_cdf_m60.png', dpi=160)
    plt.close(fig)


def fig_gnn(evaldir, out):
    S = json.loads((Path(evaldir) / 'summary.json').read_text())
    cells = [c for c in S if c.startswith('C')]
    methods = [('gnn_prefix', 'GNN, prefix (N)'), ('nomp_prefix', 'No message passing, prefix (N)'),
               ('slr_prefix', 'SLR ranking, prefix (N)'), ('alg1_mapped', 'Alg. 1 [10]')]
    fig, ax = plt.subplots(figsize=(9.2, 4.0))
    y = np.arange(len(cells))
    for i, (k, lab) in enumerate(methods):
        v = np.array([S[c]['mrt'][k]['rel_gap'] for c in cells]) * 100
        off = (i - 1.5) * 0.18
        ax.errorbar(v[:, 0], y + off, xerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt='o', ms=4.5, color=C[i],
                    elinewidth=1.2, capsize=0, label=lab)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.axvline(3, color=INK2, lw=0.8, ls=':')
    short = {'C0_8x3': 'C0 8×3', 'C1_8x3_heldout_noise': 'C1 8×3 留出噪声', 'C2_16x3': 'C2 16×3', 'C2_32x3': 'C2 32×3',
             'C2_64x3': 'C2 64×3', 'C3_32x5': 'C3 32×5', 'C3_32x10': 'C3 32×10', 'C3_32x20': 'C3 32×20',
             'C4_64x10x10prb': 'C4 64×10×10 PRB'}
    ax.set_yticks(y, [f'{short.get(c, c)}（{"穷举" if "穷举" in S[c]["mrt"]["reference"] else "基线最大值"}）' for c in cells],
                  fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel('MRT 主域平均相对缺口（%），相对括号内参照；95% 布局 bootstrap 区间；虚线为 3%')
    ax.legend(fontsize=7.5, loc='upper right')
    fig.tight_layout()
    fig.subplots_adjust(left=0.2)
    fig.savefig(Path(out) / 'fig_gnn_mrt_gap.png', dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--small', required=True)
    ap.add_argument('--anchor', required=True)
    ap.add_argument('--diag', required=True)
    ap.add_argument('--eval')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if Path(a.out).exists() and any(Path(a.out).iterdir()):
        raise FileExistsError(f'{a.out} 已存在且非空，拒绝覆盖旧图；请换一个新的输出目录')
    Path(a.out).mkdir(parents=True, exist_ok=True)
    plt.rcParams['font.family'] = ['DejaVu Sans', 'Droid Sans Fallback']      # 中文按字形回退
    fig_anchor(a.anchor, a.diag, a.out)
    fig_small(a.small, a.out)
    fig_cdf(a.anchor, a.out)
    if a.eval:
        fig_gnn(a.eval, a.out)


if __name__ == '__main__':
    main()
