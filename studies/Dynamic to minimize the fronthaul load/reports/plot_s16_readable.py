"""Draw a reading version of the completed S16 experiment from its final CSVs."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import numpy as np


TOPIC = Path(__file__).resolve().parents[1]
SOURCE = TOPIC / 'results' / 's16_summary_20261203_r3'
OUTPUT = Path(__file__).resolve().parent / 's16_readable'
WIDTHS = list(range(9, 2, -1))
NOISES = (-90, -70, -50)
EXAMPLE = (4421, -50)
CUTS = ('7-1', '7-2x')
LABELS = {'7-1': 'Cat A', '7-2x': 'Cat B'}
COLORS = {'7-1': '#205BB4', '7-2x': '#A6460F'}
MARKERS = {'7-1': 'o', '7-2x': 's'}
INK = '#172734'
MUTED = '#48606E'
GRID = '#E5EBEF'


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def setup_fonts():
    path = Path('/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf')
    if path.exists():
        font_manager.fontManager.addfont(path)
    plt.rcParams.update({
        'font.family': ['DejaVu Sans', 'Droid Sans Fallback', 'sans-serif'],
        'text.color': INK,
        'axes.labelcolor': INK,
        'xtick.color': MUTED,
        'ytick.color': MUTED,
        'axes.unicode_minus': False,
        'pdf.fonttype': 42,
        'figure.dpi': 160,
    })


def save(fig, name):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for extension in ('png', 'pdf'):
        fig.savefig(OUTPUT / f'{name}.{extension}', facecolor='white')
    plt.close(fig)


def heading(fig, title, subtitle):
    fig.text(0.068, 0.924, title, size=23, color=INK, va='top')
    fig.text(0.07, 0.845, subtitle, size=10.7, color=MUTED, va='top')
    fig.add_artist(plt.Line2D([0.07, 0.95], [0.797, 0.797], color=GRID, lw=1))


def coverage_panel(ax, pairs, family):
    ax.set_title('每个位宽有多少布局达标？', loc='left', pad=23, fontsize=14)
    ax.text(0, 1.035, '按噪声和切分统计，列标题为压缩位宽（bit）', transform=ax.transAxes, size=9, color=MUTED)
    ax.set_xlim(-2.2, 7)
    ax.set_ylim(6.7, -0.75)
    ax.axis('off')
    for j, width in enumerate(WIDTHS):
        ax.text(j + 0.5, -0.35, str(width), ha='center', va='center', size=10, color=MUTED)
    for group, noise in enumerate(NOISES):
        ax.text(-2.16, 2.2 * group + 0.87, f'{noise} dBm', size=9, ha='left', va='center')
        for i, cut in enumerate(CUTS):
            suffix = 'A' if cut == '7-1' else 'B'
            y = 2.2 * group + i
            ax.text(-0.15, y + 0.43, LABELS[cut], color=COLORS[cut], size=9, ha='right', va='center')
            for j, width in enumerate(WIDTHS):
                row = pairs[(family, noise, width)]
                assert int(row['N']) == 12
                count = int(row[f'pass_{suffix}'])
                color = COLORS[cut] if count else MUTED
                alpha = 0.09 + 0.033 * count if count else 0.06
                ax.add_patch(Rectangle((j + 0.04, y + 0.04), 0.92, 0.78, facecolor=color, alpha=alpha))
                ax.text(j + 0.5, y + 0.43, f'{count}/12', size=10, ha='center', va='center', color=color)


def example_panel(ax, selections, family):
    ax.set_title('固定布局的 RU 数', loc='left', pad=23, fontsize=14)
    ax.text(0, 1.035, '布局 4421，噪声 −50 dBm', transform=ax.transAxes, size=9, color=MUTED)
    values = {}
    for cut in CUTS:
        rows = [selections[(*EXAMPLE, cut, f'{family}{w}')] for w in WIDTHS]
        values[cut] = np.asarray([int(r['n_sel']) if r['status'] == 'pass_verified' else np.nan for r in rows])
        x = np.arange(len(WIDTHS), dtype=float) + (-0.075 if cut == '7-1' else 0.075)
        ax.plot(x, values[cut], color=COLORS[cut], marker=MARKERS[cut], ms=6.5, lw=2, label=LABELS[cut])
    for i, (a, b) in enumerate(zip(values['7-1'], values['7-2x'])):
        if a == b:
            ax.annotate(f'{a:.0f}', (i, a), xytext=(0, 9), textcoords='offset points', ha='center', size=10)
        else:
            for n, value in enumerate((a, b)):
                if np.isfinite(value):
                    offset = -5 if n == 0 else 5
                    ax.annotate(f'{value:.0f}', (i, value), xytext=(offset, 9), textcoords='offset points',
                                ha='center', size=10, color=COLORS[CUTS[n]])
    ax.set(xlim=(-0.45, 6.45), ylim=(5.65, 9.6), xticks=range(7), xticklabels=WIDTHS, yticks=range(6, 10),
           xlabel='I 或 Q 的压缩位宽（bit）', ylabel='每个 PRG 激活的 RU 数')
    ax.legend(loc='lower left', frameon=False, ncol=2, borderpad=0, fontsize=10)
    ax.grid(axis='y', color=GRID)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['bottom', 'left']].set_color(GRID)
    ax.tick_params(length=0, pad=6)


def block_figure(family, label, pairs, selections, witnesses):
    fig = plt.figure(figsize=(11.8, 6.25))
    heading(fig, f'{label}  ·  降位宽后需要多少 RU？', '16 个 RU，50 个 PRB。左图固定布局，右图保留全部正式样本。')
    example_panel(fig.add_axes([0.095, 0.27, 0.37, 0.399]), selections, family)
    coverage_panel(fig.add_axes([0.535, 0.23, 0.416, 0.442]), pairs, family)
    w = 5 if family != 'mu' else 6
    cut = '7-2x' if family == 'mu' else '7-1'
    case = witnesses[(*EXAMPLE, cut, family, w)]
    assert case['verified'] == 'True'
    fig.text(0.07, 0.154,
             f"{LABELS[cut]} 从 9 降到 {w} 位。沿用原 RU 组合时未达标，"
             f"从 {case['n9']} 增至 {case['n_w']} 个 RU/PRG 后达标。", size=11, color=COLORS[cut])
    fig.text(0.07, 0.115,
             f"前传从 {int(case['wire9']):,} 降至 {int(case['wire_w']):,} 字节/时隙，"
             f"净节省 {100 * float(case['saving']):.1f}%。", size=11, color=COLORS[cut])
    fig.text(0.07, 0.072, '左图空白表示该位宽未确认达标。PRG 为每 2 个 PRB 一组。', size=9.5, color=MUTED)
    fig.text(0.07, 0.038, 'RU 数为固定候选链上最少通过筛选、且随后通过独立复核的数量。', size=9.5, color=MUTED)
    save(fig, family)


def modulation_figure(pairs, selections):
    fig = plt.figure(figsize=(11.8, 5.5))
    heading(fig, '调制压缩  ·  用相同的 RU 数，前传少多少？', '固定 64QAM。Cat B 的调制压缩为每个 I 或 Q 分量 3 bit。')
    ax = fig.add_axes([0.176, 0.305, 0.305, 0.345])
    ax.set_title('同一布局的每时隙线路字节', loc='left', pad=18, fontsize=14)
    ax.text(0, 1.04, '布局 4421，噪声 −50 dBm', transform=ax.transAxes, size=9, color=MUTED)
    bfp, mod = [selections[(*EXAMPLE, '7-2x', comp)] for comp in ('bfp9', 'mod')]
    assert bfp['status'] == mod['status'] == 'pass_verified' and bfp['n_sel'] == mod['n_sel']
    widths = [int(x['wire_sel']) for x in (bfp, mod)]
    ax.barh([1, 0], widths, height=0.36, color=['#CAD5E0', COLORS['7-2x']])
    for i, width in enumerate(widths):
        ax.text(width + max(widths) * 0.035, 1 - i, f'{width:,} B', size=10.5, va='center')
    ax.set(yticks=[1, 0], yticklabels=['Cat B BFP9', 'Cat B 调制压缩'], xticks=[], xlim=(0, max(widths) * 1.45))
    ax.tick_params(length=0, pad=9)
    ax.spines[:].set_visible(False)
    ax = fig.add_axes([0.575, 0.305, 0.352, 0.345])
    ax.set_title('正式组调制压缩达标覆盖', loc='left', pad=18, fontsize=14)
    ax.text(0, 1.04, 'Cat B 在各噪声档的独立复核结果', transform=ax.transAxes, size=9, color=MUTED)
    ax.set(xlim=(0, 1), ylim=(3, 0))
    ax.axis('off')
    for j, noise in enumerate(NOISES):
        z = pairs[('mod', noise, None)]
        ax.text(0.05, j + 0.46, f'{noise} dBm', va='center', size=11)
        ax.text(0.63, j + 0.46, f"{z['pass_B']} / {z['N']}", va='center', size=14, color=COLORS['7-2x'])
        ax.axhline(j + 0.91, lw=0.8, color=GRID)
    saving = 1 - widths[1] / widths[0]
    fig.text(0.07, 0.153, f"上图两种格式均开启 {bfp['n_sel']} 个 RU/PRG。调制压缩将线路字节减少 {100 * saving:.1f}%。",
             size=11.5, color=COLORS['7-2x'])
    fig.text(0.07, 0.073, '本场景的 Cat A 天线 IQ 经过预编码，调制压缩不适用。', size=9.5, color=MUTED)
    save(fig, 'mod')


def main():
    setup_fonts()
    selections = {(int(r['d']), int(r['noise']), r['split'], r['fmt']): r for r in read_csv(SOURCE / 'selected.csv')}
    pairs = {(r['codec'], int(r['noise']), int(r['width']) if r['width'] else None): r
             for r in read_csv(SOURCE / 'pairs.csv')}
    witnesses = {(int(r['d']), int(r['noise']), r['split'], r['fam'], int(r['w'])): r
                 for r in read_csv(SOURCE / 'witnesses.csv')}
    for family, label in [('bfp', 'BFP 块浮点'), ('bs', 'BSC 块缩放'), ('mu', 'μ-law 压扩')]:
        block_figure(family, label, pairs, selections, witnesses)
    modulation_figure(pairs, selections)


if __name__ == '__main__':
    main()
