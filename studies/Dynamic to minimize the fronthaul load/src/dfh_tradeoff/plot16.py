"""DFH-20261203-01 · 16 RU 扫描的只读汇总与图（登记见主题根 experiments.md S16-S1）。

读一个或多个扫描目录的 rows/*.json，不重新计算。产出（新结果目录 results/s16_summary_YYYYMMDD[_tag]/）：
- samples.csv：全部 (布局, 噪声, 切分, 格式, n) 的选码侧扫描值（SE、目标、功率可行、筛选达标、线路字节等）与选点标记；
- selected.csv：每个 (布局, 噪声, 切分, 格式) 的选点、状态、独立复核值与线路字节；
- pairs.csv：每个 (codec, 噪声, 位宽) 的分母、两切分通过数、共同通过数、共同通过布局上的 RU 数均值与按布局自举 95% 区间、
  配对差（A − B）与区间、相对同族 9 位与相对 Cat B 调制参考的线路字节比；
- witnesses.csv、tables.md（含反转、最低可用位宽、增 RU 不省字节、复核失败与无可判定分母）；
- fig_<codec>.pdf / .png（bfp、bs、mu、mod）与 figcheck.json（逐点从原始行另算并核对图中数值与分母）；replay.md。
统计：按布局自举（10000 次，种子 20261203，百分位区间）；共同通过 < 3 的点在图中空心并标注，零共同通过留空。
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import common_dfh as cd

WIDTHS = tuple(range(9, 2, -1))
FAMS = ('bfp', 'bs', 'mu')
FAM_LABEL = dict(bfp='BFP', bs='Block scaling (BSC)', mu='μ-law', mod='Modulation compression (64QAM)')
SPLIT_LABEL = {'7-1': 'Cat A (7-1 antenna IQ)', '7-2x': 'Cat B (7-2x layer IQ + SE 11)'}
COLOR = {'7-1': '#257de0', '7-2x': '#f47230'}            # dataviz 参考调色板 slot 1/2，已用 validate_palette.js 校验
MARKER = {'7-1': 'o', '7-2x': 's'}
NB = 10000
SEED = 20261203
MIN_K = 3


def load_rows(srcs):
    rows = []
    for s in srcs:
        for p in sorted((cd.RESULTS_DIR / s / 'rows').glob('*.json')):
            r = json.loads(p.read_text())
            r['_src'] = s
            rows.append(r)
    return rows


def boot_mean(x, rng):
    x = np.asarray(x, float)
    if len(x) == 0:
        return None, None, None
    if len(x) == 1:
        return float(x[0]), None, None
    idx = rng.integers(0, len(x), size=(NB, len(x)))
    m = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def index(rows):
    """→ dict[(d, noise, split, fmt)] = scan 项（附 fam、状态级字段）。"""
    out = {}
    for r in rows:
        for fmt, s in r['scan'].items():
            out[(r['d'], r['noise'], r['split'], fmt)] = dict(s, fam=r['fam'], T=r['T'], zf_reaches=r['zf_reaches'])
    return out


def passed(e):
    return e is not None and e.get('status') == 'pass_verified'


def aggregate(rows):
    I = index(rows)
    states = sorted({(r['d'], r['noise']) for r in rows})
    noises = sorted({n for _, n in states})
    pairs = []
    for fam in FAMS + ('mod',):
        widths = [None] if fam == 'mod' else list(WIDTHS)
        for noise in noises:
            sts = [d for d, n in states if n == noise]
            for w in widths:
                fmt = 'mod' if fam == 'mod' else f'{fam}{w}'
                base = 'bfp9' if fam == 'mod' else f'{fam}9'
                rng = np.random.default_rng([SEED, abs(noise), 0 if w is None else w, FAMS.index(fam) if fam in FAMS else 3])
                rec = dict(codec=fam, noise=noise, width=w, fmt=fmt, N=len(sts))
                ea = {d: I.get((d, noise, '7-1', fmt)) for d in sts}
                eb = {d: I.get((d, noise, '7-2x', fmt)) for d in sts}
                for sp, E in (('A', ea), ('B', eb)):
                    present = [d for d in sts if E[d] is not None]
                    rec[f'n_rows_{sp}'] = len(present)
                    rec[f'pass_{sp}'] = sum(passed(E[d]) for d in sts)
                    rec[f'nocand_{sp}'] = sum(E[d] is not None and E[d]['status'] == 'no_candidate' for d in sts)
                    rec[f'recheck_fail_{sp}'] = sum(E[d] is not None and E[d]['status'] == 'recheck_fail' for d in sts)
                    rec[f'd05_below_T_{sp}'] = sum(E[d] is not None and not E[d]['zf_reaches'] for d in sts)
                    pa = [d for d in sts if passed(E[d])]
                    m, lo, hi = boot_mean([E[d]['n_sel'] for d in pa], rng)
                    rec.update({f'mean_n_{sp}_own': m, f'lo_n_{sp}_own': lo, f'hi_n_{sp}_own': hi})
                common = [d for d in sts if passed(ea[d]) and passed(eb[d])]
                rec['common'] = len(common)
                rec['common_layouts'] = common
                for sp, E in (('A', ea), ('B', eb)):
                    m, lo, hi = boot_mean([E[d]['n_sel'] for d in common], rng)
                    rec.update({f'mean_n_{sp}': m, f'lo_n_{sp}': lo, f'hi_n_{sp}': hi})
                m, lo, hi = boot_mean([ea[d]['n_sel'] - eb[d]['n_sel'] for d in common], rng)
                rec.update(diff_AminusB=m, diff_lo=lo, diff_hi=hi)
                # 线路字节：相对同族 9 位（同切分、同状态均通过），相对 Cat B 调制参考（同状态 Cat B mod 通过）
                for sp, split in (('A', '7-1'), ('B', '7-2x')):
                    E = ea if sp == 'A' else eb
                    ks = [d for d in sts if passed(E[d]) and passed(I.get((d, noise, split, base)))]
                    m, lo, hi = boot_mean([E[d]['wire_sel'] / I[(d, noise, split, base)]['wire_sel'] for d in ks], rng)
                    rec.update({f'rel9_{sp}': m, f'rel9_lo_{sp}': lo, f'rel9_hi_{sp}': hi, f'rel9_k_{sp}': len(ks)})
                    km = [d for d in sts if passed(E[d]) and passed(I.get((d, noise, '7-2x', 'mod')))]
                    m, lo, hi = boot_mean([E[d]['wire_sel'] / I[(d, noise, '7-2x', 'mod')]['wire_sel'] for d in km], rng)
                    rec.update({f'relmod_{sp}': m, f'relmod_lo_{sp}': lo, f'relmod_hi_{sp}': hi, f'relmod_k_{sp}': len(km)})
                    rec[f'wire_mean_{sp}'] = (float(np.mean([E[d]['wire_sel'] for d in sts if passed(E[d])]))
                                              if any(passed(E[d]) for d in sts) else None)
                pairs.append(rec)
    return I, states, noises, pairs


def witness_rows(rows):
    out = []
    for r in rows:
        for it in r['witness']['items']:
            x = dict(d=r['d'], noise=r['noise'], split=r['split'], fam=r['fam'], w=it['w'], kind=it.get('kind'),
                     n9=it.get('n9'), n_w=it.get('n_w'), wire9=it.get('wire9'), wire_w=it.get('wire_w'),
                     saving=it.get('saving'), status_w=it.get('status_w'), verified=it.get('verified'))
            fl = it.get('fixed_low')
            if fl:
                x.update(fixed_low_se_true=fl['se_true'], fixed_low_power=fl.get('power_max_ratio'),
                         fixed_low_screen_feasible=it['fixed_low_screen']['feasible'])
            if it.get('arms'):
                for k, a in it['arms'].items():
                    x[f'{k}_ser_ok'] = a['ser']['ok']
                    x[f'{k}_power'] = a['power_max_ratio']
                    x[f'{k}_se_true'] = a['se_true']
                    x[f'{k}_wire_full'] = a['ser']['total']['wire']
            out.append(x)
    return out


def findings(I, rows):
    """反转、最低可用位宽、筛选非单调、增 RU 不省字节等（逐状态、切分、族）。"""
    rev, lowest, nonmono = [], [], []
    for r in rows:
        f = r['fam']
        sc = r['scan']
        ok = [w for w in WIDTHS if sc[f'{f}{w}']['status'] == 'pass_verified']
        lowest.append(dict(d=r['d'], noise=r['noise'], split=r['split'], fam=f, lowest_verified_width=min(ok) if ok else None,
                           verified_widths=ok))
        for w in WIDTHS[1:]:
            a, b = sc[f'{f}{w + 1}'], sc[f'{f}{w}']
            if a['status'] == 'pass_verified' and b['status'] == 'pass_verified' and b['n_sel'] < a['n_sel']:
                rev.append(dict(d=r['d'], noise=r['noise'], split=r['split'], fam=f, w_hi=w + 1, n_hi=a['n_sel'], w_lo=w,
                                n_lo=b['n_sel']))
        for fmt, s in sc.items():
            if s['screen_nonmonotone']:
                nonmono.append(dict(d=r['d'], noise=r['noise'], split=r['split'], fmt=fmt, feasible_ns=s['feasible_ns']))
    return rev, lowest, nonmono


def zf_target_sensitivity(rows):
    """事后诊断（只用行内保存的逐 n 选码侧值，未做独立复核，不计入主结果）：以 T_zf = 0.98·ZF 理想上限代替 D05 的 T，
    重判最小筛选达标 n（SE ≥ T_zf·(1 + δ) 且冻结功率样本可行）。"""
    out = []
    for r in rows:
        tz = 0.98 * r['se_ref_zf']
        for fmt, s in r['scan'].items():
            tgt = tz * (1 + s['delta'])
            ns = [p['n'] for p in s['pts'] if p['ok_power'] and p['se'] >= tgt - 1e-9]
            out.append(dict(d=r['d'], noise=r['noise'], split=r['split'], fmt=fmt, F_ref=r['F_ref'], T=r['T'], T_zf=tz,
                            zf_reaches=r['zf_reaches'], n_sel_zf_target=ns[0] if ns else None, n_sel_main=s['n_sel'],
                            status_main=s['status']))
    return out


def zf_sens_table(zs, noises):
    lines = ['## 事后诊断：以 0.98·ZF 理想上限为目标的选码侧最小 n（未独立复核，不计入主结果）', '',
             '| 切分 | 格式 | ' + ' | '.join(f'{n} dBm：有解/状态，n 均值' for n in noises) + ' |',
             '| --- | --- | ' + ' | '.join('---' for _ in noises) + ' |']
    fmts = sorted({(z['split'], z['fmt']) for z in zs}, key=lambda x: (x[0], x[1][:2], -int(x[1][-1]) if x[1][-1].isdigit() else 0))
    for split, fmt in fmts:
        cells = []
        for n in noises:
            zz = [z for z in zs if z['split'] == split and z['fmt'] == fmt and z['noise'] == n]
            ok = [z['n_sel_zf_target'] for z in zz if z['n_sel_zf_target'] is not None]
            cells.append(f"{len(ok)}/{len(zz)}，{np.mean(ok):.2f}" if ok else f"0/{len(zz)}")
        lines.append(f'| {split} | {fmt} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines) + '\n'


def write_csv(p, recs):
    if not recs:
        p.write_text('')
        return
    keys = []
    for r in recs:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(p, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in recs:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})


def samples(rows):
    out = []
    for r in rows:
        for fmt, s in r['scan'].items():
            for p in s['pts']:
                out.append(dict(d=r['d'], noise=r['noise'], split=r['split'], fmt=fmt, n=p['n'], T=r['T'], target=s['target'],
                                se_sel=p['se'], power_ok=p['ok_power'], r_max=p['r_max'], feasible=p['feasible'],
                                wire=p['wire'], frame=p['frame'], frames=p['frames'], peak_wire=p['peak_wire'],
                                ru_prg=p['ru_prg'], chain_se_ideal=r['chain_se'][p['n']], selected=(p['n'] == s['n_sel']),
                                status=s['status'] if p['n'] == s['n_sel'] else ''))
    return out


def union_rus(chain, n):
    u = 0
    for s in chain[n]:
        u |= int(s)
    return bin(u).count('1')


def selected(rows):
    out = []
    for r in rows:
        for fmt, s in r['scan'].items():
            c = s.get('check', {})
            out.append(dict(d=r['d'], noise=r['noise'], split=r['split'], fmt=fmt, T=r['T'], zf_reaches=r['zf_reaches'],
                            F_ref=r['F_ref'], delta=s['delta'], power_limit=s['power_limit'], n_sel=s['n_sel'],
                            status=s['status'], se_sel=s['pts'][s['n_sel'] - 1]['se'] if s['n_sel'] else None,
                            se_true=c.get('se_true'), power_max_ratio=c.get('power_max_ratio'), wire_sel=s.get('wire_sel'),
                            feasible_ns=s['feasible_ns'], screen_nonmonotone=s['screen_nonmonotone'],
                            union_rus=union_rus(r['chain'], s['n_sel']) if s['n_sel'] else None,
                            ser_ok=(c.get('ser') or {}).get('ok')))
    return out


# ---------------------------------------------------------------- 图

def _style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'legend.fontsize': 7.5,
                         'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.edgecolor': '#666666', 'axes.linewidth': 0.6,
                         'xtick.color': '#666666', 'ytick.color': '#666666', 'axes.labelcolor': '#191919',
                         'grid.color': '#e6e6e6', 'grid.linewidth': 0.5, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'font.family': 'DejaVu Sans', 'savefig.dpi': 200})
    return plt


def _err(ax, xs, m, lo, hi, split, hollow, label):
    xs, m = np.asarray(xs, float), np.asarray(m, float)
    ax.plot(xs, m, '-', color=COLOR[split], lw=1.6, zorder=2)
    for x, y, a, b, h in zip(xs, m, lo, hi, hollow):
        if np.isnan(y):
            continue
        if a is not None and b is not None and not np.isnan(a):
            ax.plot([x, x], [a, b], '-', color=COLOR[split], lw=1.0, alpha=0.8, zorder=2)
        ax.plot([x], [y], MARKER[split], ms=5, mfc='white' if h else COLOR[split], mec=COLOR[split], mew=1.2, zorder=3)
    ax.plot([], [], MARKER[split] + '-', color=COLOR[split], ms=5, lw=1.6, label=label)


def fig_codec(plt, fam, pairs, noises, out_dir, checks):
    from matplotlib.ticker import MaxNLocator
    P = [p for p in pairs if p['codec'] == fam]
    fig, axs = plt.subplots(4, len(noises), figsize=(7.2, 8.8), sharex=True, squeeze=False)
    off = {'7-1': -0.09, '7-2x': 0.09}
    iso_vals = {j: [] for j in range(len(noises))}
    ru_vals = []
    for j, noise in enumerate(noises):
        Q = sorted([p for p in P if p['noise'] == noise], key=lambda p: -p['width'])
        xs = [p['width'] for p in Q]
        N = Q[0]['N'] if Q else 0
        for split, sp in (('7-1', 'A'), ('7-2x', 'B')):
            m = [p[f'mean_n_{sp}'] if p['common'] else np.nan for p in Q]
            lo = [p[f'lo_n_{sp}'] for p in Q]
            hi = [p[f'hi_n_{sp}'] for p in Q]
            hollow = [0 < p['common'] < MIN_K for p in Q]
            _err(axs[0, j], [x + off[split] for x in xs], [np.nan if v is None else v for v in m], lo, hi, split, hollow,
                 SPLIT_LABEL[split])
            for p, v in zip(Q, m):
                checks.append(dict(fig=fam, row='n_common', noise=noise, width=p['width'], split=split, value=v,
                                   k=p['common'], N=N))
            # 仅本切分通过（共同通过为 0）：以孤立菱形画本切分自身均值，并标其样本数；不作配对比较
            for p in Q:
                k_own = p[f'pass_{sp}']
                if p['common'] == 0 and k_own > 0:
                    x = p['width'] + off[split]
                    y, a, b = p[f'mean_n_{sp}_own'], p[f'lo_n_{sp}_own'], p[f'hi_n_{sp}_own']
                    if a is not None:
                        axs[0, j].plot([x, x], [a, b], ':', color=COLOR[split], lw=1.0, zorder=2)
                    axs[0, j].plot([x], [y], 'D', ms=5.5, mfc='white', mec=COLOR[split], mew=1.4, zorder=3)
                    axs[0, j].annotate(f'k={k_own}', (x, y), xytext=(0, 5 if split == '7-1' else -6),
                                       textcoords='offset points', ha='center', va='bottom' if split == '7-1' else 'top',
                                       fontsize=5.8, color='#666666')
                    iso_vals[j].extend(v for v in (y, a, b) if v is not None)
                    checks.append(dict(fig=fam, row='n_own_isolated', noise=noise, width=p['width'], split=split,
                                       value=y, k=k_own, N=N))
            cov = [p[f'pass_{sp}'] / N if N else np.nan for p in Q]
            axs[1, j].plot([x + off[split] for x in xs], cov, MARKER[split] + '-', color=COLOR[split], ms=4.5, lw=1.4)
            for p, v in zip(Q, cov):
                checks.append(dict(fig=fam, row='coverage', noise=noise, width=p['width'], split=split, value=v,
                                   k=p[f'pass_{sp}'], N=N))
            for row, key in ((2, 'rel9'), (3, 'relmod')):
                mm = [p[f'{key}_{sp}'] if p[f'{key}_k_{sp}'] else np.nan for p in Q]
                _err(axs[row, j], [x + off[split] for x in xs], [np.nan if v is None else v for v in mm],
                     [p[f'{key}_lo_{sp}'] for p in Q], [p[f'{key}_hi_{sp}'] for p in Q], split,
                     [0 < p[f'{key}_k_{sp}'] < MIN_K for p in Q], SPLIT_LABEL[split])
                for p, v in zip(Q, mm):
                    checks.append(dict(fig=fam, row=key, noise=noise, width=p['width'], split=split, value=v,
                                       k=p[f'{key}_k_{sp}'], N=N))
        ru_vals += [v for p in Q for sp in ('A', 'B') for v in (p[f'mean_n_{sp}'], p[f'lo_n_{sp}'], p[f'hi_n_{sp}'])
                    if p['common'] and v is not None] + iso_vals[j]
        axs[0, j].yaxis.set_major_locator(MaxNLocator(integer=True))
        for p in Q:                                                   # 共同通过分母（面板顶部）
            axs[0, j].annotate(f"{p['common']}/{N}", (p['width'], 1.0), xytext=(0, -1), textcoords='offset points',
                               ha='center', va='top', fontsize=6, color='#666666',
                               xycoords=('data', 'axes fraction'))
        axs[0, j].set_title(f'{noise} dBm')
        axs[1, j].set_ylim(-0.05, 1.05)
        axs[2, j].axhline(1.0, color='#999999', lw=0.6, ls=':')
        axs[3, j].axhline(1.0, color='#999999', lw=0.6, ls=':')
        for i in range(4):
            axs[i, j].grid(True, axis='y')
        axs[3, j].set_xticks(list(WIDTHS))
        axs[3, j].set_xlim(9.5, 2.5)
        axs[3, j].set_xlabel('bit width (bit per I or Q)')
    if ru_vals:                                                       # 三档噪声共用 RU 纵轴
        for j in range(len(noises)):
            axs[0, j].set_ylim(np.floor(min(ru_vals)) - 0.6, np.ceil(max(ru_vals)) + 1.2)
    axs[0, 0].set_ylabel('min. RUs per PRG\n(screen + indep. check)')
    axs[1, 0].set_ylabel('verified pass\nfraction (n/N)')
    axs[2, 0].set_ylabel(f'wire bytes /\nsame-split {FAM_LABEL[fam].split(" (")[0]} 9-bit')
    axs[3, 0].set_ylabel('wire bytes /\nCat B 64QAM mod. comp.')
    h, l_ = axs[0, 0].get_legend_handles_labels()
    for split in ('7-1', '7-2x'):
        h.append(plt.Line2D([], [], ls='none', marker='D', ms=5.5, mfc='white', mec=COLOR[split], mew=1.4))
        l_.append(f"{'Cat A' if split == '7-1' else 'Cat B'} only passes: own mean (not paired)")
    fig.legend(h, l_, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=7)
    fig.suptitle(f'{FAM_LABEL[fam]}, 16 RU × 4 antennas, 4 UE, 50 PRB: whole-RU backward chain', y=0.952, fontsize=9)
    fig.text(0.5, 0.004,
             'Top row: smallest RUs per PRG on the fixed chain that pass the frozen screen (historical margins),\n'
             'then the independent check (fresh-slot SE, 128-slot power). Lines: paired mean where both splits pass '
             '(numbers: common / layouts).\n'
             'Diamonds: own mean where only one split passes (k = its layouts); not a paired comparison.\n'
             'Bars: layout-bootstrap 95% CI (dotted for diamonds); hollow circles/squares: fewer than 3 layouts.',
             ha='center', va='bottom', fontsize=6.0, color='#666666')
    fig.tight_layout(rect=(0, 0.06, 1, 0.935))
    for ext in ('pdf', 'png'):
        fig.savefig(out_dir / f'fig_{fam}.{ext}')
    plt.close(fig)


def fig_mod(plt, pairs, noises, out_dir, checks, I, states):
    from matplotlib.ticker import MaxNLocator
    fig, axs = plt.subplots(2, len(noises), figsize=(7.2, 4.1), squeeze=False)
    ru_vals = []
    for j, noise in enumerate(noises):
        p = [x for x in pairs if x['codec'] == 'mod' and x['noise'] == noise][0]
        sts = [d for d, n in states if n == noise]
        N = len(sts)
        ax = axs[0, j]
        m, lo, hi, k = p['mean_n_B_own'], p['lo_n_B_own'], p['hi_n_B_own'], p['pass_B']
        if m is not None:
            ax.plot([0], [m], MARKER['7-2x'], ms=6, color=COLOR['7-2x'], mfc='white' if k < MIN_K else COLOR['7-2x'])
            if lo is not None:
                ax.plot([0, 0], [lo, hi], '-', color=COLOR['7-2x'], lw=1.0)
        b9 = [I[(d, noise, '7-2x', 'bfp9')]['n_sel'] for d in sts if passed(I.get((d, noise, '7-2x', 'bfp9')))]
        if b9:
            ax.plot([1], [np.mean(b9)], MARKER['7-2x'], ms=6, color='#999999')
            ru_vals.append(float(np.mean(b9)))
        ru_vals += [v for v in (m, lo, hi) if v is not None]
        checks.append(dict(fig='mod', row='n_bfp9_B_own', noise=noise, split='7-2x',
                           value=float(np.mean(b9)) if b9 else None, k=len(b9), N=N))
        ax.text(2, 0.5, 'N/A', fontsize=7, color='#666666', va='center', ha='center', transform=ax.get_xaxis_transform())
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels([f'Cat B mod\n(k={k})', f'Cat B BFP9\n(k={len(b9)})', 'Cat A'], fontsize=6.5)
        ax.set_xlim(-0.5, 2.6)
        ax.set_title(f'{noise} dBm   (mod pass {k}/{N})')
        checks.append(dict(fig='mod', row='n_own', noise=noise, split='7-2x', value=m, k=k, N=N))
        ax2 = axs[1, j]
        vals = []
        for i, (split, base) in enumerate((('7-2x', 'bfp9'), ('7-1', 'bfp9'))):
            ks = [d for d in sts if passed(I.get((d, noise, '7-2x', 'mod'))) and passed(I.get((d, noise, split, base)))]
            r = [I[(d, noise, '7-2x', 'mod')]['wire_sel'] / I[(d, noise, split, base)]['wire_sel'] for d in ks]
            rng = np.random.default_rng([SEED, abs(noise), 99, i])
            mm, a, b = boot_mean(r, rng)
            vals.append((mm, a, b, len(ks)))
            if mm is not None:
                ax2.plot([i], [mm], MARKER[split], ms=6, color=COLOR[split], mfc='white' if len(ks) < MIN_K else COLOR[split])
                if a is not None:
                    ax2.plot([i, i], [a, b], '-', color=COLOR[split], lw=1.0)
            checks.append(dict(fig='mod', row=f'mod_over_{split}_bfp9', noise=noise, split=split, value=mm, k=len(ks), N=N))
        ax2.set_xticks([0, 1])
        ax2.set_xticklabels([f'÷ Cat B BFP9\n(k={vals[0][3]})', f'÷ Cat A BFP9\n(k={vals[1][3]})'], fontsize=6.5)
        ax2.set_xlim(-0.5, 1.5)
        ax2.axhline(1.0, color='#999999', lw=0.6, ls=':')
        ax2.grid(True, axis='y')
        ax2.set_ylim(0, 1.1)                                          # 比值行三档共用纵轴
    if ru_vals:                                                       # RU 行三档共用纵轴
        for j in range(len(noises)):
            axs[0, j].set_ylim(np.floor(min(ru_vals)) - 0.6, np.ceil(max(ru_vals)) + 0.6)
            axs[0, j].yaxis.set_major_locator(MaxNLocator(integer=True))
            axs[0, j].grid(True, axis='y')
    axs[0, 0].set_ylabel('min. RUs per PRG\n(screen + indep. check)')
    axs[1, 0].set_ylabel('Cat B mod. wire bytes\n/ BFP9 wire bytes')
    fig.suptitle('Modulation compression (fixed 64QAM, Cat B only): single reference point', fontsize=9)
    fig.text(0.5, 0.005, 'Top: smallest RUs per PRG on the fixed chain that pass the frozen screen (historical margins), then '
             'the independent check (fresh-slot SE, 128-slot power);\nmean over layouts where each point passes '
             '(k = layouts; not paired). Bottom: ratio on layouts where both pass.\n'
             'Bars: layout-bootstrap 95% CI; hollow: fewer than 3 layouts.', ha='center', va='bottom', fontsize=6.0,
             color='#666666')
    fig.tight_layout(rect=(0, 0.085, 1, 0.95))
    for ext in ('pdf', 'png'):
        fig.savefig(out_dir / f'fig_mod.{ext}')
    plt.close(fig)


def verify_checks(checks, I, states):
    """逐图点从原始行另算（不经 aggregate）：均值与分母须与图中数值相同。"""
    bad = []
    for c in checks:
        sts = [d for d, n in states if n == c['noise']]
        if c['fig'] == 'mod':
            if c['row'] in ('n_own', 'n_bfp9_B_own'):
                f_ = 'mod' if c['row'] == 'n_own' else 'bfp9'
                v = [I[(d, c['noise'], '7-2x', f_)]['n_sel'] for d in sts if passed(I.get((d, c['noise'], '7-2x', f_)))]
                ref, k = (float(np.mean(v)) if v else None), len(v)
            else:
                split = c['split']
                v = [I[(d, c['noise'], '7-2x', 'mod')]['wire_sel'] / I[(d, c['noise'], split, 'bfp9')]['wire_sel'] for d in sts
                     if passed(I.get((d, c['noise'], '7-2x', 'mod'))) and passed(I.get((d, c['noise'], split, 'bfp9')))]
                ref, k = (float(np.mean(v)) if v else None), len(v)
        else:
            fmt = f"{c['fig']}{c['width']}"
            e = {s: {d: I.get((d, c['noise'], s, fmt)) for d in sts} for s in ('7-1', '7-2x')}
            sp = c['split']
            if c['row'] == 'n_common':
                cm = [d for d in sts if passed(e['7-1'][d]) and passed(e['7-2x'][d])]
                v = [e[sp][d]['n_sel'] for d in cm]
            elif c['row'] == 'n_own_isolated':
                cm = [d for d in sts if passed(e['7-1'][d]) and passed(e['7-2x'][d])]
                v = [e[sp][d]['n_sel'] for d in sts if passed(e[sp][d])] if not cm else [float('nan')]
            elif c['row'] == 'coverage':
                v = [1 for d in sts if passed(e[sp][d])]
            else:
                base = f"{c['fig']}9" if c['row'] == 'rel9' else 'mod'
                bsp = sp if c['row'] == 'rel9' else '7-2x'
                v = [e[sp][d]['wire_sel'] / I[(d, c['noise'], bsp, base)]['wire_sel'] for d in sts
                     if passed(e[sp][d]) and passed(I.get((d, c['noise'], bsp, base)))]
            k = len(v)
            if c['row'] == 'coverage':
                ref = k / len(sts) if sts else None
            else:
                ref = float(np.mean(v)) if v else None
        val = c['value']
        val = None if (val is None or (isinstance(val, float) and np.isnan(val))) else float(val)
        same = (ref is None and val is None) or (ref is not None and val is not None and abs(ref - val) <= 1e-12)
        if not same or k != c['k'] or len(sts) != c['N']:
            bad.append(dict(c, ref=ref, k_ref=k, N_ref=len(sts)))
    return bad


def md_table(pairs, fam):
    P = [p for p in pairs if p['codec'] == fam]
    lines = [f'### {FAM_LABEL[fam]}', '',
             '| 噪声 | 位宽 | N | A 通过 | B 通过 | 共同 | A 的 n（95% CI） | B 的 n（95% CI） | A − B（95% CI） | '
             'A 相对 9 位（k） | B 相对 9 位（k） | A/Cat B mod（k） | B/Cat B mod（k） | A 无解/复核失败/ZF<T | B 无解/复核失败/ZF<T |',
             '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']

    def ci(m, lo, hi, nd=2):
        if m is None:
            return '—'
        return f'{m:.{nd}f}' + (f' [{lo:.{nd}f}, {hi:.{nd}f}]' if lo is not None else '')

    for p in sorted(P, key=lambda p: (p['noise'], -(p['width'] or 0))):
        lines.append(
            f"| {p['noise']} | {p['width'] if p['width'] else '3 (mod)'} | {p['N']} | {p['pass_A']} | {p['pass_B']} | "
            f"{p['common']} | {ci(p['mean_n_A'], p['lo_n_A'], p['hi_n_A'])} | {ci(p['mean_n_B'], p['lo_n_B'], p['hi_n_B'])} | "
            f"{ci(p['diff_AminusB'], p['diff_lo'], p['diff_hi'])} | {ci(p['rel9_A'], p['rel9_lo_A'], p['rel9_hi_A'], 3)} ({p['rel9_k_A']}) | "
            f"{ci(p['rel9_B'], p['rel9_lo_B'], p['rel9_hi_B'], 3)} ({p['rel9_k_B']}) | "
            f"{ci(p['relmod_A'], p['relmod_lo_A'], p['relmod_hi_A'], 3)} ({p['relmod_k_A']}) | "
            f"{ci(p['relmod_B'], p['relmod_lo_B'], p['relmod_hi_B'], 3)} ({p['relmod_k_B']}) | "
            f"{p['nocand_A']}/{p['recheck_fail_A']}/{p['d05_below_T_A']} | {p['nocand_B']}/{p['recheck_fail_B']}/{p['d05_below_T_B']} |")
    return '\n'.join(lines) + '\n'


def run_summary(a, run):
    rows = load_rows(a.src)
    run.log('行数', len(rows), '来源', a.src)
    I, states, noises, pairs = aggregate(rows)
    out = run.dir
    write_csv(out / 'samples.csv', samples(rows))
    write_csv(out / 'selected.csv', selected(rows))
    write_csv(out / 'pairs.csv', pairs)
    wr = witness_rows(rows)
    write_csv(out / 'witnesses.csv', wr)
    rev, lowest, nonmono = findings(I, rows)
    write_csv(out / 'reversals.csv', rev)
    write_csv(out / 'lowest_width.csv', lowest)
    write_csv(out / 'screen_nonmonotone.csv', nonmono)
    plt = _style()
    checks = []
    for fam in FAMS:
        fig_codec(plt, fam, pairs, noises, out, checks)
    fig_mod(plt, pairs, noises, out, checks, I, states)
    bad = verify_checks(checks, I, states)
    run.save_json('figcheck.json', dict(n_points=len(checks), mismatches=bad, points=checks))
    kinds = {}
    for x in wr:
        key = (x['split'], x['fam'], x['kind'])
        kinds[key] = kinds.get(key, 0) + 1
    ver = [x for x in wr if x['kind'] == 'prelim_witness']
    md = ['# 16 RU 位宽扫描汇总', '', f'来源：{", ".join(a.src)}；状态数 {len(states)}（布局 × 噪声），行文件 {len(rows)}。', '',
          '口径：RU 数为两切分共同 `pass_verified` 的布局上的每 PRG 激活 RU 数均值；区间为按布局自举 95%（10000 次）。'
          '相对负载在该切分同时通过本格式与同族 9 位的布局上计算；相对调制参考在同状态 Cat B mod 通过的布局上计算。', '']
    for fam in FAMS + ('mod',):
        md.append(md_table(pairs, fam))
    md += ['## 同族降位增补分类', '', '| 切分 | 族 | 类别 | 数 |', '| --- | --- | --- | --- |']
    md += [f'| {k[0]} | {k[1]} | {k[2]} | {v} |' for k, v in sorted(kinds.items(), key=lambda kv: tuple(map(str, kv[0])))]
    md += ['', '### 见证分母（每个 切分 × 族 × 噪声；可判定 = 9 位 pass_verified）', '',
           '| 切分 | 族 | 噪声 | 状态 | 可判定 | prelim_witness（三臂通过） | same_n | fewer_rus | augment_no_saving | '
           'fixed_low_attains_indep | not_superset | low_not_verified |', '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for split in ('7-1', '7-2x'):
        for fam in FAMS:
            for noise in noises:
                rs = [r for r in rows if r['split'] == split and r['fam'] == fam and r['noise'] == noise]
                det = [r for r in rs if r['witness']['base_status'] == 'pass_verified']
                its = [it for r in det for it in r['witness']['items']]
                cnt = {k: sum(1 for it in its if it.get('kind') == k) for k in
                       ('prelim_witness', 'same_n', 'fewer_rus_than_9bit', 'augment_no_saving', 'fixed_low_attains_indep',
                        'not_superset', 'low_not_verified')}
                nv = sum(1 for it in its if it.get('kind') == 'prelim_witness' and it.get('verified'))
                md.append(f"| {split} | {fam} | {noise} | {len(rs)} | {len(det)} | {cnt['prelim_witness']} ({nv}) | "
                          f"{cnt['same_n']} | {cnt['fewer_rus_than_9bit']} | {cnt['augment_no_saving']} | "
                          f"{cnt['fixed_low_attains_indep']} | {cnt['not_superset']} | {cnt['low_not_verified']} |")
    md += ['', '### 最低可用位宽（独立复核通过的最低位宽；“无” = 9…3 均未通过）', '',
           '| 切分 | 族 | 噪声 | 状态 | 最低位宽分布 |', '| --- | --- | --- | --- | --- |']
    for split in ('7-1', '7-2x'):
        for fam in FAMS:
            for noise in noises:
                ls = [x['lowest_verified_width'] for x in lowest if x['split'] == split and x['fam'] == fam and
                      x['noise'] == noise]
                dist = {}
                for v in ls:
                    dist['无' if v is None else v] = dist.get('无' if v is None else v, 0) + 1
                md.append(f"| {split} | {fam} | {noise} | {len(ls)} | " +
                          ', '.join(f'{k}: {v}' for k, v in sorted(dist.items(), key=lambda kv: str(kv[0]))) + ' |')
    zs = zf_target_sensitivity(rows)
    write_csv(out / 'zf_target_sensitivity.csv', zs)
    md += ['', zf_sens_table(zs, noises)]
    md += ['', f'初步净节省见证 {len(ver)} 个，其中三臂完整核对通过 {sum(1 for x in ver if x["verified"])} 个。', '',
           f'相邻位宽反转（低位需要的 RU 少于高位，均已独立复核）：{len(rev)} 例；筛选可行 n 非区间：{len(nonmono)} 例。', '',
           f'图点核对：{len(checks)} 点，不一致 {len(bad)} 点。', '']
    (out / 'tables.md').write_text('\n'.join(md), encoding='utf-8')
    rp = ['# 重放命令', '', '在主题目录 `src/dfh_tradeoff/` 下运行（Python 为平台根 `.venv/bin/python`）。', '']
    for s in a.src:
        meta = json.loads((cd.RESULTS_DIR / s / 'metadata.json').read_text())
        rp += [f'- `{s}`：`{meta["command"]}`（cwd `{meta["cwd"]}`）']
    rp += ['', '单个作业重算（与行文件逐项比较）：', '', '```python',
           'import json, common_dfh as cd; cd.set_dims(64)',
           'import sweep16 as SW',
           "info = json.load(open(cd.RESULTS_DIR / '<扫描目录>' / 'd05' / '<布局>.json'))",
           "row = SW.sweep_job((info, <噪声>, '<7-1|7-2x>', '<bfp|bs|mu>', 'witness'))", '```', '',
           f'汇总：`{" ".join(["plot16.py"] + [f"--src {s}" for s in a.src])}`。']
    (out / 'replay.md').write_text('\n'.join(rp) + '\n', encoding='utf-8')
    run.meta['n_rows'] = len(rows)
    run.log('图点', len(checks), '不一致', len(bad), '见证', len(ver))
    return not bad


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', nargs='+', required=True)
    p.add_argument('--tag', default=None)
    a = p.parse_args()
    run = cd.Run('s16_summary', vars(a), a.tag)
    cd.main_guard(run, lambda r: run_summary(a, r))


if __name__ == '__main__':
    main()
