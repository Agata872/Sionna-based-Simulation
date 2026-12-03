"""WS-S 汇总：位宽扫描曲线、w*、形状分类与机理（登记见 experiments.md 的“WS 位宽折中”）。

输入 results/<test>/rows.json（WS-E），输出 results/ws_summary_YYYYMMDD[_tag]/summary.json 与 tables.md。
- 分母：理想 RU 级可行（ideal_feasible）的状态。
- 每个切分 × 噪声档（另加三档合并）、每个配置：选码可行数、盲测真实达标数（复核样本真实 SE ≥ T）、平均 RU-PRG、
  平均 u_min、平均账单、每 RU-PRG 字节、相对 BFP9 的账单比（两者都可行的状态；布局 bootstrap 95% 区间，种子 0，2,000 次）、
  “固定理想最少 RU-PRG 激活”在该配置下的账单（不多开 RU-PRG 时的字节，仅作机理参照）。
- w*：主扫描 BFP 9…1 中账单最小者（并列取较大 w）；形状：回升 / 平台 / 断崖（登记的 1% 门限）。
"""

import argparse
import json

import numpy as np

import common_ws as cw

MAIN = [f'bfp{w}' for w in range(9, 0, -1)]
REFS = {'7-1': ['fx16', 'bfp12', 'bfp11', 'bfp10'], '7-2x': ['fx16', 'mod', 'bfp12', 'bfp11', 'bfp10']}
SPLITS = ('7-1', '7-2x')
NOISES = (-90, -70, -50)
RISE = 0.01


def boot_ci(groups, n=2000, seed=0):
    """groups：每个布局的值列表（布局等权，组内平均）。返回 (均值, 下界, 上界)。"""
    groups = [g for g in groups if len(g)]
    if not groups:
        return None, None, None
    means = np.array([np.mean(g) for g in groups])
    rng = np.random.default_rng(seed)
    bs = [means[rng.integers(0, len(means), len(means))].mean() for _ in range(n)]
    return float(means.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def shape_of(L):
    """L：{w: 账单}（只含可行的主扫描位宽）。返回 (w*, 形状)。"""
    if not L:
        return None, 'none'
    ws = sorted(L, reverse=True)
    best = min(ws, key=lambda w: (L[w], -w))
    lower = [w for w in ws if w < best]
    if not lower:
        return best, 'cliff'
    if any(L[w] > (1 + RISE) * L[best] for w in lower):
        return best, 'rise'
    return best, 'plateau'


def summarize(rows):
    out = {}
    for split in SPLITS:
        out[split] = {}
        for noise in NOISES + ('all',):
            R = [r for r in rows if r['ideal_feasible'] and (noise == 'all' or r['noise'] == noise)]
            cell = dict(n_states=len(R), configs={}, wstar={}, shapes={})
            for nm in REFS[split] + MAIN:
                xs = [(r, r['res'][split][nm]) for r in R]
                feas = [(r, x) for r, x in xs if x['feasible']]
                att = [x['blind']['attain_true'] for _, x in feas]
                pw = [x['blind']['power_ok'] for _, x in feas]
                by_lay = {}
                for r, x in feas:
                    b9 = r['res'][split]['bfp9']
                    if b9['feasible']:
                        by_lay.setdefault(r['d'], []).append(x['bill'] / b9['bill'])
                m, lo, hi = boot_ci(list(by_lay.values()))
                pen = [(x['bill'] - r['ideal_umin_bill'][split][nm]) / x['bill'] for r, x in feas]
                cell['configs'][nm] = dict(
                    n_feasible=len(feas), n_attain=int(sum(att)), n_power_ok=int(sum(pw)),
                    mean_u=float(np.mean([x['u'] for _, x in feas])) if feas else None,
                    mean_u_min=float(np.mean([x['u_min'] for _, x in feas])) if feas else None,
                    mean_bill=float(np.mean([x['bill'] for _, x in feas])) if feas else None,
                    bytes_per_ruprg=float(np.mean([x['bill'] / x['u'] for _, x in feas])) if feas else None,
                    ratio_vs_bfp9=dict(mean=m, lo=lo, hi=hi, n=sum(len(v) for v in by_lay.values())),
                    extra_ru_share=float(np.mean(pen)) if pen else None,
                    mean_runs=float(np.mean([x['runs'] for _, x in feas])) if feas else None,
                    iq_share=float(np.mean([x['comp']['iq_payload'] / x['comp']['total'] for _, x in feas])) if feas else None,
                    mean_max_se_over_T=float(np.mean([x['max_se'] / r['T'] for r, x in xs])) if xs else None)
            ws_, sh = [], []
            for r in R:
                L = {int(nm[3:]): r['res'][split][nm]['bill'] for nm in MAIN if r['res'][split][nm]['feasible']}
                w, s = shape_of(L)
                ws_.append(w)
                sh.append(s)
            cell['wstar'] = {str(w): int(sum(1 for x in ws_ if x == w)) for w in sorted(set(ws_), key=lambda z: (z is None, z))}
            cell['shapes'] = {s: int(sum(1 for x in sh if x == s)) for s in ('rise', 'plateau', 'cliff', 'none')}
            out[split][str(noise)] = cell
    return out


def checks(rows):
    c = dict(n_rows=len(rows), n_ideal_feasible=sum(1 for r in rows if r['ideal_feasible']), power_violations=0,
             bill_diff_nonzero=0, parse_nonzero=0, direct_se_max=0.0, direct_c_mismatch=0, direct_ok_false=0, n_sel=0,
             ls_moves=0, pool_src_umin=0)
    for r in rows:
        for split in SPLITS:
            for nm, x in r['res'].get(split, {}).items():
                if not x['feasible']:
                    continue
                c['n_sel'] += 1
                b = x['blind']
                c['power_violations'] += int(not b['power_ok'])
                c['bill_diff_nonzero'] += int(b['bill_diff_full'] != 0 or b['bill_diff_fast'] != 0)
                c['parse_nonzero'] += int(b['parse_bit_diff'] != 0)
                c['direct_se_max'] = max(c['direct_se_max'], x['direct']['se_diff'])
                c['direct_c_mismatch'] += int(not x['direct']['c_equal'])
                c['direct_ok_false'] += int(not x['direct']['ok'])
                c['ls_moves'] += int(x['ls_moves'] > 0)
                c['pool_src_umin'] += int(x['pool_src'][0] == 'umin')
    return c


def md(summ):
    lines = []
    for split in SPLITS:
        for noise in NOISES + ('all',):
            cell = summ[split][str(noise)]
            lines.append(f'\n### {split}，噪声 {noise}（理想可行 {cell["n_states"]} 个状态）\n')
            lines.append('| 配置 | 可行 | 真实达标 | RU-PRG | u_min | 账单（字节） | 每 RU-PRG 字节 | 相对 BFP9 [95%] | IQ 占比 | 最大 SE/T |')
            lines.append('|---|---:|---:|---:|---:|---:|---:|---|---:|---:|')
            for nm, x in cell['configs'].items():
                rv = x['ratio_vs_bfp9']
                rs = '—' if rv['mean'] is None else f'{rv["mean"]:.3f} [{rv["lo"]:.3f}, {rv["hi"]:.3f}]（{rv["n"]}）'
                f = (lambda v, p='{:.1f}': '—' if v is None else p.format(v))
                lines.append(f'| {nm} | {x["n_feasible"]} | {x["n_attain"]} | {f(x["mean_u"])} | {f(x["mean_u_min"])} | '
                             f'{f(x["mean_bill"], "{:,.0f}")} | {f(x["bytes_per_ruprg"], "{:,.0f}")} | {rs} | '
                             f'{f(x["iq_share"], "{:.3f}")} | {f(x["mean_max_se_over_T"], "{:.4f}")} |')
            lines.append(f'\nw* 分布：{cell["wstar"]}；形状：{cell["shapes"]}\n')
    return '\n'.join(lines) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test', default='ws_test_20261201')
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    run = cw.Run('ws_summary', vars(a), tag=a.tag)
    data = json.loads((cw.RESULTS_DIR / a.test / 'rows.json').read_text())
    rows = data['rows']
    summ = summarize(rows)
    chk = checks(rows)
    run.save_json('summary.json', dict(summary=summ, checks=chk, delta=data['delta'], k=data['k'], test=a.test))
    (run.dir / 'tables.md').write_text(md(summ))
    run.log('核对', json.dumps(chk, ensure_ascii=False))
    run.finish(True)


if __name__ == '__main__':
    main()
