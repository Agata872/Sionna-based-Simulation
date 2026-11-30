"""从 M1 各结果目录的 summary.json 生成报告用的 Markdown 表（只读）。
用法：python report_tables.py --small <dir> --anchor <dir> --eval <dir> --train <dir>
"""

import argparse
import json
from pathlib import Path


def ci(t, pct=False, nd=2):
    f = 100 if pct else 1
    return f'{t[0] * f:.{nd}f} [{t[1] * f:.{nd}f}, {t[2] * f:.{nd}f}]'


def small_table(d):
    s = json.loads((Path(d) / 'summary.json').read_text())
    keys = [('mrt_exh_open', '开放域穷举'), ('mrt_exh_main', '主域穷举'), ('mrt_alg1_mapped', '算法 1'),
            ('mrt_greedy', '前向贪心'), ('mrt_slr_prefix', 'SLR 前缀'), ('mrt_all_on', '全开'),
            ('mrt_round_robin', 'RR'), ('zf_exh_zf', 'ZF 穷举'), ('zf_all_on', 'ZF 全开')]
    out = []
    for tag in ('p10', 'p1'):
        out.append(f'\n{tag}（mean SE，95% 区间，测试 500 布局）\n')
        out.append('| 噪声 | ' + ' | '.join(k[1] for k in keys) + ' |')
        out.append('|---' * (len(keys) + 1) + '|')
        for nd in ('-90', '-80', '-70', '-60', '-50'):
            out.append(f'| {nd} | ' + ' | '.join(f'{s[tag][nd][k][0]:.2f}' for k, _ in keys) + ' |')
        out.append('\n| 噪声 | 算法 1 相对主域穷举缺口 % | 主域相对开放域缺口 % | ZF 全开相对穷举缺口 % | ZF 全开即最优比例 |')
        out.append('|---|---|---|---|---|')
        for nd in ('-90', '-80', '-70', '-60', '-50'):
            r = s[tag][nd]
            out.append(f"| {nd} | {ci(r['mrt_alg1_mapped_rel_gap_to_exh_main'], True)} | "
                       f"{ci(r['mrt_domain_gap_main_vs_open'], True)} | {ci(r['zf_all_on_rel_gap_to_exh'], True, 3)} | "
                       f"{r['zf_all_on_is_opt_frac']:.3f} |")
    return '\n'.join(out)


def anchor_table(d):
    s = json.loads((Path(d) / 'summary.json').read_text())
    out = [f"RAP_val: {s['rap_val']}；图 4 口径 2.5% 损失 AP 数: "
           f"{ {u: v['rap_for_2p5pct_loss'] for u, v in s['fig4_like_zf'].items()} }"]
    keys = [('mrt_alg1_mapped', '算法 1（映射内最强）'), ('mrt_alg1_global', '算法 1（全局最强）'), ('mrt_greedy', 'MRT 贪心'),
            ('mrt_slr_prefix', 'SLR 前缀'), ('mrt_all_on', 'MRT 全开'), ('mrt_round_robin', 'RR'), ('zf_all_on', 'ZF 全开'),
            ('zf_alg2_rap35', '算法 2 RAP 35'), ('zf_gain_only', 'ZF 增益筛选'), ('zf_backward', 'ZF 后向贪心')]
    for st in ('testA', 'testB'):
        S = s[st]
        out.append(f'\n{st}：mean SE_10（κ）\n')
        out.append('| 方法 | ' + ' | '.join(f'{n} dBm' for n in ('-90', '-80', '-70', '-60', '-50')) + ' |')
        out.append('|---' * 6 + '|')
        for k, name in keys:
            out.append(f'| {name} | ' + ' | '.join(f"{S[n][k]['mean_se10'][0]:.1f} ({S[n][k]['kappa'][0]:.3f})"
                                                   for n in ('-90', '-80', '-70', '-60', '-50')) + ' |')
        out.append('| 算法 2 RAP_val | ' + ' | '.join(f"{S[n]['zf_alg2_rap_val']['mean_se10'][0]:.1f} (RAP {S[n]['zf_alg2_rap_val']['rap']})"
                                                     for n in ('-90', '-80', '-70', '-60', '-50')) + ' |')
        out.append(f"\n精确锚点：{json.dumps(S['exact_anchors'], ensure_ascii=False)}")
        out.append(f"其余锚点：{json.dumps(S['reported_anchors'], ensure_ascii=False)}")
        out.append(f"−60 dBm 中位数：MRT 算法 1 {S['-60']['mrt_alg1_mapped']['median_se10']}，RR {S['-60']['mrt_round_robin']['median_se10']}，"
                   f"ZF 全开 {S['-60']['zf_all_on']['median_se10']}；平均开 AP 数（算法 1）{S['-60']['mrt_alg1_mapped']['n_active']:.1f}")
        out.append(f"趋势：{json.dumps(S['fig11_trends'], ensure_ascii=False)}")
    return '\n'.join(out)


def eval_table(d):
    s = json.loads((Path(d) / 'summary.json').read_text())
    out = []
    mk = [('gnn_prefix', 'GNN 前缀(N)'), ('gnn_thresh', 'GNN 阈值(1)'), ('nomp_prefix', '无 MP 前缀(N)'),
          ('nomp_thresh', '无 MP 阈值(1)'), ('slr_prefix', 'SLR 前缀(N)'), ('alg1_mapped', '算法 1'), ('greedy', '贪心'),
          ('all_on', '全开'), ('gnn_prefix_fallback_alg1', 'GNN+回退')]
    for cell, S in s.items():
        if not cell.startswith('C'):
            continue
        m = S['mrt']
        out.append(f"\n{cell}（N={S['N']}, U={S['U']}, B={S['B']}, P={S['P']} mW, 噪声 {S['noises']}, {S['n_layouts']} 布局）"
                   f" MRT 参照：{m['reference']}，平均参照 SE {m['mean_ref']:.2f}")
        if 'domain_gap_main_vs_open' in m:
            out.append(f"主域相对开放域缺口：{ci(m['domain_gap_main_vs_open'], True)} %")
        out.append('| 方法 | 平均相对缺口 % | 达 0.98 比例 | 相对算法 1 % |')
        out.append('|---|---|---|---|')
        for k, name in mk:
            if k in m:
                r = m[k]
                out.append(f"| {name} | {ci(r['rel_gap'], True)} | {ci(r['attain_098'])} | "
                           f"{ci(r['rel_diff_vs_alg1'], True) if 'rel_diff_vs_alg1' in r else ''} |")
        for k, name in (('gnn_open_argmax', 'GNN 开放 argmax(1)'), ('gnn_open_prefix', 'GNN 开放前缀(N)'),
                        ('nomp_open_prefix', '无 MP 开放前缀(N)'), ('exh_open', '开放域穷举')):
            if k in m:
                out.append(f"| {name}（对主域参照） | {ci(m[k]['rel_gap'], True)} | {ci(m[k]['attain_098'])} | |")
        z = S['zf']
        out.append(f"ZF 参照：{z['reference']}，平均 {z['mean_ref']:.2f}")
        out.append('| ZF 方法 | 平均相对缺口 % | 达 0.98 比例 | 不可行比例 |')
        out.append('|---|---|---|---|')
        for k, name in (('gnn_prefix', 'GNN 前缀'), ('gnn_thresh', 'GNN 阈值'), ('nomp_prefix', '无 MP 前缀'),
                        ('all_on', '全开'), ('backward', '后向贪心'), ('gain_only', '增益筛选'), ('q_prefix', 'q 前缀')):
            if k in z:
                out.append(f"| {name} | {ci(z[k]['rel_gap'], True, 3)} | {ci(z[k]['attain_098'], nd=3)} | {z[k]['infeasible_frac']:.3f} |")
        out.append(f"每状态评估次数：{json.dumps({k: round(v, 1) for k, v in S['evals_per_state'].items()}, ensure_ascii=False)}")
    if 'passline_C0' in s:
        out.append(f"\n通过线 C0：{json.dumps(s['passline_C0'], ensure_ascii=False)}")
    t = Path(d) / 'timing.json'
    if t.exists():
        T = json.loads(t.read_text())
        out.append('\n计时（ms，P50 / P95，单线程 batch 1，每状态）')
        for cell, v in T.items():
            out.append(f"{cell}: " + '；'.join(f"{k} {x['p50_ms']:.2f}/{x['p95_ms']:.2f}" for k, x in v.items()))
    return '\n'.join(out)


def train_table(d):
    s = json.loads((Path(d) / 'train_summary.json').read_text())
    out = ['| 模型 | d | 参数（总/实用） | 最好验证缺口 % | epoch | 秒 |', '|---|---|---|---|---|---|']
    for i in s:
        out.append(f"| {i['name']} | {i['d']} | {i['params_total']}/{i['params_used']} | {100 * i['best_val_gap']:.3f} | "
                   f"{i['best_epoch']} | {i['train_seconds']:.0f} |")
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser()
    for k in ('small', 'anchor', 'eval', 'train'):
        ap.add_argument(f'--{k}')
    a = ap.parse_args()
    if a.small:
        print('## small\n' + small_table(a.small))
    if a.anchor:
        print('\n## anchor\n' + anchor_table(a.anchor))
    if a.train:
        print('\n## train\n' + train_table(a.train))
    if a.eval:
        print('\n## eval\n' + eval_table(a.eval))


if __name__ == '__main__':
    main()
