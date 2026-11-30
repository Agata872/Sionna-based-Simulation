"""M1-R1：M1-E4 原始结果的离线重汇总（不重训、不重算，只读 raw_<格>.npz），写入新目录。

修正：M1-E4 的 summarize 把全部 MRT 方法（含开放域头 *_open_*）都与主域参照比较。这里改为
  主域方法（算法 1、全开、SLR、贪心、GNN/无 MP 的前缀与阈值）仍与主域参照比，判据与冻结口径完全相同；
  开放域头（gnn_open_*、nomp_open_*）只与开放域穷举比（仅 N = 8 的 C0、C1 有）；没有开放域穷举的格只报 SE，不报缺口；
  两个域的最优值差（开放域穷举 − 主域穷举）另列。
抽查：开放域方法相对开放域穷举的缺口不得为负（逐状态 SE ≤ 开放域穷举 + 1e-9）。
核对：主域结果与 M1-E4 summary.json 逐项相同（主域口径未变）。
无消息传递对照与 GNN 共享含全局手工统计的输入特征（e3、e5–e7、a1–a2 等），消融只说明学习式消息传递的边际作用。
"""

import argparse
import json
from pathlib import Path

import numpy as np

import common

MRT_BASE = ('alg1_mapped', 'alg1_global', 'all_on', 'slr_prefix', 'greedy')
ZF_BASE = ('all_on', 'gain_only', 'backward', 'q_prefix')
CELLS = ('C0_8x3', 'C1_8x3_heldout_noise', 'C2_16x3', 'C2_32x3', 'C2_64x3', 'C3_32x5', 'C3_32x10', 'C3_32x20',
         'C4_64x10x10prb')


def group(keys):
    g = {}
    for k in keys:
        if '_s' in k and k.rsplit('_s', 1)[1].isdigit():
            g.setdefault(k.rsplit('_s', 1)[0], []).append(k)
        else:
            g[k] = [k]
    return g


def stats(x_raw, ref, a1=None):
    x = np.where(np.isfinite(x_raw), x_raw, 0.0)
    gap = (ref[..., None] - x) / ref[..., None]
    att = (x >= 0.98 * ref[..., None] - 1e-12).astype(float)
    d = dict(mean_se=common.bootstrap_ci(x), rel_gap=common.bootstrap_ci(gap), attain_098=common.bootstrap_ci(att),
             min_rel_gap_state=float(gap.min()))
    if a1 is not None:
        d['rel_diff_vs_alg1'] = common.bootstrap_ci((x - a1[..., None]) / a1[..., None])
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval', required=True)
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    run = common.Run('m1_eval_resummary', dict(source=a.eval, cells=CELLS), tag=a.tag)
    old = json.loads((Path(a.eval) / 'summary.json').read_text())
    out, checks = {}, {}
    for cell in CELLS:
        z = np.load(Path(a.eval) / f'raw_{cell}.npz')
        se = {k.split('__', 1)[1]: z[k] for k in z.files if k.startswith('mrt__') and not k.endswith('__kappa')}
        main_keys = [k for k in se if k not in ('exh_main', 'exh_open') and '_open_' not in k]
        open_keys = [k for k in se if '_open_' in k]
        ref_main = se['exh_main'] if 'exh_main' in se else np.max(np.stack([se[b] for b in MRT_BASE]), 0)
        S = dict(main_reference='主域穷举' if 'exh_main' in se else '非学习基线逐状态最大值：' + '、'.join(MRT_BASE),
                 main={}, open={})
        a1 = se['alg1_mapped']
        for g, ks in group(main_keys).items():
            S['main'][g] = stats(np.stack([se[k] for k in ks], -1), ref_main, a1)
        if 'exh_open' in se:
            ref_open = se['exh_open']
            S['open_reference'] = '开放域穷举'
            S['domain_gap_open_minus_main'] = dict(
                rel=common.bootstrap_ci((se['exh_open'] - se['exh_main']) / se['exh_open']),
                abs=common.bootstrap_ci(se['exh_open'] - se['exh_main']),
                min_state=float(np.min(se['exh_open'] - se['exh_main'])))
            neg = {}
            for g, ks in group(open_keys).items():
                x = np.stack([se[k] for k in ks], -1)
                S['open'][g] = stats(x, ref_open)
                neg[g] = float(np.max(x - ref_open[..., None]))
            S['open_spotcheck_max_excess_over_exh_open'] = neg
            checks[f'{cell}: 开放域方法无负缺口'] = all(v <= 1e-9 for v in neg.values())
        else:
            S['open_reference'] = '无（N > 8 时开放域不可穷举，只报 SE）'
            for g, ks in group(open_keys).items():
                S['open'][g] = dict(mean_se=common.bootstrap_ci(np.stack([se[k] for k in ks], -1)))
        # 主域结果与 M1-E4 原汇总逐项相同
        same = all(np.allclose(S['main'][g]['rel_gap'], old[cell]['mrt'][g]['rel_gap'], rtol=0, atol=1e-12) and
                   np.allclose(S['main'][g]['attain_098'], old[cell]['mrt'][g]['attain_098'], rtol=0, atol=1e-12)
                   for g in S['main'])
        checks[f'{cell}: 主域与 M1-E4 汇总相同'] = bool(same)
        out[cell] = S
        run.log(cell, 'domain gap', S.get('domain_gap_open_minus_main', {}).get('rel'),
                {g: v['rel_gap'] for g, v in S['open'].items() if 'rel_gap' in v})
    g = out['C0_8x3']['main']['gnn_prefix']
    out['passline_C0_main_domain'] = dict(gap_ub_le_3pct=g['rel_gap'][2] <= 0.03, attain_ge_90pct=g['attain_098'][0] >= 0.90,
                                          diff_vs_alg1_lb_ge_m1pct=g['rel_diff_vs_alg1'][1] >= -0.01,
                                          values=dict(gap=g['rel_gap'], attain=g['attain_098'], diff=g['rel_diff_vs_alg1']))
    out['checks'] = checks
    out['ablation_scope'] = ('无消息传递对照与 GNN 共享含全局手工统计的输入（e3 相对 UE 最强 AP、e5–e7 相对同流全开总泄漏、'
                             'a1–a2 全开 ZF 行功率、a4/u2 映射计数），两者之差只代表学习式消息传递的边际作用，'
                             '不代表跨 AP 信息的全部价值。')
    run.save_json('summary.json', out)
    run.log('checks', checks)
    run.finish(all(checks.values()))


if __name__ == '__main__':
    main()
