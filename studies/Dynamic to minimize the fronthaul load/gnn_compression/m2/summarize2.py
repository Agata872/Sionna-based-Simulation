"""M2-S1：从 M2-E1（rows.json）、M2-E3（small.json、scale.json、timing.json）、M2-D1（subgroups.json）汇总指标、配对区间与通过线（只读）。

主判定（预注册，experiments.md M2 节）：主单元 main，噪声 −90/−70/−50 dBm，测试布局 500–699，ε = 0。
  (1) 估计参考可行样本中 GNN 回退前达标（候选中找到估计侧达标解）≥ 99%；(2) 真实达标 ≥ 95%（未找到记 0）；
  (3) 相对强基线 ru_count 的配对真实达标率差 95% 下界 ≥ −1 个百分点；(4) 超出精确最少天线数的 95% 上界 ≤ 1 根/PRB（找到的状态）。
  GNN 指标先在布局内对 3 个种子与噪声档平均，再按布局 bootstrap（2,000 次，种子 0；同长度数组的配对重采样相同）。
  回退（整 RU 参考激活）另报。
规模（n32、n64，噪声 −90/−70/−50）：相对 ru_beam 与 greedy_back 中平均天线较少者，
  (a) 平均少开 ≥ 0.5 根/PRB 且下界 > 0，或 (b) 多开数上界 ≤ 0.25 根/PRB 且单状态 P95 ≤ 其一半。
CSI 子组（plan §2.2）：验证布局上参考激活真侧达标 ≥ 95% 的 (ε, 噪声) 为可靠子组，其余只作压力测试。
D05 敏感性：若 T 取 ZF 与 MRT 整 RU 最大值的较大者，主单元中哪些状态的 ZF 参考变为不可行或 T 改变；在 T 不变的状态上重算主判定。
"""

import argparse
import json
from pathlib import Path

import numpy as np

import common2 as cm

ALL = ('-90', '-80', '-70', '-60', '-50')
GROUPS = {'train_noises': ('-90', '-70', '-50'), 'held_noises': ('-80', '-60'), **{f'n{n}': (n,) for n in ALL}}
SEEDS = (17, 37, 71)
ROW_METHODS = ('exact', 'ru_level', 'all_on', 'ru_count', 'greedy_back', 'rank_power', 'rank_q', 'oracle_true')
ZF_SMALL = ('main', 'prg1', 'prg4', 'eps01', 'eps10', 'k1', 'k2', 'k8', 'u6', 'u8')
MRT_CELLS = ('mrt_k1', 'mrt_k2', 'mrt_k4', 'mrt_k8')
ZF_OF_MRT = {'mrt_k1': 'k1', 'mrt_k2': 'k2', 'mrt_k4': 'main', 'mrt_k8': 'k8'}
TEST = range(500, 700)
B = 4
TOL = 1e-9


def bt(per_d):
    """per_d：{布局: [数值]} → 布局内平均后 bootstrap。"""
    x = np.array([np.mean(v) if len(v) else np.nan for v in per_d.values()])
    p, lo, hi, n = cm.boot(x)
    return dict(mean=p, lo=lo, hi=hi, n_layouts=n)


def learned_state(x, v):
    """一个学习解（small.json 项）对照 rows.json 状态 v：返回各量（回退前与回退后）。"""
    T = v['T']
    out = dict(found=float(x['found']))
    if x['found']:
        ant, est, tru = x['cost'] / B, x['est'] / B, x['true'] / B
        out.update(ant=ant, excess=ant - v['exact']['ant_per_prb'], est_margin=est - T, true_ok=float(tru >= T - TOL),
                   retention=tru / v['ref_true'] if v['ref_true'] > 0 else np.nan, ratio=tru / est if est > 0 else np.nan,
                   ant_fb=ant, true_ok_fb=float(tru >= T - TOL))
    else:
        out.update(true_ok=0.0, ant_fb=v['ref_ant_per_prb'], true_ok_fb=float(v['ref_true_attain']))
    out['excess_fb'] = out['ant_fb'] - v['exact']['ant_per_prb']
    for base in ('ru_count', 'greedy_back'):
        b = v[base]
        out[f'diff_{base}'] = out['true_ok'] - (float(b['attain_true']) if b.get('found') else 0.0)
    return out


def zf_cell(R, L, cell, keep=None):
    """ZF 小尺度格：R 为测试布局行，L 为 small.json；keep(d, n) 可选，用于 D05 敏感性筛选。"""
    res = {}
    for gname, noises in GROUPS.items():
        G = {}
        sts = [(r, n) for r in R for n in noises if keep is None or keep(r['d'], n)]
        fe = [(r, n) for r, n in sts if r['res'][n].get('feasible_ref')]
        G['n_states'], G['n_ref_feasible'] = len(sts), len(fe)
        if not fe:
            res[gname] = G
            continue
        G['T_mean'] = float(np.mean([r['res'][n]['T'] for r, n in fe]))
        G['se_max_ru_mean'] = float(np.mean([r['res'][n]['se_max_ru'] for r, n in fe]))
        ref_att, ref_ratio = {}, {}
        for r, n in fe:
            v = r['res'][n]
            ref_att.setdefault(r['d'], []).append(float(v['ref_true_attain']))
            ref_ratio.setdefault(r['d'], []).append(v['ref_true'] / v['se_max_ru'])
        G['ref_true_attain'] = bt(ref_att)
        G['ref_true_over_est'] = dict(bt(ref_ratio), p5=float(np.percentile([x for v in ref_ratio.values() for x in v], 5)))
        G['ref_ant_per_prb'] = float(np.mean([r['res'][n]['ref_ant_per_prb'] for r, n in fe]))
        meth = {}
        for m in ROW_METHODS:
            acc = {k: {} for k in ('found', 'ant', 'true_ok', 'excess', 'retention', 'ratio')}
            ev = []
            for r, n in fe:
                v = r['res'][n]
                x = v.get(m, {})
                d = r['d']
                acc['found'].setdefault(d, []).append(float(x.get('found', False)))
                if x.get('found'):
                    acc['ant'].setdefault(d, []).append(x['ant_per_prb'])
                    acc['excess'].setdefault(d, []).append(x['ant_per_prb'] - v['exact']['ant_per_prb'])
                    if m != 'oracle_true':
                        acc['true_ok'].setdefault(d, []).append(float(x['attain_true']))
                        acc['retention'].setdefault(d, []).append(x['retention'])
                        acc['ratio'].setdefault(d, []).append(x['ratio'])
                elif m != 'oracle_true':
                    acc['true_ok'].setdefault(d, []).append(0.0)
                if f'evals_{m}' in v:
                    ev.append(v[f'evals_{m}'])
            meth[m] = {k: bt(a) for k, a in acc.items() if a}
            meth[m]['evals_per_state'] = float(np.mean(ev)) if ev else None
        meth['ru_level']['evals_per_state'] = None            # 2^N − 1 个整 RU 掩码/PRG（表内已有）
        for arch in ('gnn', 'nomp'):
            acc, per_seed = {}, {s: {} for s in SEEDS}
            margins = []
            for r, n in fe:
                v = r['res'][n]
                cellL = L.get(f"{cell}|{r['d']}", {})
                if n not in cellL:
                    continue
                for s in SEEDS:
                    q = learned_state(cellL[n][f'{arch}_s{s}'], v)
                    if 'est_margin' in q:
                        margins.append(q['est_margin'])
                    for k, val in q.items():
                        if k == 'est_margin':
                            continue
                        acc.setdefault(k, {}).setdefault(r['d'], []).append(val)
                        if k in ('found', 'excess', 'true_ok'):
                            per_seed[s].setdefault(k, {}).setdefault(r['d'], []).append(val)
            E = {k: bt(a) for k, a in acc.items()}
            E['fallback_rate'] = 1.0 - E['found']['mean'] if 'found' in E else None
            E['min_est_margin'] = float(min(margins)) if margins else None
            E['per_seed'] = {str(s): {k: bt(a) for k, a in per_seed[s].items()} for s in SEEDS}
            meth[arch] = E
        G['methods'] = meth
        res[gname] = G
    return res


def mrt_cell(R, Rzf):
    res = {}
    zf = {r['d']: r for r in Rzf}
    for gname, noises in GROUPS.items():
        G = {'n_layouts': len(R), 'coverage_all_prg_layout_rate': float(np.mean([all(r['coverage']) for r in R])),
             'coverage_any_prg_layout_rate': float(np.mean([any(r['coverage']) for r in R]))}
        fe = [(r, n) for r in R for n in noises if r['res'][n].get('feasible_ref')]
        G['ref_feasible_rate'] = len(fe) / (len(R) * len(noises))
        if fe:
            G['mrt_se_max_ru_mean'] = float(np.mean([r['res'][n]['se_max_ru'] for r, n in fe]))
            G['zf_se_max_ru_same_states'] = float(np.mean([zf[r['d']]['res'][n]['se_max_ru'] for r, n in fe]))
            G['frac_mrt_above_zf'] = float(np.mean([r['res'][n]['se_max_ru'] > zf[r['d']]['res'][n]['se_max_ru']
                                                    for r, n in fe]))
            for m in ('exact', 'ru_level', 'ru_count', 'greedy_back', 'all_on'):
                ants = [r['res'][n][m]['ant_per_prb'] for r, n in fe if r['res'][n][m].get('found')]
                G[f'{m}_found'] = float(np.mean([bool(r['res'][n][m].get('found')) for r, n in fe]))
                G[f'{m}_ant_per_prb'] = float(np.mean(ants)) if ants else None
            G['ref_true_attain'] = float(np.mean([r['res'][n]['ref_true_attain'] for r, n in fe]))
        res[gname] = G
    return res


def d05(Rmain, Rmrt):
    """T_both = 0.98·max(ZF, MRT)。返回 {(d, n): 类别}：same（T 不变）、ref_infeasible（ZF 参考 < T_both）、t_changed。"""
    mrt = {r['d']: r for r in Rmrt}
    cat = {}
    for r in Rmain:
        for n in ALL:
            z = r['res'][n]['se_max_ru']
            m = mrt[r['d']]['res'][n]
            mv = m['se_max_ru'] if m.get('feasible_ref') else -np.inf
            if mv <= z:
                cat[(r['d'], n)] = 'same'
            elif z < 0.98 * mv:
                cat[(r['d'], n)] = 'ref_infeasible'
            else:
                cat[(r['d'], n)] = 't_changed'
    return cat


def scale_summary(scale, timing):
    out, pls = {}, {}
    for cell in sorted({k.split('|')[0] for k in scale}):
        keys = sorted([k for k in scale if k.startswith(cell + '|')], key=lambda k: int(k.split('|')[1]))
        noises = sorted({n for k in keys for n in scale[k]}, key=lambda s: int(s))
        groups = {'train_noises': [n for n in noises if n in GROUPS['train_noises']],
                  'held_noises': [n for n in noises if n in GROUPS['held_noises']]}
        groups.update({f'n{n}': [n] for n in noises})
        C = {}
        names = ['all_on', 'ru_level', 'ru_beam', 'greedy_back', 'rank_power', 'rank_q']
        for gname, gn in groups.items():
            if not gn:
                continue
            G = {'noises': gn, 'n_layouts': len(keys)}
            per = {}
            for k in keys:
                d = int(k.split('|')[1])
                for n in gn:
                    v = scale[k][n]
                    T = v['T']
                    for nm in names + [f'{a}_s{s}' for a in ('gnn', 'nomp') for s in SEEDS]:
                        x = v[nm]
                        P = per.setdefault(nm, {q: {} for q in ('found', 'ant', 'true_ok', 'evals')})
                        P['found'].setdefault(d, []).append(float(x['found']))
                        P['evals'].setdefault(d, []).append(x['evals'])
                        if x['found']:
                            P['ant'].setdefault(d, []).append(x['cost'] / B)
                            P['true_ok'].setdefault(d, []).append(float(x['true'] / B >= T - TOL))
                        else:
                            P['true_ok'].setdefault(d, []).append(0.0)
            G['methods'] = {nm: {q: bt(a) for q, a in P.items() if a} for nm, P in per.items()}
            for a in ('gnn', 'nomp'):                                   # 种子平均
                agg = {q: {} for q in ('found', 'ant', 'true_ok', 'evals')}
                for q in agg:
                    for s in SEEDS:
                        for d, vals in per[f'{a}_s{s}'][q].items():
                            agg[q].setdefault(d, []).extend(vals)
                G['methods'][a] = {q: bt(x) for q, x in agg.items() if x}
            base = min(('ru_beam', 'greedy_back'), key=lambda nm: G['methods'][nm]['ant']['mean'])
            G['strong_baseline'] = base
            for a in ('gnn', 'nomp', 'rank_power', 'rank_q', 'ru_level', 'all_on'):
                red, n_skip = {}, 0
                for k in keys:
                    d = int(k.split('|')[1])
                    for n in gn:
                        v = scale[k][n]
                        cand = [v[f'{a}_s{s}'] for s in SEEDS] if a in ('gnn', 'nomp') else [v[a]]
                        if not v[base]['found'] or not all(c['found'] for c in cand):
                            n_skip += 1
                            continue
                        red.setdefault(d, []).append(v[base]['cost'] / B - np.mean([c['cost'] for c in cand]) / B)
                G[f'reduction_{a}_vs_{base}'] = dict(bt(red), n_states_skipped=n_skip)
            C[gname] = G
        out[cell] = C
        if cell in ('n32', 'n64'):
            G = C['train_noises']
            base = G['strong_baseline']
            red = G[f'reduction_gnn_vs_{base}']
            t = timing.get(cell, {})
            gp95 = t.get('gnn_state', {}).get('p95_ms', np.nan)
            bp95 = t.get(f'{base}_state', {}).get('p95_ms', np.nan)
            pls[cell] = dict(strong_baseline=base, reduction=red, gnn_found=G['methods']['gnn']['found'],
                             gnn_p95_ms=gp95, baseline_p95_ms=bp95,
                             option_a=bool(red['mean'] >= 0.5 and red['lo'] > 0),
                             option_b=bool(-red['lo'] <= 0.25 and gp95 <= 0.5 * bp95))
            pls[cell]['pass_'] = pls[cell]['option_a'] or pls[cell]['option_b']
    return out, pls


def passline(G):
    m = G['methods']['gnn']
    return {
        '(1) 回退前估计达标 ≥ 99%': dict(value=m['found'], pass_=bool(m['found']['mean'] >= 0.99)),
        '(2) 真实达标 ≥ 95%': dict(value=m['true_ok'], pass_=bool(m['true_ok']['mean'] >= 0.95)),
        '(3) 相对 ru_count 真实达标率差下界 ≥ −1 pp': dict(value=m['diff_ru_count'],
                                                       pass_=bool(m['diff_ru_count']['lo'] >= -0.01)),
        '(4) 超精确天线数上界 ≤ 1 根/PRB': dict(value=m['excess'], pass_=bool(m['excess']['hi'] <= 1.0))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exact', required=True)
    ap.add_argument('--eval', required=True)
    ap.add_argument('--subgroups', required=True)
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    run = cm.Run('m2_summary', dict(exact=a.exact, eval=a.eval, subgroups=a.subgroups), tag=a.tag)
    rows = json.loads((Path(a.exact) / 'rows.json').read_text())
    small = json.loads((Path(a.eval) / 'small.json').read_text())
    scale = json.loads((Path(a.eval) / 'scale.json').read_text())
    timing = json.loads((Path(a.eval) / 'timing.json').read_text())
    sub = json.loads((Path(a.subgroups) / 'subgroups.json').read_text())
    test = set(TEST)
    byc = {}
    for r in rows:
        if r['d'] in test:
            byc.setdefault(r['cell'], []).append(r)
    for c in byc:
        byc[c].sort(key=lambda r: r['d'])
    out = {'small': {c: zf_cell(byc[c], small, c) for c in ZF_SMALL},
           'mrt': {c: mrt_cell(byc[c], byc[ZF_OF_MRT[c]]) for c in MRT_CELLS}}
    out['passline_main'] = passline(out['small']['main']['train_noises'])
    out['passline_main_held_noises'] = passline(out['small']['main']['held_noises'])
    cat = d05(byc['main'], byc['mrt_k4'])
    out['d05'] = {k: int(sum(1 for (d, n), c in cat.items() if c == k and n in GROUPS['train_noises']))
                  for k in ('same', 'ref_infeasible', 't_changed')}
    d05cell = zf_cell(byc['main'], small, 'main', keep=lambda d, n: cat[(d, n)] == 'same')
    out['passline_main_d05_same_T'] = passline(d05cell['train_noises'])
    out['subgroups_val'] = {k: v for k, v in sub.items() if k.startswith('val|')}
    out['subgroup_checks'] = {k: v for k, v in sub.items() if k.startswith('check')}
    out['scale'], out['passline_scale'] = scale_summary(scale, timing)
    out['timing'] = timing
    # M3 冻结输入：主单元测试状态（5 档噪声）各方法选中的掩码、T 与估计/真实 SE（每 PRB 平均）
    frozen = []
    for r in byc['main']:
        L = small.get(f"main|{r['d']}", {})
        for n, v in r['res'].items():
            if not v.get('feasible_ref'):
                continue
            item = dict(layout=r['d'], noise_dbm=int(n), T=v['T'], se_max_ru=v['se_max_ru'], ref_true=v['ref_true'],
                        ref_ant_per_prb=v['ref_ant_per_prb'])
            for m in ('exact', 'ru_count', 'greedy_back', 'ru_level'):
                x = v[m]
                item[m] = dict(found=x.get('found'), masks=x.get('masks'), ant_per_prb=x.get('ant_per_prb'),
                               est=x.get('est'), true=x.get('true'))
            for s in SEEDS:
                x = L.get(n, {}).get(f'gnn_s{s}', {})
                f = bool(x.get('found'))
                item[f'gnn_s{s}'] = dict(found=f, masks=x.get('masks'), ant_per_prb=x['cost'] / B if f else None,
                                         est=x['est'] / B if f else None, true=x['true'] / B if f else None)
            frozen.append(item)
    run.save_json('m3_frozen_inputs.json', dict(
        cell=dict(M=16, K=4, U=4, B=4, PRG=2, eps=0.0, F='zf', layouts='500–699', noises_dbm=[int(n) for n in ALL]),
        mask_format='每 PRG 一个整数位掩码（PRG 0 = PRB {0, 1}，PRG 1 = PRB {2, 3}），bit j = 天线 j，RU = j // K',
        units='T、est、true、se_max_ru 为每 PRB 平均 SE（bit/s/Hz）', states=frozen))
    run.save_json('summary.json', out)
    run.log('passline_main', json.dumps(out['passline_main'], ensure_ascii=False, default=float))
    run.log('passline_scale', json.dumps(out['passline_scale'], ensure_ascii=False, default=float))
    run.log('d05', out['d05'])
    run.finish(True)


if __name__ == '__main__':
    main()
