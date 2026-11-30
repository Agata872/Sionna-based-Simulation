"""M3-S3：M3-03 汇总（只读 M3-E50、M3-P1、M3-C1、M3-A50 与 M3-E1 的结果）。

口径同 M3-S1：真实达标 = 复核样本 SE ≥ T 且独立功率流峰值比 ≤ 1 + 1e-6；达标率按布局等权 bootstrap（2,000 次，种子 0），另报合并比例；
配对节省只在两者都实际达标的状态上计，先布局内平均再 bootstrap；全样本分母为 600 个主档状态（ZF 不可行记失败）。
"""

import argparse
import itertools
import json

import numpy as np

import common3 as cm
from summ3 import boot, ok_true


def strat_stats(R, split, n_total):
    names = sorted({k for r in R for k in r[split]['strategies']})
    out = {}
    for st in names:
        tru, byts, pw, sem, fb = {}, [], 0, 0, 0
        for r in R:
            s = r[split]['strategies'][st]
            tru.setdefault(r['layout'], []).append(float(ok_true(s)))
            byts.append(s['blind']['bytes_full'])
            pw += int(not s['blind']['power_ok'])
            sem += int(s['blind']['power_ok'] and not s['blind']['attain_true'])
            fb += int(s.get('fallback', False))
        flat = [v for x in tru.values() for v in x]
        out[st] = dict(true_attain=boot(tru), pooled=float(np.mean(flat)), all_states=float(np.sum(flat) / n_total),
                       bytes_mean=float(np.mean(byts)), power_violations=pw, se_miss=sem, fallback=fb,
                       max_parse_bit_diff=float(max(r[split]['strategies'][st]['blind']['parse_bit_diff'] for r in R)),
                       max_full_minus_fast=float(max(abs(r[split]['strategies'][st]['blind']['bytes_full'] -
                                                         r[split]['strategies'][st]['blind']['bytes_fast']) for r in R)))
    return out


def pair(R, split, a, b, key=lambda s: s['blind']['bytes_full']):
    sav, diff, nb, n = {}, {}, 0, 0
    for r in R:
        sa, sb = r[split]['strategies'].get(a), r[split]['strategies'].get(b)
        if sa is None or sb is None:
            continue
        n += 1
        diff.setdefault(r['layout'], []).append(float(ok_true(sa)) - float(ok_true(sb)))
        if ok_true(sa) and ok_true(sb):
            nb += 1
            sav.setdefault(r['layout'], []).append((key(sb) - key(sa)) / key(sb))
    return dict(saving=boot(sav), attain_diff=boot(diff), n_both=nb, n=n, intersection=nb / n if n else None)


def runs_of(qmap):
    return [len(list(g)) for _, g in itertools.groupby(map(str, qmap))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test50', default='m3_test50_20261129')
    ap.add_argument('--pilot', default='m3_pilot_20261129')
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    run = cm.Run('m3_summary50', vars(a), tag=a.tag)
    R = json.loads((cm.RESULTS_DIR / a.test50 / 'rows.json').read_text())['rows']
    act = {(s['d'], s['noise']): s for s in json.loads((cm.RESULTS_DIR / 'm3_act50_20261129' / 'act50.json').read_text())['states']}
    n_total = 600
    res = dict(n_states=len(R), n_total=n_total, n_infeasible=sum(1 for s in act.values() if s['category'] == 'infeasible'))
    for split in ('7-1', '7-2x'):
        S = dict(strategies=strat_stats(R, split, n_total))
        S['pairs'] = {f'{x}_vs_{y}': pair(R, split, x, y) for x, y in
                      [('per_prb', 'uniform_opt'), ('per_prb', 'static_bfp9'), ('uniform_opt', 'static_bfp9')] +
                      ([('per_prb', 'mod_bfp9'), ('uniform_opt', 'mod_bfp9'), ('mod_bfp9', 'static_bfp9')] if split == '7-2x' else [])}
        S['by_noise'] = {n: dict(per_vs_uni=pair([r for r in R if r['noise'] == n], split, 'per_prb', 'uniform_opt'),
                                 per_vs_bfp9=pair([r for r in R if r['noise'] == n], split, 'per_prb', 'static_bfp9'))
                         for n in (-90, -70, -50)}
        # 搜索统计：超时与“无可行初始解”按全部状态计（含回退状态）；界差只在下界与已验证上界都存在时计，
        # 下界的适用域是候选打分域，上界是精算域内的已验证解，两者不在同一域（见报告）
        allp = [r[split]['strategies']['per_prb'] for r in R]
        allu = [r[split]['strategies']['uniform_opt'] for r in R]
        infos = [x['info'] for x in allp]
        gaps = [x['gap'] for x in infos if x.get('gap') is not None]
        S['search'] = dict(n_states=len(R), uniform_none=int(sum(1 for x in allu if x.get('fallback'))),
                           per_prb_fallback=int(sum(1 for x in allp if x.get('fallback'))),
                           timeouts=int(sum(1 for x in infos if x.get('timeout'))), n_gap=len(gaps),
                           gap_mean=float(np.mean(gaps)), gap_p50=float(np.percentile(gaps, 50)),
                           gap_p95=float(np.percentile(gaps, 95)), gap_max=float(np.max(gaps)),
                           from_uniform=float(np.mean([bool(x.get('from_uniform')) for x in infos])),
                           n_exact_mean=float(np.mean([x['n_exact'] for x in infos])),
                           n_rejected_total=int(sum(x['n_rejected'] for x in infos)),
                           n_pool_mean=float(np.mean([x['n_pool'] for x in infos])),
                           t_total_p50=float(np.percentile([x['t_total'] for x in infos], 50)),
                           t_total_p95=float(np.percentile([x['t_total'] for x in infos], 95)),
                           lb_above_true_opt_possible='下界只在候选打分域有效；若精算域的最优落在候选域之外，下界不对其成立（M3-C1 在 4 PRB 未见此类最优）')
        tim = {}
        for k in R[0][split]['timing']:
            v = [r[split]['timing'][k] * 1e3 for r in R if k in r[split]['timing']]
            tim[k] = dict(p50_ms=float(np.percentile(v, 50)), p95_ms=float(np.percentile(v, 95)))
        S['timing'] = tim
        # 转折：格式变化数、未压缩余量、eAxC 数
        tp = {}
        for r in R:
            sp_, su = r[split]['strategies']['per_prb'], r[split]['strategies']['uniform_opt']
            if not (ok_true(sp_) and ok_true(su)):
                continue
            s_ = (su['blind']['bytes_full'] - sp_['blind']['bytes_full']) / su['blind']['bytes_full']
            nch = len(runs_of(sp_['qmap'])) - 1
            mg = r[split]['ideal_se'] / r['T'] - 1
            mb = '<2%' if mg < 0.02 else ('2–5%' if mg < 0.05 else ('5–10%' if mg < 0.10 else '≥10%'))
            cb = '0' if nch == 0 else ('1–3' if nch <= 3 else ('4–10' if nch <= 10 else '>10'))
            ne = r[split]['n_eaxc']
            eb = (('≤8' if ne <= 8 else ('9–12' if ne <= 12 else '>12')) if split == '7-1' else str(ne))
            for k_ in (f'margin {mb}', f'changes {cb}', f'neaxc {eb}'):
                tp.setdefault(k_, []).append(s_)
        S['turning'] = {k: dict(n=len(v), mean=float(np.mean(v)), share_positive=float(np.mean(np.array(v) > 0))) for k, v in sorted(tp.items())}
        # 保持率
        ret = {}
        for st in S['strategies']:
            v = [r[split]['strategies'][st]['blind']['se_true'] / act[(r['layout'], r['noise'])]['ref_d05_true'] for r in R]
            ret[st] = dict(mean=float(np.mean(v)), p5=float(np.percentile(v, 5)), share_ge_098=float(np.mean(np.array(v) >= 0.98 - 1e-12)))
        S['retention'] = ret
        if split == '7-2x':
            a6 = {}
            for name in ('uniform_opt', 'per_prb'):
                for pname in ('P0', 'SE6'):
                    sv, n_ = {}, 0
                    fr0 = fr1 = sh0 = sh1 = 0
                    for r in R:
                        s_ = r[split]['strategies'][name]
                        if 'a6' not in s_ or not ok_true(s_):
                            continue
                        x = s_['a6'][pname]
                        n_ += 1
                        sv.setdefault(r['layout'], []).append((x['plain']['bytes'] - x['selective']['bytes']) / x['plain']['bytes'])
                        fr0 += x['plain']['n_frames']
                        fr1 += x['selective']['n_frames']
                        sh0 += x['plain']['n_short']
                        sh1 += x['selective']['n_short']
                    a6[f'{name}|{pname}'] = dict(saving=boot(sv), n=n_, frames_plain=fr0, frames_sel=fr1, short_plain=sh0, short_sel=sh1)
            S['a6_50prb'] = a6
            # 共同比较集：逐 PRB 实际达标且两个 profile 的两臂都已计费的状态；P0 与 SE 6 在同一集合上判 2% 线
            com = [r for r in R if ok_true(r[split]['strategies']['per_prb']) and 'a6' in r[split]['strategies']['per_prb']]
            judge = {}
            for pname in ('P0', 'SE6'):
                sv = {}
                for r in com:
                    x = r[split]['strategies']['per_prb']['a6'][pname]
                    sv.setdefault(r['layout'], []).append((x['plain']['bytes'] - x['selective']['bytes']) / x['plain']['bytes'])
                b_ = boot(sv)
                judge[pname] = dict(saving=b_, n=len(com), pass_2pct=bool(b_['mean'] is not None and b_['mean'] >= 0.02 and b_['lo'] > 0))
            S['a6_50prb_judgement'] = judge
            chk = sum(1 for r in R for name in ('uniform_opt', 'per_prb') if 'a6' in r[split]['strategies'][name]
                      and r[split]['strategies'][name]['a6']['P0']['plain']['bytes'] != r[split]['strategies'][name]['blind']['bytes_full'])
            S['a6_plain_vs_full_mismatch'] = chk
        res[split] = S
    # 4 PRB 配对带宽对照（同一布局与噪声；激活各自按同一算法生成）
    R4 = {(r['layout'], r['noise']): r for r in json.loads((cm.RESULTS_DIR / 'm3_test_20261129' / 'rows.json').read_text())['rows']}
    bw = {}
    for split in ('7-1', '7-2x'):
        d_, s4, s50 = {}, {}, {}
        for r in R:
            r4 = R4.get((r['layout'], r['noise']))
            if r4 is None:
                continue
            p50, u50 = r[split]['strategies']['per_prb'], r[split]['strategies']['uniform_opt']
            p4, u4 = r4[split]['strategies']['per_prb'], r4[split]['strategies']['uniform_opt']
            if not all(ok_true(x) for x in (p50, u50, p4, u4)):
                continue
            a50 = (u50['blind']['bytes_full'] - p50['blind']['bytes_full']) / u50['blind']['bytes_full']
            a4 = (u4['blind']['bytes_full'] - p4['blind']['bytes_full']) / u4['blind']['bytes_full']
            d_.setdefault(r['layout'], []).append(a50 - a4)
            s4.setdefault(r['layout'], []).append(a4)
            s50.setdefault(r['layout'], []).append(a50)
        bw[split] = dict(saving4=boot(s4), saving50=boot(s50), diff_50_minus_4=boot(d_), n=sum(len(v) for v in d_.values()))
    res['bandwidth_pair'] = bw
    # A.6 在 4 PRB
    try:
        b4 = json.loads((cm.RESULTS_DIR / a.pilot / 'bytes4.json').read_text())
        wave = json.loads((cm.RESULTS_DIR / a.pilot / 'wave.json').read_text())
        a64 = {}
        for name in ('uniform_opt', 'per_prb'):
            for pname in ('P0', 'SE6'):
                sv = {}
                for x in b4:
                    if name in x:
                        y = x[name][pname]
                        sv.setdefault(x['layout'], []).append((y['plain'] - y['selective']) / y['plain'])
                a64[f'{name}|{pname}'] = dict(saving=boot(sv), n=sum(len(v) for v in sv.values()))
        res['a6_4prb'] = a64
        com4 = [x for x in b4 if 'per_prb' in x]
        j4 = {}
        for pname in ('P0', 'SE6'):
            sv = {}
            for x in com4:
                y = x['per_prb'][pname]
                sv.setdefault(x['layout'], []).append((y['plain'] - y['selective']) / y['plain'])
            b_ = boot(sv)
            j4[pname] = dict(saving=b_, n=len(com4), pass_2pct=bool(b_['mean'] is not None and b_['mean'] >= 0.02 and b_['lo'] > 0))
        res['a6_4prb_judgement'] = j4
        wv = {}
        for pname in ('P0', 'SE6'):
            ws = [w['profiles'][pname] for w in wave]
            wv[pname] = dict(n=len(ws), ok=sum(x['ok'] for x in ws), n_re=sum(x['n_re'] for x in ws),
                             max_diff_vs_ref=max(max(x['max_diff_vs_ref'].values()) for x in ws),
                             max_between=max(x['max_diff_between_arms'] for x in ws),
                             by_B={B: dict(n=sum(1 for w in wave if w['B'] == B),
                                           delta_items={k: float(np.mean([w['profiles'][pname]['item_delta_bytes'].get(k, 0)
                                                                          for w in wave if w['B'] == B]))
                                                        for k in sorted({k for w in wave if w['B'] == B
                                                                         for k in w['profiles'][pname]['item_delta_bytes']})},
                                           frames=[(w['profiles'][pname]['frames']['plain'], w['profiles'][pname]['frames']['selective'])
                                                   for w in wave if w['B'] == B])
                                   for B in sorted({w['B'] for w in wave})})
        res['wave'] = wv
    except FileNotFoundError:
        res['a6_4prb'] = None
    # 4 PRB 四臂分解（主激活 / 裕度激活 × 每状态一组 / 逐 PRB；M3-E1 与 M3-E2，四臂都实际达标的状态，以 U0 归一）
    Rm = {(r['layout'], r['noise']): r for r in json.loads((cm.RESULTS_DIR / 'm3_test_20261129_margin' / 'rows.json').read_text())['rows']}
    four = {}
    for split in ('7-1', '7-2x'):
        acc = {k: {} for k in ('act_only', 'per_main', 'per_margin', 'interaction', 'combined')}
        n_ = 0
        for key, r1 in Rm.items():
            r0 = R4.get(key)
            if r0 is None:
                continue
            U0, P0_ = r0[split]['strategies']['uniform_opt'], r0[split]['strategies']['per_prb']
            U1, P1 = r1[split]['strategies']['uniform_opt'], r1[split]['strategies']['per_prb']
            if not all(ok_true(x) for x in (U0, P0_, U1, P1)):
                continue
            n_ += 1
            u0, p0, u1, p1 = (x['blind']['bytes_full'] for x in (U0, P0_, U1, P1))
            d = key[0]
            acc['act_only'].setdefault(d, []).append((u0 - u1) / u0)
            acc['per_main'].setdefault(d, []).append((u0 - p0) / u0)
            acc['per_margin'].setdefault(d, []).append((u1 - p1) / u0)
            acc['interaction'].setdefault(d, []).append(((u1 - p1) - (u0 - p0)) / u0)
            acc['combined'].setdefault(d, []).append((u0 - p1) / u0)
        four[split] = dict(n=n_, n_layouts=len(acc['act_only']), **{k: boot(v) for k, v in acc.items()})
    res['four_arm_4prb'] = four
    # 族粒度诊断（M3-D50）：扩展族统一最优与 IQ71 统一、IQ71 逐 PRB 的配对（7-1，两者都实际达标的状态）
    try:
        G = {(x['layout'], x['noise']): x for x in json.loads((cm.RESULTS_DIR / 'm3_gran50_20261129' / 'gran50_rows.json').read_text())}
        gr = {}
        for lab, fn in (('uniform_ext_vs_uniform', lambda r, g: (r['7-1']['strategies']['uniform_opt'], g['uniform_ext'])),
                        ('per_prb_vs_uniform_ext', lambda r, g: (g['uniform_ext'], r['7-1']['strategies']['per_prb']))):
            sv, diff, n_, nb = {}, {}, 0, 0
            for r in R:
                g = G.get((r['layout'], r['noise']))
                if g is None or 'uniform_ext' not in g:
                    continue
                base, new_ = fn(r, g)
                n_ += 1
                diff.setdefault(r['layout'], []).append(float(ok_true(new_)) - float(ok_true(base)))
                if ok_true(base) and ok_true(new_):
                    nb += 1
                    sv.setdefault(r['layout'], []).append((base['blind']['bytes_full'] - new_['blind']['bytes_full']) / base['blind']['bytes_full'])
            gr[lab] = dict(saving=boot(sv), attain_diff=boot(diff), n=n_, n_both=nb)
        ue = [g['uniform_ext'] for g in G.values() if 'uniform_ext' in g]
        gr['uniform_ext_attain'] = dict(pooled=float(np.mean([ok_true(x) for x in ue])), n=len(ue),
                                        cfg_counts={k: sum(1 for x in ue if str(x['cfg']) == k) for k in sorted({str(x['cfg']) for x in ue})})
        res['granularity_7_1'] = gr
    except FileNotFoundError:
        res['granularity_7_1'] = None
    # 族粒度诊断续（M3-D50b）：同一扩展族上逐 PRB 对统一（7-1）
    try:
        Gp = json.loads((cm.RESULTS_DIR / 'm3_gran50per_20261129' / 'gran50per_rows.json').read_text())
        sv, diff, n_, nb, fu = {}, {}, 0, 0, 0
        for g in Gp:
            if 'uniform_ext' not in g or 'per_prb_ext' not in g:
                continue
            u, p_ = g['uniform_ext'], g['per_prb_ext']
            n_ += 1
            fu += int(bool(g['info'].get('from_uniform')))
            diff.setdefault(g['layout'], []).append(float(ok_true(p_)) - float(ok_true(u)))
            if ok_true(u) and ok_true(p_):
                nb += 1
                sv.setdefault(g['layout'], []).append((u['blind']['bytes_full'] - p_['blind']['bytes_full']) / u['blind']['bytes_full'])
        res['granularity_7_1_per'] = dict(saving=boot(sv), attain_diff=boot(diff), n=n_, n_both=nb, from_uniform=fu / n_ if n_ else None,
                                          per_attain=float(np.mean([ok_true(g['per_prb_ext']) for g in Gp if 'per_prb_ext' in g])),
                                          uni_attain=float(np.mean([ok_true(g['uniform_ext']) for g in Gp if 'uniform_ext' in g])),
                                          gap_mean=float(np.mean([g['info']['gap'] for g in Gp if g['info'].get('gap') is not None])),
                                          timeouts=int(sum(bool(g['info'].get('timeout')) for g in Gp)))
    except FileNotFoundError:
        res['granularity_7_1_per'] = None
    try:
        res['timing_e2e'] = json.loads((cm.RESULTS_DIR / 'm3_time50_20261129' / 'time50_summary.json').read_text())
    except FileNotFoundError:
        res['timing_e2e'] = None
    run.save_json('summary50.json', res)
    run.log('完成', json.dumps({sp: {k: res[sp]['pairs'][k]['saving'] for k in res[sp]['pairs']} for sp in ('7-1', '7-2x')})[:2000])
    run.finish(True)


if __name__ == '__main__':
    main()
