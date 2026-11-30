"""M4-S2：50 PRB 汇总（只读 M4-E2/M4-T2/M4-C2/M4-A2/M4-P2）。

口径同 M4-01（summ4）：达标分母为固定 ZF 理想完整域可行的状态（库漏解计失败）；布局内先按噪声平均，再布局 bootstrap（2,000 次，种子 0）。
另报（任务书 M4-02）：J_Δ 对 J0、J_Δ/J∞ 对 N、N 对 S0；天线-PRB 与 RU-PRG 变化，相对 S0 的“同 RU 内增端口”与“新增 RU”；
IQ 字节与权值字节；7-2x 全调制 IQ 解的 A.6 附加账单；逐项时延；校准置信风险。
"""

import argparse
import json
import math
from collections import defaultdict

import numpy as np

import common4 as cm
import summ4 as SM
import score4 as S
import w50 as W

B50 = 50


def sol_id(s):
    return f"{s['i']},{s['j']},{s['f']}"


def arm_rec(row, k, split, arm):
    x = row['res'][k][split]
    s = x['arms'].get(arm)
    out = dict(found=s is not None, split=split)
    if s is not None:
        ev = x['evals'][sol_id(s)]
        bl = ev['blind']
        out.update(bill=s['bill'], n=s['n'], ru=s['ru_prg'], a=s['i'], f=s['f'], cfg=S.FAM[split][s['f']], keys=s['keys'],
                   se_sel=s['se_sel'], se_chk=bl['se_est'], attain=bool(bl['attain_true']), power=bl['power_max_ratio'],
                   power_ok=bl['power_ok'], bill_diff=bl['bill_diff_full'], fast_diff=bl['bill_diff_fast'], parse=bl['parse_bit_diff'],
                   direct_ok=bool(ev['direct']['c_equal'] and ev['direct']['ok_equal']), direct_se=ev['direct']['se_diff'],
                   comp=ev.get('comp'), a6=ev.get('a6'), sources=s['sources'])
    else:
        fb = x['fb'].get(arm)
        out['fb_attain'] = bool(fb is not None and x['evals'][sol_id(fb)]['blind']['attain_true'])
    out['attain'] = bool(out.get('attain', False))
    return out


def outer_rec(row, k, arm):
    per = {sp: row['res'][k][sp]['arms'].get(arm) for sp in S.SPLITS}
    import arms4 as A4
    o = A4.outer(per)
    if o is None:
        recs = [arm_rec(row, k, sp, arm) for sp in S.SPLITS]
        return dict(found=False, attain=False, fb_attain=any(r.get('fb_attain', False) for r in recs))
    return arm_rec(row, k, o[0], arm)


def collect(rows, k, delta):
    out = {v: defaultdict(list) for v in S.SPLITS + ('outer',)}
    for r in rows:
        if r['coverage'] == 'full_infeasible':
            continue
        for arm in W.ARMS:
            if r['coverage'] != 'ok':
                for v in S.SPLITS + ('outer',):
                    out[v][arm].append((r['d'], r['noise'], dict(found=False, attain=False, fb_attain=False, lib_miss=True,
                                                                 T=r['T'], n0=None)))
                continue
            for sp in S.SPLITS:
                rec = arm_rec(r, k, sp, arm)
                rec.update(n0=r['n0'], T=r['T'], a0=r['a0'], acts=r['acts'])
                if rec['found']:
                    rec['delta_f'] = SM.delta_f(delta, sp, rec['f'])
                out[sp][arm].append((r['d'], r['noise'], rec))
            rec = outer_rec(r, k, arm)
            rec.update(n0=r['n0'], T=r['T'], a0=r['a0'], acts=r['acts'])
            if rec['found']:
                rec['delta_f'] = SM.delta_f(delta, rec['split'], rec['f'])
            out['outer'][arm].append((r['d'], r['noise'], rec))
    return out


def arm_table(view):
    tab = {}
    for arm, items in view.items():
        f_ = [r for _, _, r in items if r['found']]
        tab[arm] = dict(
            n_states=len(items), n_found=len(f_), n_attain=sum(r['attain'] for _, _, r in items),
            n_found_not_attain=sum(r['found'] and not r['attain'] for _, _, r in items),
            n_lib_miss=sum(1 for _, _, r in items if r.get('lib_miss')),
            attain=SM.boot(SM.by_layout(items, lambda r: float(r['attain']))),
            attain_with_fallback=SM.boot(SM.by_layout(items, lambda r: float(r['attain'] or r.get('fb_attain', False)))),
            bill_mean=float(np.mean([r['bill'] for r in f_])) if f_ else None,
            extra_ant_per_prb_mean=float(np.mean([(r['n'] - r['n0']) / B50 for r in f_])) if f_ else None,
            frac_extra_ant=float(np.mean([r['n'] > r['n0'] for r in f_])) if f_ else None,
            ru_prg_mean=float(np.mean([r['ru'] for r in f_])) if f_ else None,
            power_violations=sum(1 for r in f_ if not r['power_ok']),
            max_power_ratio=max([r['power'] for r in f_], default=None),
            bill_diff_nonzero=sum(1 for r in f_ if r['bill_diff'] != 0 or r['fast_diff'] != 0),
            parse_nonzero=sum(1 for r in f_ if r['parse'] != 0),
            direct_mismatch=sum(1 for r in f_ if not r['direct_ok']),
            direct_se_max=max([r['direct_se'] for r in f_], default=None),
            se_gap_q99=float(np.quantile([(r['se_sel'] - r['se_chk']) / r['T'] for r in f_], 0.99)) if f_ else None,
            se_gap_exceed_margin=int(sum(1 for r in f_ if (r['se_sel'] - r['se_chk']) / r['T'] > r['delta_f'])),
            cfg_counts=SM._counts([str(r['cfg']) for r in f_]),
            source_counts=SM._counts(['+'.join(r['sources']) for r in f_]))
    return tab


def ports_vs(view, arm, ref='S0'):
    """相对 ref 的激活差：每个状态在各 PRG 上新增 RU 的数目、在两者都活跃的 RU 内增加/减少的端口数（天线-PRB 计，×2）。"""
    a = {(l, n): r for l, n, r in view[ref]}
    b = {(l, n): r for l, n, r in view[arm]}
    res = defaultdict(list)
    for key, ra in a.items():
        rb = b[key]
        if not (ra['found'] and rb['found']):
            continue
        new_ru = lost_ru = add_p = rem_p = 0
        for ka, kb in zip(ra['keys'], rb['keys']):
            for r in range(4):
                na, nb_ = (ka >> (4 * r)) & 0xF, (kb >> (4 * r)) & 0xF
                ca, cb = bin(na).count('1'), bin(nb_).count('1')
                if na == 0 and nb_ != 0:
                    new_ru += 1
                elif na != 0 and nb_ == 0:
                    lost_ru += 1
                elif na != 0 and nb_ != 0:
                    add_p += max(0, cb - ca)
                    rem_p += max(0, ca - cb)
        res['new_ru_prg'].append(new_ru)
        res['lost_ru_prg'].append(lost_ru)
        res['ports_added_same_ru'].append(add_p * 2)
        res['ports_removed_same_ru'].append(rem_p * 2)
        res['d_n'].append(rb['n'] - ra['n'])
        res['d_ru'].append(rb['ru'] - ra['ru'])
        res['changed'].append(int(ra['keys'] != rb['keys']))
        res['ge1_ant'].append(int(abs(rb['n'] - ra['n']) >= 2))
    return {k: dict(mean=float(np.mean(v)), frac_pos=float(np.mean(np.array(v) > 0)), n=len(v)) for k, v in res.items()}


def attribution72(view, arm, ref):
    """7-2x 账单差的来源（两臂都达标的状态）：活跃 RU-PRG 减少、同 RU 图样下只换权值格式、其他；IQ 与权值字节差。"""
    a = {(l, n): r for l, n, r in view[ref]}
    b = {(l, n): r for l, n, r in view[arm]}
    cls = defaultdict(lambda: dict(n=0, saved=0.0))
    d_iq, d_w, d_tot = [], [], []
    for key, ra in a.items():
        rb = b[key]
        if not (ra['attain'] and rb['attain']):
            continue
        pat = lambda keys: tuple(tuple(int(((k >> (4 * r)) & 0xF) != 0) for r in range(4)) for k in keys)
        if rb['ru'] < ra['ru']:
            c = 'fewer_ru_prg'
        elif pat(ra['keys']) == pat(rb['keys']) and ra['keys'] != rb['keys']:
            c = 'same_ru_more_or_other_ports'
        elif pat(ra['keys']) == pat(rb['keys']):
            c = 'same_activation'
        else:
            c = 'other_ru_change'
        cls[c]['n'] += 1
        cls[c]['saved'] += ra['bill'] - rb['bill']
        if ra.get('comp') and rb.get('comp'):
            d_iq.append(ra['comp']['iq_payload'] - rb['comp']['iq_payload'])
            d_w.append(ra['comp']['weights'] - rb['comp']['weights'])
            d_tot.append(ra['bill'] - rb['bill'])
        if c == 'same_ru_more_or_other_ports':
            cls[c].setdefault('w_cheaper', 0)
            cls[c]['w_cheaper'] += int(S.FAM['7-2x'][rb['f']][1] != S.FAM['7-2x'][ra['f']][1])
    tot = sum(v['saved'] for v in cls.values())
    return dict(classes={k: dict(v, share=(v['saved'] / tot if tot else None)) for k, v in cls.items()},
                mean_saved_bytes=float(np.mean(d_tot)) if d_tot else None, mean_iq_saved=float(np.mean(d_iq)) if d_iq else None,
                mean_weight_saved=float(np.mean(d_w)) if d_w else None)


def a6_table(view, arms=('S0', 'N', 'S1', 'J1', 'Jinf')):
    out = {}
    for arm in arms:
        v = [(r['a6']['plain']['bytes'] - r['a6']['selective']['bytes']) / r['a6']['plain']['bytes']
             for _, _, r in view[arm] if r['found'] and r['attain'] and r.get('a6')]
        out[arm] = dict(n=len(v), mean=float(np.mean(v)) if v else None)
    return out


def timing_summary(trows):
    out = {}
    ok = [r for r in trows if r['coverage'] == 'ok']
    for view in S.SPLITS + ('outer',):
        res = {}
        for name in ('S1', 'J1', 'ref'):
            if view == 'outer':
                e = [r['t_input'] + sum(r['res'][sp][name]['e2e'] - r['t_input'] for sp in S.SPLITS) for r in ok]
                ne = [sum(r['res'][sp][name]['n_local'] for sp in S.SPLITS) for r in ok]
            else:
                e = [r['res'][view][name]['e2e'] for r in ok]
                ne = [r['res'][view][name]['n_local'] for r in ok]
            res[name] = dict(p50=float(np.percentile(e, 50)), p95=float(np.percentile(e, 95)), mean=float(np.mean(e)),
                             n_local_mean=float(np.mean(ne)), n_local_p95=float(np.percentile(ne, 95)))
        res['ratio_p95_J1_over_S1'] = res['J1']['p95'] / res['S1']['p95']
        res['ratio_p95_ref_over_S1'] = res['ref']['p95'] / res['S1']['p95']
        if view != 'outer':
            res['ops_p50'] = {op: float(np.percentile([r['res'][view][nm][op] for r in ok], 50))
                              for nm in ('S1',) for op in ('t_grid', 't_solve', 't_out')}
            res['t_bills_p50'] = float(np.percentile([r['res'][view]['t_bills'] for r in ok], 50))
            res['t_bills_p95'] = float(np.percentile([r['res'][view]['t_bills'] for r in ok], 95))
            res['solve_p95'] = {nm: float(np.percentile([r['res'][view][nm]['t_solve'] for r in ok], 95)) for nm in ('S1', 'J1', 'ref')}
            res['match_J1'] = sum(r['res'][view]['match_J1'] for r in ok)
            res['match_S1'] = sum(r['res'][view]['match_S1'] for r in ok)
        res['n'] = len(ok)
        res['t_input_p50'] = float(np.percentile([r['t_input'] for r in ok], 50))
        out[view] = res
    return out


def margin_issue(rows, k, delta):
    out = {}
    for sp in S.SPLITS:
        d = delta[sp]
        dmin = min(d) if isinstance(d, list) else d
        n = fail = slack = both = 0
        for r in rows:
            if r['coverage'] != 'ok':
                continue
            n += 1
            sl = r['a0_rid'] / r['T'] - 1 < dmin
            fl = r['res'][k][sp]['arms']['S0'] is None
            fail += fl
            slack += sl
            both += fl and sl
        out[sp] = dict(n_states=n, S0_fail=fail, a0_slack_below_min_delta=slack, both=both)
    return out


def library_stats(rows):
    ok = [r for r in rows if r['coverage'] == 'ok']
    srcs = defaultdict(int)
    for r in ok:
        for a in r['acts']:
            for s in a['sources']:
                srcs[s] += 1
    minru_slack = [a['rid'] / r['T'] - 1 for r in ok for a in r['acts'] if any(s.startswith('minru') for s in a['sources'])]
    return dict(n_acts_mean=float(np.mean([len(r['acts']) for r in ok])), n_acts_min=min(len(r['acts']) for r in ok),
                n_acts_max=max(len(r['acts']) for r in ok), sources=dict(srcs),
                minru_ideal_slack_q50=float(np.quantile(minru_slack, 0.5)), minru_ideal_slack_q90=float(np.quantile(minru_slack, 0.9)),
                a0_slack_q50=float(np.quantile([r['a0_rid'] / r['T'] - 1 for r in ok], 0.5)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test', default='m4w_test_20261130')
    ap.add_argument('--timing', default='m4w_timing_20261130')
    ap.add_argument('--cal', default='m4w_cal_20261130')
    ap.add_argument('--accept', default='m4w_accept_20261130')
    ap.add_argument('--pilot', default='m4w_pilot_20261130')
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    run = cm.Run('m4w_summary', vars(a), tag=a.tag)
    T = json.loads((cm.RESULTS_DIR / a.test / 'rows.json').read_text())
    rows, k = T['rows'], f"k{T['k']}"
    view = collect(rows, k, T['delta'])
    cov = defaultdict(int)
    for r in rows:
        cov[r['coverage']] += 1
    cal = json.loads((cm.RESULTS_DIR / a.cal / 'cal50w.json').read_text())
    summ = dict(n_states=len(rows), coverage=dict(cov), n_denominator=sum(1 for r in rows if r['coverage'] != 'full_infeasible'),
                k=T['k'], delta=T['delta'], n_layouts=len({r['d'] for r in rows}), cal=dict(
                    k=cal['k'], power_ok=cal['power_ok'], violations=cal['violations'], delta_group=cal['delta_group'],
                    delta_overall=cal['delta_overall'], stats=cal['stats'], coverage=cal['coverage']),
                library=library_stats(rows), margin_issue=margin_issue(rows, k, T['delta']))
    for v in S.SPLITS + ('outer',):
        vw = view[v]
        D = [W.dname(x) for x in W.DELTAS]
        summ[v] = dict(
            arms=arm_table(vw),
            H3={d: SM.paired(vw, f'J{d}', f'S{d}') for d in D},
            H3_found={d: SM.paired(vw, f'J{d}', f'S{d}', cond='found') for d in D},
            cohort={d: SM.cohort(vw, f'S{d}', f'J{d}') for d in D},
            relax_J={d: SM.paired(vw, f'J{d}', 'J0') for d in D},
            J_vs_N={d: SM.paired(vw, f'J{d}', 'N') for d in D},
            N_vs_S0=SM.paired(vw, 'N', 'S0'), tie_gain=SM.paired(vw, 'S0tie', 'S0'),
            joint_n0_vs_S0tie=SM.paired(vw, 'J0', 'S0tie'), S1_vs_S0=SM.paired(vw, 'S1', 'S0'), S1_vs_N=SM.paired(vw, 'S1', 'N'),
            J_vs_S0={d: SM.paired(vw, f'J{d}', 'S0') for d in D},
            decomposition=SM.decomposition(vw),
            ports={arm: ports_vs(vw, arm) for arm in ('S0tie', 'N', 'S1', 'J0', 'J1', 'J2', 'Jinf')},
            composition=SM.comp_table(vw, arms=('S0', 'S0tie', 'N', 'S1', 'J0', 'J1', 'Jinf')))
        if v == '7-2x':
            summ[v]['attribution'] = {f'{x}_vs_{y}': attribution72(vw, x, y) for x, y in
                                      (('J1', 'S1'), ('J1', 'S0'), ('Jinf', 'N'), ('J1', 'N'), ('N', 'S0'), ('J1', 'J0'))}
            summ[v]['a6'] = a6_table(vw)
    summ['online_match'] = {sp: dict(all=sum(all(r['res'][k][sp]['online_match'].values()) for r in rows if r['coverage'] == 'ok'),
                                     n=sum(1 for r in rows if r['coverage'] == 'ok')) for sp in S.SPLITS}
    summ['relations_bad'] = {sp: sum(1 for r in rows if r['coverage'] == 'ok' and r['res'][k][sp]['rel']) for sp in S.SPLITS}
    summ['n_local'] = {sp: float(np.mean([r['res'][k][sp]['n_local'] for r in rows if r['coverage'] == 'ok'])) for sp in S.SPLITS}
    summ['seconds'] = dict(mean=float(np.mean([r['seconds'] for r in rows])), wall=T.get('wall_s'))
    for nm, path, fn in (('timing', a.timing, 'rows.json'), ('accept', a.accept, 'accept_summary.json'),
                         ('pilot', a.pilot, 'estimate.json')):
        try:
            obj = json.loads((cm.RESULTS_DIR / path / fn).read_text())
            summ[nm] = timing_summary(obj['rows']) if nm == 'timing' else obj
        except FileNotFoundError:
            summ[nm] = None
    per_state = []
    for v in S.SPLITS + ('outer',):
        for arm in W.ARMS:
            for lay, nz, r in view[v][arm]:
                per_state.append(dict(view=v, arm=arm, d=lay, noise=nz, **{kk: vv for kk, vv in r.items()
                                                                          if kk not in ('comp', 'acts', 'a6')}))
    run.save_json('summary.json', summ)
    run.save_json('per_state.json', per_state)
    run.log('完成', json.dumps({v: {d: summ[v]['H3'][d]['mean'] for d in summ[v]['H3']} for v in S.SPLITS + ('outer',)}))
    run.finish(True)


if __name__ == '__main__':
    main()
