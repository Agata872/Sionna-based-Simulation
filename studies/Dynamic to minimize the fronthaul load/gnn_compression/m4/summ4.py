"""M4-S1 汇总（只读 M4-E1/M4-T1/M4-C1/M4-A1/M4-P1 的结果）。

统计口径（experiments.md M4-01 冻结口径）：
- 分析集（交叉审查补充，plan §7.2）：ZF 理想完整域可行的测试状态；候选库内理想不可行（library_infeasible）的状态计为各臂失败；
  臂失败计为未达标（回退另列）。
- 布局聚类：每个布局先在所含状态上平均，再对布局 bootstrap（2,000 次，种子 0），给 95% 百分位区间。
- H3：(S_Δ − J_Δ)/S_Δ，在 S_Δ、J_Δ 都盲测达标的交集上；主 Δ = 1。
- 差额分解：在 S0、S0tie、J0、J1 都达标的交集上，以 S0 为同一分母。
"""

import argparse
import json
import math
from collections import defaultdict

import numpy as np

import common4 as cm
import arms4 as A
import score4 as S

MAIN = ('S0', 'S0tie', 'N', 'S1', 'J0', 'J1')


def boot(vals_by_layout, n=2000, seed=0):
    """vals_by_layout：{布局: [状态值…]}（空列表的布局不计）→ (均值, 下界, 上界, 布局数, 状态数)。"""
    lays = [k for k, v in vals_by_layout.items() if len(v)]
    if not lays:
        return dict(mean=None, lo=None, hi=None, n_layouts=0, n_states=0)
    m = np.array([np.mean(vals_by_layout[k]) for k in lays])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(m), size=(n, len(m)))
    bs = m[idx].mean(1)
    return dict(mean=float(m.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                n_layouts=len(lays), n_states=int(sum(len(vals_by_layout[k]) for k in lays)))


def sol_id(s):
    return f"{s['i']},{s['j']},{s['f']}"


def arm_rec(row, k, split, arm):
    x = row['res'][k][split]
    s = x['arms'].get(arm)
    out = dict(found=s is not None)
    if s is not None:
        ev = x['evals'][sol_id(s)]
        bl = ev['blind']
        out.update(bill=s['bill'], n=s['n'], f=s['f'], cfg=S.FAM[split][s['f']], se_sel=s['se_sel'], se_chk=bl['se_est'],
                   se_true=bl['se_true'], attain=bool(bl['attain_true']), power=bl['power_max_ratio'], power_ok=bl['power_ok'],
                   bill_diff=bl['bill_diff_full'], fast_diff=bl['bill_diff_fast'], parse=bl['parse_bit_diff'],
                   direct_ok=bool(ev['direct']['c_equal'] and ev['direct']['ok_equal']), direct_se=ev['direct']['se_diff'],
                   comp=ev.get('comp'), split=split, keys=s['keys'])
    else:
        fb = x['fb'].get(arm)
        if fb is not None:
            ev = x['evals'][sol_id(fb)]
            out.update(fb_attain=bool(ev['blind']['attain_true']), fb_bill=fb['bill'], fb_n=fb['n'])
        else:
            out.update(fb_attain=False)
    out['attain'] = bool(out.get('attain', False))
    return out


def outer_rec(row, k, arm):
    per = {sp: row['res'][k][sp]['arms'].get(arm) for sp in S.SPLITS}
    o = A.outer(per)
    if o is None:
        recs = [arm_rec(row, k, sp, arm) for sp in S.SPLITS]
        return dict(found=False, attain=False, fb_attain=any(r.get('fb_attain', False) for r in recs))
    return arm_rec(row, k, o[0], arm)


def delta_f(delta, split, f):
    d = delta[split]
    return float(d[f]) if isinstance(d, (list, tuple)) else float(d)


def collect(rows, k, delta):
    """→ {视图: {臂: [(布局, 噪声, 记录)]}}，视图为两个切分与 outer。完整域不可行的状态不计；候选库不可行的状态计为失败。"""
    out = {v: defaultdict(list) for v in S.SPLITS + ('outer',)}
    for r in rows:
        if r['coverage'] == 'full_infeasible':
            continue
        for arm in A.ARMS:
            if r['coverage'] != 'ok':
                for v in S.SPLITS + ('outer',):
                    out[v][arm].append((r['d'], r['noise'], dict(found=False, attain=False, fb_attain=False, n0=None, T=r['T'],
                                                                 lib_miss=True)))
                continue
            for sp in S.SPLITS:
                rec = arm_rec(r, k, sp, arm)
                rec.update(n0=r['n0'], T=r['T'])
                if rec['found']:
                    rec['delta_f'] = delta_f(delta, sp, rec['f'])
                out[sp][arm].append((r['d'], r['noise'], rec))
            rec = outer_rec(r, k, arm)
            rec.update(n0=r['n0'], T=r['T'])
            if rec['found']:
                rec['delta_f'] = delta_f(delta, rec['split'], rec['f'])
            out['outer'][arm].append((r['d'], r['noise'], rec))
    return out


def by_layout(items, fn):
    d = defaultdict(list)
    for lay, nz, rec in items:
        v = fn(rec)
        d[lay]  # 保留布局
        if v is not None:
            d[lay].append(v)
    return d


def arm_table(view):
    tab = {}
    for arm, items in view.items():
        found = by_layout(items, lambda r: float(r['found']))
        att = by_layout(items, lambda r: float(r['attain']))
        att_fb = by_layout(items, lambda r: float(r['attain'] or r.get('fb_attain', False)))
        bills = [r['bill'] for _, _, r in items if r['found']]
        dn = [(r['n'] - r['n0']) / 4 for _, _, r in items if r['found']]
        tab[arm] = dict(n_states=len(items), n_found=sum(r['found'] for _, _, r in items),
                        n_attain=sum(r['attain'] for _, _, r in items),
                        n_found_not_attain=sum(r['found'] and not r['attain'] for _, _, r in items),
                        found=boot(found), attain=boot(att), attain_with_fallback=boot(att_fb),
                        bill_mean=float(np.mean(bills)) if bills else None,
                        extra_ant_per_prb_mean=float(np.mean(dn)) if dn else None,
                        extra_ant_per_prb_max=float(np.max(dn)) if dn else None,
                        frac_extra_ant=float(np.mean([x > 0 for x in dn])) if dn else None,
                        power_violations=sum(1 for _, _, r in items if r['found'] and not r['power_ok']),
                        max_power_ratio=max([r['power'] for _, _, r in items if r['found']], default=None),
                        bill_diff_nonzero=sum(1 for _, _, r in items if r['found'] and (r['bill_diff'] != 0 or r['fast_diff'] != 0)),
                        parse_nonzero=sum(1 for _, _, r in items if r['found'] and r['parse'] != 0),
                        direct_mismatch=sum(1 for _, _, r in items if r['found'] and not r['direct_ok']),
                        direct_se_max=max([r['direct_se'] for _, _, r in items if r['found']], default=None),
                        se_gap_q99=float(np.quantile([(r['se_sel'] - r['se_chk']) / r['T'] for _, _, r in items if r['found']], 0.99))
                        if bills else None,
                        se_gap_exceed_margin=int(sum(1 for _, _, r in items if r['found'] and (r['se_sel'] - r['se_chk']) / r['T'] > r['delta_f'])),
                        n_lib_miss=sum(1 for _, _, r in items if r.get('lib_miss')),
                        cfg_counts=_counts([str(r['cfg']) for _, _, r in items if r['found']]))
    return tab


def _counts(xs):
    c = defaultdict(int)
    for x in xs:
        c[x] += 1
    return dict(sorted(c.items(), key=lambda t: -t[1]))


def paired(view, num, den, cond='attain'):
    """(den − num)/den 的配对节省，交集为两臂都满足 cond（attain 或 found）的状态。"""
    a, b = dict(), dict()
    for lay, nz, r in view[den]:
        a[(lay, nz)] = r
    for lay, nz, r in view[num]:
        b[(lay, nz)] = r
    vals = defaultdict(list)
    diff_att = defaultdict(list)
    for key in a:
        ra, rb = a[key], b[key]
        diff_att[key[0]].append(float(rb['attain']) - float(ra['attain']))
        if ra[cond] and rb[cond]:
            vals[key[0]].append((ra['bill'] - rb['bill']) / ra['bill'])
        else:
            vals[key[0]]
    out = boot(vals)
    out['attain_diff'] = boot(diff_att)
    out['n_intersection'] = out.pop('n_states')
    return out


def decomposition(view):
    keys = None
    recs = {}
    for arm in ('S0', 'S0tie', 'J0', 'J1', 'Jinf', 'N', 'S1'):
        recs[arm] = {(lay, nz): r for lay, nz, r in view[arm]}
    base_set = [k for k in recs['S0'] if all(recs[a][k]['attain'] for a in ('S0', 'S0tie', 'J0', 'J1'))]
    comp = dict(tie=('S0', 'S0tie'), joint_at_n0=('S0tie', 'J0'), relax_to_1=('J0', 'J1'), total=('S0', 'J1'))
    out = {}
    for name, (x, y) in comp.items():
        d = defaultdict(list)
        for k in recs['S0']:
            d[k[0]]
        for k in base_set:
            d[k[0]].append((recs[x][k]['bill'] - recs[y][k]['bill']) / recs['S0'][k]['bill'])
        out[name] = boot(d)
    out['n_common'] = len(base_set)
    return out


def cohort(view, sa, ja):
    """两臂队列（分母为完整域可行状态）：都达标 / 只 S / 只 J / 都未达标，以及估计侧求得的组合。"""
    a = {(l, n): r for l, n, r in view[sa]}
    b = {(l, n): r for l, n, r in view[ja]}
    c = dict(n=len(a), both_attain=0, only_S=0, only_J=0, neither=0, both_found=0, found_S_only=0, found_J_only=0, found_neither=0)
    for k_ in a:
        x, y = a[k_]['attain'], b[k_]['attain']
        c['both_attain' if x and y else 'only_S' if x else 'only_J' if y else 'neither'] += 1
        x, y = a[k_]['found'], b[k_]['found']
        c['both_found' if x and y else 'found_S_only' if x else 'found_J_only' if y else 'found_neither'] += 1
    return c


def coverage_gain(view, small, big):
    """big 可行、small 不可行（估计侧）的状态数，以及真实达标的增减。"""
    a = {(l, n): r for l, n, r in view[small]}
    b = {(l, n): r for l, n, r in view[big]}
    return dict(found_only_big=sum(1 for k in a if b[k]['found'] and not a[k]['found']),
                found_only_small=sum(1 for k in a if a[k]['found'] and not b[k]['found']),
                attain_only_big=sum(1 for k in a if b[k]['attain'] and not a[k]['attain']),
                attain_only_small=sum(1 for k in a if a[k]['attain'] and not b[k]['attain']))


def comp_table(view, arms=MAIN):
    out = {}
    for arm in arms:
        cs = [r['comp'] for _, _, r in view[arm] if r['found'] and r.get('comp')]
        if not cs:
            continue
        out[arm] = {k: float(np.mean([c[k] for c in cs])) for k in cs[0]}
    return out


def timing_summary(trows):
    out = {}
    for view in S.SPLITS + ('outer',):
        res = {}
        for name in ('S1', 'J1', 'ref'):
            if view == 'outer':
                e = [r['t_input'] + sum(r['res'][sp][name]['e2e'] - r['t_input'] for sp in S.SPLITS)
                     for r in trows if r['coverage'] == 'ok']
                ne = [sum(r['res'][sp][name]['n_eval'] for sp in S.SPLITS) for r in trows if r['coverage'] == 'ok']
            else:
                e = [r['res'][view][name]['e2e'] for r in trows if r['coverage'] == 'ok']
                ne = [r['res'][view][name]['n_eval'] for r in trows if r['coverage'] == 'ok']
            res[name] = dict(p50=float(np.percentile(e, 50)), p95=float(np.percentile(e, 95)), mean=float(np.mean(e)),
                             n_eval_mean=float(np.mean(ne)))
        res['ratio_p95_J1_over_S1'] = res['J1']['p95'] / res['S1']['p95']
        res['ratio_p95_ref_over_S1'] = res['ref']['p95'] / res['S1']['p95']
        if view != 'outer':
            res['match_J1'] = sum(r['res'][view]['match_J1'] for r in trows if r['coverage'] == 'ok')
            res['match_S1'] = sum(r['res'][view]['match_S1'] for r in trows if r['coverage'] == 'ok')
        res['n'] = sum(1 for r in trows if r['coverage'] == 'ok')
        out[view] = res
    return out


def margin_issue(rows, k, deltas):
    deltas = {sp: (min(v) if isinstance(v, (list, tuple)) else v) for sp, v in deltas.items()}
    """S0 失败中由 SE 裕度造成的部分：a0 理想 SE ∈ [T, T(1 + δ_s))（Q 对 f^H 也要求 T(1 + δ_s)）。"""
    out = {}
    for sp in S.SPLITS:
        n_ok = n_fail = n_slack = n_fail_slack = 0
        for r in rows:
            if r['coverage'] != 'ok':
                continue
            n_ok += 1
            i0, j0 = r['a0_idx']
            rid = (r['lib'][0]['v'][i0] + r['lib'][1]['v'][j0]) / 4
            slack = rid / r['T'] - 1
            small = slack < deltas[sp]
            fail = r['res'][k][sp]['arms']['S0'] is None
            n_fail += fail
            n_slack += small
            n_fail_slack += fail and small
        out[sp] = dict(n_states=n_ok, S0_fail=n_fail, a0_slack_below_delta=n_slack, S0_fail_and_slack_below_delta=n_fail_slack)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test', default='m4_test_20261130')
    ap.add_argument('--timing', default='m4_timing_20261130')
    ap.add_argument('--cal', default='m4_cal_20261130')
    ap.add_argument('--accept', default='m4_accept_20261130')
    ap.add_argument('--pilot', default='m4_pilot_20261130')
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    run = cm.Run('m4_summary', vars(a), tag=a.tag)
    T = json.loads((cm.RESULTS_DIR / a.test / 'rows.json').read_text())
    rows, k = T['rows'], f"k{T['k']}"
    cal = json.loads((cm.RESULTS_DIR / a.cal / 'cal4.json').read_text())
    view = collect(rows, k, T['delta'])
    cov = defaultdict(int)
    for r in rows:
        cov[r['coverage']] += 1
    summ = dict(n_states=len(rows), coverage=dict(cov), k=T['k'], delta=T['delta'],
                n_denominator=sum(1 for r in rows if r['coverage'] != 'full_infeasible'),
                n_layouts=len({r['d'] for r in rows}), cal_rule=cal['rule'],
                cal_confidence=dict(n_cal_states=cal['rule']['delta_stats']['7-1']['n'],
                                    p_true_q99_above_sample_max=0.99 ** cal['rule']['delta_stats']['7-1']['n'],
                                    n_needed_for_95pct_max_bound=int(np.ceil(np.log(0.05) / np.log(0.99)))),
                diagnostic=T.get('diagnostic'))
    if T.get('diagnostic'):
        summ['cal_group'] = json.loads((cm.RESULTS_DIR / T['cal'] / 'cal4b.json').read_text())
        summ['e1b_checks'] = dict(
            lib_consistent=sum(1 for r in rows if r['coverage'] == 'ok' and r.get('lib_consistent')),
            e1_consistent_72=sum(1 for r in rows if r['coverage'] == 'ok' and r['res'][k]['7-2x'].get('e1_consistent')),
            n_ok=sum(1 for r in rows if r['coverage'] == 'ok'),
            arms_changed_71={a: sum(1 for r in rows if r['coverage'] == 'ok' and not r['res'][k]['7-1']['same_as_e1'][a]) for a in A.ARMS})
    for v in S.SPLITS + ('outer',):
        vw = view[v]
        summ[v] = dict(arms=arm_table(vw),
                       H3={A.dname(x): paired(vw, f'J{A.dname(x)}', f'S{A.dname(x)}') for x in A.DELTAS},
                       H3_found={A.dname(x): paired(vw, f'J{A.dname(x)}', f'S{A.dname(x)}', cond='found') for x in A.DELTAS},
                       tie_gain=paired(vw, 'S0tie', 'S0'), nested_vs_S0=paired(vw, 'N', 'S0'),
                       joint_n0_vs_S0tie=paired(vw, 'J0', 'S0tie'),
                       relax_J={A.dname(x): paired(vw, f'J{A.dname(x)}', 'J0') for x in A.DELTAS},
                       relax_S={A.dname(x): paired(vw, f'S{A.dname(x)}', 'S0') for x in A.DELTAS},
                       J_vs_S0={A.dname(x): paired(vw, f'J{A.dname(x)}', 'S0') for x in A.DELTAS},
                       J1_vs_N=paired(vw, 'J1', 'N'), S1_vs_N=paired(vw, 'S1', 'N'),
                       decomposition=decomposition(vw),
                       cohort={A.dname(x): cohort(vw, f'S{A.dname(x)}', f'J{A.dname(x)}') for x in A.DELTAS},
                       coverage_gain=dict(J0_to_J1=coverage_gain(vw, 'J0', 'J1'), S0_to_S1=coverage_gain(vw, 'S0', 'S1'),
                                          S1_to_J1=coverage_gain(vw, 'S1', 'J1'), N_to_J1=coverage_gain(vw, 'N', 'J1')),
                       composition=comp_table(vw))
    summ['margin_issue'] = margin_issue(rows, k, T['delta'])
    summ['online_match'] = {sp: dict(all=sum(all(r['res'][k][sp]['online_match'].values()) for r in rows if r['coverage'] == 'ok'),
                                     n=sum(1 for r in rows if r['coverage'] == 'ok')) for sp in S.SPLITS}
    summ['relations_bad'] = {sp: sum(1 for r in rows if r['coverage'] == 'ok' and r['res'][k][sp]['rel']) for sp in S.SPLITS}
    summ['diag'] = {sp: dict(J0_below_n0=sum(1 for r in rows if r['coverage'] == 'ok' and r['res'][k][sp]['diag'].get('J0_below_n0')),
                             N_nf_below_n0_states=sum(1 for r in rows if r['coverage'] == 'ok' and r['res'][k][sp]['diag'].get('N_nf_below_n0', 0) > 0))
                    for sp in S.SPLITS}
    summ['n0_vs_m2_greedy'] = dict(
        n0_lt=sum(1 for r in rows if r['coverage'] == 'ok' and r['m2_greedy']['cost'] is not None and r['n0'] < r['m2_greedy']['cost']),
        n0_eq=sum(1 for r in rows if r['coverage'] == 'ok' and r['m2_greedy']['cost'] is not None and r['n0'] == r['m2_greedy']['cost']),
        greedy_none=sum(1 for r in rows if r['coverage'] == 'ok' and r['m2_greedy']['cost'] is None))
    summ['lib_size'] = dict(mean=float(np.mean([len(r['lib'][g]['keys']) for r in rows for g in range(2)])),
                            min=int(min(len(r['lib'][g]['keys']) for r in rows for g in range(2))))
    try:
        TT = json.loads((cm.RESULTS_DIR / a.timing / 'rows.json').read_text())
        summ['timing'] = timing_summary(TT['rows'])
    except FileNotFoundError:
        summ['timing'] = None
    for nm, path, fn in (('accept', a.accept, 'accept_summary.json'), ('pilot', a.pilot, 'estimate.json')):
        try:
            summ[nm] = json.loads((cm.RESULTS_DIR / path / fn).read_text())
        except FileNotFoundError:
            summ[nm] = None
    per_state = []
    for v in S.SPLITS + ('outer',):
        for arm in A.ARMS:
            for lay, nz, r in view[v][arm]:
                per_state.append(dict(view=v, arm=arm, d=lay, noise=nz, **{kk: vv for kk, vv in r.items() if kk != 'comp'}))
    run.save_json('summary.json', summ)
    run.save_json('per_state.json', per_state)
    run.log('完成', json.dumps({v: {x: summ[v]['H3'][x]['mean'] for x in summ[v]['H3']} for v in S.SPLITS + ('outer',)}))
    run.finish(True)


if __name__ == '__main__':
    main()
