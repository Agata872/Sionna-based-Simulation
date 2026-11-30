"""M3-S1：M3-02 盲测汇总与通过线（只读 results/m3_test_*/rows.json 与 M2-02 冻结表）。

口径（plan §5 M3；experiments.md M3-02 冻结口径）：
- 每个策略的“实际达标”：复核样本上 SE ≥ T，且独立功率流的峰值比 ≤ 1 + 1e-6；功率超限的入选配置记为不可行，按失败计。
- 条件比较以 ZF 精确可行的状态为分母；全样本覆盖以全部测试状态为分母，ZF 不可行状态记为失败。
- 配对节省 = (基线字节 − 策略字节) / 基线字节，只在两者都实际达标（真实侧）的状态上计算；先在布局内平均，再按布局 bootstrap
  （2,000 次，种子 0）；附交集占比（两者都达标的状态 / 可行状态）。
- 达标率差（真实侧）为配对差，布局内平均后 bootstrap。
- 主判定噪声 −90/−70/−50 dBm；−80/−60 dBm 单列。
"""

import argparse
import json
from pathlib import Path

import numpy as np

import common3 as cm

GROUPS = {'train': (-90, -70, -50), 'held': (-80, -60), **{f'n{n}': (n,) for n in (-90, -80, -70, -60, -50)}}
PAIRS = [('per_prb', 'uniform_opt'), ('per_prb', 'static_bfp9'), ('uniform_opt', 'static_bfp9'), ('per_prb', 'dyn_bfp9'),
         ('closed_form', 'uniform_opt'), ('per_prb', 'closed_form'), ('val_static', 'static_bfp9'),
         ('uniform_opt', 'val_static'), ('per_prb', 'val_static'), ('mod_bfp9', 'dyn_bfp9'), ('mod_bfp9', 'static_bfp9'),
         ('uniform_opt', 'mod_bfp9'), ('per_prb', 'mod_bfp9')]


REF = {}


def boot(per_d, n_boot=2000, seed=0):
    x = np.array([np.mean(v) for v in per_d.values() if len(v)], float)
    if len(x) == 0:
        return dict(mean=None, lo=None, hi=None, n_layouts=0)
    rng = np.random.default_rng(seed)
    b = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(1)
    return dict(mean=float(x.mean()), lo=float(np.quantile(b, 0.025)), hi=float(np.quantile(b, 0.975)), n_layouts=int(len(x)))


def ok_true(s):
    b = s.get('blind', {})
    return bool(b.get('attain_true')) and bool(b.get('power_ok'))


def ok_est(s):
    b = s.get('blind', {})
    return bool(b.get('attain_est')) and bool(b.get('power_ok'))


def summarize(rows, skipped, n_total_by_noise):
    out = {}
    for split in ('7-1', '7-2x'):
        S = {}
        for gname, ns in GROUPS.items():
            R = [r for r in rows if r['noise'] in ns]
            if not R:
                continue
            G = dict(n_feasible=len(R), n_total=sum(n_total_by_noise[n] for n in ns),
                     n_zf_infeasible=sum(1 for x in skipped if x['noise'] in ns and x['reason'] == 'zf_infeasible'),
                     n_margin_infeasible=sum(1 for x in skipped if x['noise'] in ns and x['reason'] == 'margin_infeasible'))
            strats = sorted({k for r in R for k in r[split]['strategies']})
            G['strategies'] = {}
            for st in strats:
                est, tru, est_all, tru_all, byts, pw_bad, fb, hi_fail, sc_att, se_gap = {}, {}, {}, {}, [], 0, 0, 0, 0, []
                bitdiff = bytesdiff = 0
                for r in R:
                    s = r[split]['strategies'].get(st)
                    if s is None:
                        continue
                    d = r['layout']
                    est.setdefault(d, []).append(float(ok_est(s)))
                    tru.setdefault(d, []).append(float(ok_true(s)))
                    byts.append(s['blind']['bytes_full'])
                    pw_bad += int(not s['blind']['power_ok'])
                    fb += int(s.get('fallback', False))
                    hi_fail += int(s.get('fallback', False) and not s.get('attain_score', False))
                    sc_att += int(s.get('attain_score', False))
                    se_gap.append(s['se'] - s['blind']['se_est'])
                    bitdiff = max(bitdiff, s['blind']['parse_bit_diff'])
                    bytesdiff = max(bytesdiff, abs(s['blind']['bytes_full'] - s['blind']['bytes_fast']))
                n_all = G['n_total']
                G['strategies'][st] = dict(
                    est_attain=boot(est), true_attain=boot(tru),
                    est_attain_rate=float(np.mean([v for x in est.values() for v in x])),
                    true_attain_rate=float(np.mean([v for x in tru.values() for v in x])),
                    true_attain_all_states=float(sum(v for x in tru.values() for v in x) / n_all),
                    est_attain_all_states=float(sum(v for x in est.values() for v in x) / n_all),
                    bytes_mean=float(np.mean(byts)), power_violations=pw_bad, fallback=fb, high_precision_infeasible=hi_fail,
                    score_attain=sc_att, se_score_minus_blind=dict(mean=float(np.mean(se_gap)), p95=float(np.percentile(se_gap, 95))),
                    max_parse_bit_diff=float(bitdiff), max_full_minus_fast=float(bytesdiff))
            G['pairs'] = {}
            for a, b in PAIRS:
                sav, diff, n_both, n_cmp = {}, {}, 0, 0
                for r in R:
                    sa, sb = r[split]['strategies'].get(a), r[split]['strategies'].get(b)
                    if sa is None or sb is None:
                        continue
                    n_cmp += 1
                    diff.setdefault(r['layout'], []).append(float(ok_true(sa)) - float(ok_true(sb)))
                    if ok_true(sa) and ok_true(sb):
                        n_both += 1
                        ba, bb = sa['blind']['bytes_full'], sb['blind']['bytes_full']
                        sav.setdefault(r['layout'], []).append((bb - ba) / bb)
                if n_cmp:
                    G['pairs'][f'{a}_vs_{b}'] = dict(saving=boot(sav), attain_diff_true=boot(diff), n_both=n_both, n_compared=n_cmp,
                                                     intersection=n_both / n_cmp)
            # 搜索统计与时延
            for st in ('per_prb', 'uniform_opt'):
                infos = [r[split]['strategies'][st]['info'] for r in R if r[split]['strategies'].get(st, {}).get('info')]
                if infos:
                    G[f'search_{st}'] = {k: dict(mean=float(np.mean([i[k] for i in infos])), max=float(np.max([i[k] for i in infos])))
                                         for k in ('n_space', 'n_feasible', 'n_scan', 'n_eval', 'n_exact', 'n_rejected')}
                    G[f'search_{st}']['certified'] = float(np.mean([i['certified'] for i in infos]))
            tim = {}
            for st in strats:
                v = [r[split]['timing'][st] * 1e3 for r in R if st in r[split]['timing']]
                if v:
                    tim[st] = dict(p50_ms=float(np.percentile(v, 50)), p95_ms=float(np.percentile(v, 95)), n=len(v))
            G['timing'] = tim
            # profile 敏感性：同一打分缓存下重新搜索的字节
            prof = {}
            for pname in ('SE6', 'noconcat', 'min68', 'resend'):
                P_ = [r[split]['profiles'].get(pname) for r in R if r[split].get('profiles')]
                P_ = [p for p in P_ if p]
                if not P_:
                    continue
                d_ = {}
                for k in P_[0]:
                    vals = [p[k] for p in P_ if p.get(k) is not None]
                    d_[k] = float(np.mean(vals)) if vals else None
                sav = {}
                for r in R:
                    p = r[split]['profiles'].get(pname) if r[split].get('profiles') else None
                    if p and p.get('per_prb') and p.get('uniform_opt'):
                        sav.setdefault(r['layout'], []).append((p['uniform_opt'] - p['per_prb']) / p['uniform_opt'])
                d_['per_prb_vs_uniform_saving'] = boot(sav)
                sav = {}
                for r in R:
                    p = r[split]['profiles'].get(pname) if r[split].get('profiles') else None
                    if p and p.get('per_prb') and p.get('static_bfp9'):
                        sav.setdefault(r['layout'], []).append((p['static_bfp9'] - p['per_prb']) / p['static_bfp9'])
                d_['per_prb_vs_static_bfp9_saving'] = boot(sav)
                prof[pname] = d_
            G['profiles'] = prof
            # 不加 SE 裕度的对照
            nm = [r[split].get('no_se_margin') for r in R if r[split].get('no_se_margin')]
            if nm:
                G['no_se_margin'] = {}
                for st in ('uniform_opt', 'per_prb'):
                    vals = [x[st] for x in nm if x.get(st)]
                    if vals:
                        G['no_se_margin'][st] = dict(est_attain=float(np.mean([ok_est(v) for v in vals])),
                                                     true_attain=float(np.mean([ok_true(v) for v in vals])),
                                                     bytes_mean=float(np.mean([v['blind']['bytes_full'] for v in vals])), n=len(vals))
            # 代理：(i) 原始口径，代理的解析 SE 与真实编解码在选码样本上的 SE 直接比较；
            # (ii) 损失口径，以同一状态的最高精度配置（7-1 fx16，7-2x 调制压缩 + fx16 权值）为参照，比较两者各自的 SE 损失，
            #      剥离解析式与样本估计器之间与压缩无关的差（fx16 下失真可忽略，这部分差在 (i) 中计为代理误差）。
            pe, pa, pf, pl, pla, plf, p_hi, by_cfg = [], 0, 0, [], 0, 0, [], {}
            ref_key = ['fx', 16] if split == '7-1' else (['mod', 0], ['fx', 16])
            for r in R:
                px = r[split].get('proxy') or []
                if not px:
                    continue
                semax = r['T'] / 0.98
                ref = [x for x in px if (x['q'] == ref_key if split == '7-1' else [x['q'], x['w']] == list(ref_key))]
                for x in px:
                    e = abs(x['proxy'] - x['real']) / semax
                    pe.append(e)
                    by_cfg.setdefault(str(x['q']) if split == '7-1' else str((x['q'], x['w'])), []).append(e)
                    if x['proxy'] >= r['T'] - 1e-9:
                        pa += 1
                        pf += int(x['real'] < r['T'] - 1e-9)
                    if ref:
                        rf = ref[0]
                        lp = (rf['proxy'] - x['proxy'])
                        lr = (rf['real'] - x['real'])
                        pl.append(abs(lp - lr) / semax)
                        pred = rf['real'] - lp
                        if pred >= r['T'] - 1e-9:
                            pla += 1
                            plf += int(x['real'] < r['T'] - 1e-9)
                if ref:
                    p_hi.append(abs(ref[0]['proxy'] - ref[0]['real']) / semax)
            if pe:
                G['proxy'] = dict(n=len(pe), p95_abs_err_over_semax=float(np.percentile(pe, 95)), predicted_attain=pa,
                                  predicted_attain_exact_fail=pf, fail_rate=pf / pa if pa else None,
                                  ref_config_p95_abs_err_over_semax=float(np.percentile(p_hi, 95)) if p_hi else None,
                                  loss_p95_abs_err_over_semax=float(np.percentile(pl, 95)) if pl else None,
                                  loss_predicted_attain=pla, loss_predicted_attain_exact_fail=plf,
                                  loss_fail_rate=plf / pla if pla else None,
                                  by_cfg_p95={k: float(np.percentile(v, 95)) for k, v in sorted(by_cfg.items())})
            # 失败分类（ZF 可行状态）：功率超限 / 复核样本 SE 未达标（功率合格）/ 回退到最高精度后仍不达标
            fails = {}
            for st_ in strats:
                pw_ex, pw_z, se_miss, hi, n = [], [], 0, 0, 0
                for r in R:
                    s_ = r[split]['strategies'].get(st_)
                    if s_ is None:
                        continue
                    n += 1
                    b_ = s_['blind']
                    if not b_['power_ok']:
                        pw_ex.append(b_['power_max_ratio'] - 1)
                        if b_.get('power_se'):
                            pw_z.append((b_['power_max_ratio'] - 1) / b_['power_se'])
                    elif not b_['attain_est']:
                        se_miss += 1
                    if s_.get('fallback') and not s_.get('attain_score'):
                        hi += 1
                fails[st_] = dict(n=n, power_violation=len(pw_ex), se_miss_power_ok=se_miss, high_precision_infeasible=hi,
                                  power_excess=None if not pw_ex else dict(max=float(np.max(pw_ex)), median=float(np.median(pw_ex))),
                                  power_excess_over_se=None if not pw_z else dict(median=float(np.median(pw_z)), max=float(np.max(pw_z))),
                                  power_slots=128)
            G['failures'] = fails
            # 保持率诊断：复核样本真侧 SE / M2-02 的共同参考真侧 SE（ref_d05_true，按布局与噪声连接）
            if REF:
                ret = {}
                for st_ in strats:
                    v = [r[split]['strategies'][st_]['blind']['se_true'] / REF[(r['layout'], r['noise'])] for r in R
                         if st_ in r[split]['strategies'] and (r['layout'], r['noise']) in REF]
                    if v:
                        ret[st_] = dict(n=len(v), mean=float(np.mean(v)), p5=float(np.percentile(v, 5)),
                                        p1=float(np.percentile(v, 1)), share_ge_098=float(np.mean(np.array(v) >= 0.98 - 1e-12)))
                G['retention'] = ret
            # 转折点：per_prb 相对 uniform_opt 的节省按活跃 eAxC 数、未压缩余量与同配置连续 PRB 数分组
            tp = {}
            for r in R:
                sa, sb = r[split]['strategies'].get('per_prb'), r[split]['strategies'].get('uniform_opt')
                if not (sa and sb and ok_true(sa) and ok_true(sb)):
                    continue
                s_ = (sb['blind']['bytes_full'] - sa['blind']['bytes_full']) / sb['blind']['bytes_full']
                margin = r[split]['ideal_se'] / r['T'] - 1
                mb = '<2%' if margin < 0.02 else ('2–5%' if margin < 0.05 else ('5–10%' if margin < 0.10 else '≥10%'))
                q = sa['qmap']
                runs = 1 if not isinstance(q, list) else max(len(list(g)) for _, g in __import__('itertools').groupby(map(str, q)))
                tp.setdefault(f'margin {mb}', []).append(s_)
                tp.setdefault(f'run {runs}', []).append(s_)
                tp.setdefault(f'neaxc {r[split].get("n_eaxc", "?")}', []).append(s_)
            G['turning'] = {k: dict(n=len(v), mean=float(np.mean(v)), share_positive=float(np.mean(np.array(v) > 0)))
                            for k, v in sorted(tp.items())}
            S[gname] = G
        out[split] = S
    return out


def passlines(S):
    """plan §5 M3 的逐项判定（主判定：训练噪声档，per_prb）。"""
    out = {}
    for split, G in S.items():
        g = G['train']
        st = g['strategies']['per_prb']
        pr = g['pairs']['per_prb_vs_uniform_opt']
        bf = g['pairs'].get('per_prb_vs_static_bfp9')
        px = g.get('proxy') or {}
        out[split] = {
            '逐帧计费验收差为 0': dict(value=st['max_parse_bit_diff'], full_minus_fast=st['max_full_minus_fast'],
                                pass_=st['max_parse_bit_diff'] == 0 and st['max_full_minus_fast'] == 0),
            '重构功率无违规（1 + 1e-6）': dict(value=st['power_violations'], pass_=st['power_violations'] == 0),
            '估计达标 ≥ 99%': dict(value=st['est_attain'], pass_=bool(st['est_attain']['mean'] >= 0.99)),
            '真实达标 ≥ 95%': dict(value=st['true_attain'], pass_=bool(st['true_attain']['mean'] >= 0.95)),
            '相对每状态一组的真实达标率差下界 ≥ −1 pp': dict(value=pr['attain_diff_true'],
                                                 pass_=bool(pr['attain_diff_true']['lo'] is not None and pr['attain_diff_true']['lo'] >= -0.01)),
            '配对完整账单节省 ≥ 5% 且下界 > 0': dict(value=pr['saving'], intersection=pr['intersection'],
                                           pass_=bool(pr['saving']['mean'] is not None and pr['saving']['mean'] >= 0.05 and pr['saving']['lo'] > 0)),
            'BFP9 同法（相对静态 BFP9 的节省与其失败）': dict(value=None if bf is None else bf['saving'],
                                                intersection=None if bf is None else bf['intersection'],
                                                static_bfp9_true_attain=g['strategies']['static_bfp9']['true_attain']),
            '失真代理 P95 |ΔSE|/SE_max ≤ 0.5 pp': dict(value=px.get('p95_abs_err_over_semax'),
                                                pass_=bool(px.get('p95_abs_err_over_semax') is not None and px['p95_abs_err_over_semax'] <= 0.005)),
            '代理预测达标但精算失败 ≤ 1%': dict(value=px.get('fail_rate'), n=px.get('predicted_attain'),
                                       pass_=bool(px.get('fail_rate') is not None and px['fail_rate'] <= 0.01)),
            'RE 分组比逐 PRB 另省 ≥ 2%': dict(value=None, pass_=None, note='A.6 / 符号级细化未进入本轮候选，见报告'),
        }
    return out


def cross_runs(main_rows, margin_rows, noises=(-90, -70, -50)):
    """同一批状态上，主激活（greedy_back 达 T）与裕度激活（达 T + 0.01·SE_max）的配对比较（压缩都按共同 T 判定）：
    字节比 = (主 − 裕度)/主，只在两者都实际达标时计；另报两者真实达标率之差与激活天线数（7-1 的 eAxC 数）之差。"""
    idx = {(r['layout'], r['noise']): r for r in margin_rows}
    out = {}
    for split in ('7-1', '7-2x'):
        o = {}
        for st in ('static_bfp9', 'uniform_opt', 'per_prb', 'closed_form') + (('mod_bfp9',) if split == '7-2x' else ()):
            sav, diff, dn, n_both, n = {}, {}, [], 0, 0
            for r in main_rows:
                if r['noise'] not in noises or (r['layout'], r['noise']) not in idx:
                    continue
                m = idx[(r['layout'], r['noise'])]
                a, b = r[split]['strategies'][st], m[split]['strategies'][st]
                n += 1
                diff.setdefault(r['layout'], []).append(float(ok_true(b)) - float(ok_true(a)))
                dn.append(m[split].get('n_eaxc', 0) - r[split].get('n_eaxc', 0))
                if ok_true(a) and ok_true(b):
                    n_both += 1
                    sav.setdefault(r['layout'], []).append((a['blind']['bytes_full'] - b['blind']['bytes_full']) / a['blind']['bytes_full'])
            o[st] = dict(saving_margin_vs_main=boot(sav), attain_diff_margin_minus_main=boot(diff), n=n, n_both=n_both,
                         eaxc_increase_mean=float(np.mean(dn)) if dn else None)
        out[split] = o
    return out


def profile_vs_p0(rows, noises=(-90, -70, -50)):
    """profile 相对 P0 的配对字节变化（搜索层面，同一打分缓存，P0 取 rows 中策略的搜索字节；回退状态不计）。"""
    out = {}
    for split in ('7-1', '7-2x'):
        o = {}
        for pname in ('SE6', 'noconcat', 'min68', 'resend'):
            for st in ('uniform_opt', 'per_prb', 'static_bfp9'):
                ch = {}
                for r in rows:
                    if r['noise'] not in noises or not r[split].get('profiles'):
                        continue
                    s0 = r[split]['strategies'][st]
                    p = r[split]['profiles'][pname].get(st)
                    if p is None or s0.get('fallback'):
                        continue
                    ch.setdefault(r['layout'], []).append((p - s0['bytes']) / s0['bytes'])
                o[f'{pname}|{st}'] = boot(ch)
        out[split] = o
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test', required=True)
    ap.add_argument('--margin', default=None)
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    run = cm.Run('m3_summary', vars(a), tag=a.tag)
    n_total = {n: 200 for n in (-90, -80, -70, -60, -50)}
    m2 = json.loads((cm.RESULTS_DIR / 'm2_d05_reeval_20261129' / 'full' / 'rows.json').read_text())
    REF.update({(x['d'], x['noise']): x['ref_d05_true'] for x in m2 if x.get('ref_d05_true')})
    res = {}
    for name, d in (('main', a.test), ('margin', a.margin)):
        if d is None:
            continue
        R = json.loads((cm.RESULTS_DIR / d / 'rows.json').read_text())
        S = summarize(R['rows'], R['skipped'], n_total)
        res[name] = dict(summary=S, passlines=passlines(S) if name == 'main' else None, choices=R.get('choices'),
                         margins=R.get('margins'))
        run.log(name, json.dumps(res[name]['passlines'], ensure_ascii=False, default=str)[:3000] if res[name]['passlines'] else '')
    if a.margin is not None:
        Rm = json.loads((cm.RESULTS_DIR / a.margin / 'rows.json').read_text())['rows']
        Rt = json.loads((cm.RESULTS_DIR / a.test / 'rows.json').read_text())['rows']
        res['cross_main_margin'] = cross_runs(Rt, Rm)
        res['profile_vs_p0'] = profile_vs_p0(Rt)
        run.log('cross', json.dumps(res['cross_main_margin'], ensure_ascii=False)[:2500])
    run.save_json('summary.json', res)
    run.finish(True)


if __name__ == '__main__':
    main()
