"""WS 位宽折中实验的各阶段（登记见 experiments.md 的“WS 位宽折中”）。

  --phase accept  验收（3200–3202 × 三档）：理想 RU 级最大值与 D05 参考、账单键的充分性、局部表与整状态直算、
                  快路径账单与完整序列化/反解析、DP 与穷举（4 个 PRG 的小实例）、入选解的 4-PRG 块穷举
                  （v2 起另报非连续 4-PRG 集合的穷举，只披露，不作判据）。
  --phase pcal    缺失配置的功率裕度：校准布局上全开与理想最少 RU-PRG 两个激活，m = 0，r_独立 − r_冻结 的 q99。
  --phase cal     SE 裕度：校准布局上 δ = 0 选码，复核样本 SE 与独立功率；按登记规则写 cal_ws.json。
  --phase test    测试布局：冻结 k、δ 下选码，直算核对、盲测、账单构成，保存局部表。
"""

import argparse
import itertools
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import common_ws as cw
import core_ws as K

V1R = cw.RESULTS_DIR / 'm3_val1r_20261129' / 'calibration.json'
K_DEFAULT = 3.0
MIN_N = 20


def base_mq():
    return json.loads(V1R.read_text())['margins']


def missing():
    mq = base_mq()
    return {s: [c for c in K.CONFIGS[s] if str(K.iq(s, c)) not in mq[s]] for s in K.SPLITS}


def margins(pcal=None, kmap=None):
    """mg[split][str(q)] = k_c · m_q。pcal：WS-P 的 m_q（缺失配置）；kmap[split][name] = k_c（缺省 3）。"""
    mq = base_mq()
    mg = {}
    for s in K.SPLITS:
        mg[s] = {}
        for c in K.CONFIGS[s]:
            key = str(K.iq(s, c))
            m = mq[s].get(key)
            if m is None:
                m = pcal['m_q'][s][K.name(s, c)]
            k = (kmap or {}).get(s, {}).get(K.name(s, c), K_DEFAULT)
            mg[s][key] = k * float(m)
    return mg


def items(layouts):
    return [(d, n) for d in layouts for n in cw.NOISES]


def tables_all(views, splits=K.SPLITS):
    out = {}
    for s in splits:
        for c in K.CONFIGS[s]:
            out[(s, K.name(s, c))] = views.table(s, c)
    return out


def save_tables(tab_dir, d, noise, tabs):
    arr = {}
    for (s, nm), t in tabs.items():
        for k in ('c', 'ok', 'r', 'v'):
            arr[f'{s}|{nm}|{k}'] = t[k]
    tab_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(tab_dir / f'{d}_{noise}.npz', **arr)


# ---------------------------------------------------------------- pcal

def pcal_job(args):
    d, noise = args
    cw.single_thread()
    cw.torch_single()
    t0 = time.perf_counter()
    su = K.setup(d, noise)
    views = K.Views(su, {s: {} for s in K.SPLITS})                 # m = 0
    acts = {'full': [15] * K.NG}
    um, usol = K.ideal_umin(su)
    if usol is not None:
        acts['ideal_umin'] = usol
    out = []
    for s, cfgs in missing().items():
        for c in cfgs:
            qmap, wmap = K.qw(s, c)
            for an, sol in acts.items():
                sc = K.sol_score(views, s, sol)
                cs, se, ok, rs = sc.exact(qmap, wmap, K.X.cs_init(sc, qmap, wmap))
                r_ind, r_se, _ = K.E.indep_power(sc, dict(qmap=qmap, wmap=wmap, c=list(cs)), 128)
                out.append(dict(split=s, cfg=K.name(s, c), act=an, r_score=float(max(rs)), r_ind=float(r_ind),
                                diff=float(r_ind - max(rs)), ok=bool(ok)))
    return dict(d=d, noise=noise, res=out, seconds=time.perf_counter() - t0)


def phase_pcal(a, run):
    its = items(cw.LAYOUTS['cal'])
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(pcal_job, its, chunksize=1))
    run.save_json('rows.json', rows)
    mq_old = base_mq()
    res = dict(m_q={s: {} for s in K.SPLITS}, stats={s: {} for s in K.SPLITS}, k=K_DEFAULT, rule='q99 of max(0, r_ind − r_score)')
    for s, cfgs in missing().items():
        fallback = max(mq_old[s].values())
        for c in cfgs:
            nm = K.name(s, c)
            v = [max(0.0, x['diff']) for r in rows for x in r['res'] if x['split'] == s and x['cfg'] == nm]
            raw = [x['diff'] for r in rows for x in r['res'] if x['split'] == s and x['cfg'] == nm]
            if len(v) >= MIN_N:
                m = float(np.quantile(v, 0.99))
                src = 'q99'
            else:
                m, src = float(fallback), 'fallback_max_existing'
            res['m_q'][s][nm] = m
            res['stats'][s][nm] = dict(n=len(v), q50=float(np.quantile(raw, 0.5)) if raw else None,
                                       max=float(np.max(raw)) if raw else None, m_q=m, source=src)
    run.save_json('pcal_ws.json', res)
    run.log('m_q', json.dumps(res['m_q'], ensure_ascii=False))
    run.log('wall', sum(r['seconds'] for r in rows))
    return True


# ---------------------------------------------------------------- cal / test

def eval_state(d, noise, mg, delta, mode, tab_dir=None):
    """mode = 'cal'：δ = 0 选码，复核样本 SE 与独立功率；'test'：冻结 δ，直算核对、盲测、账单构成。"""
    cw.single_thread()
    cw.torch_single()
    t0 = time.perf_counter()
    su = K.setup(d, noise)
    row = dict(d=d, noise=noise, T=su['T'], ref={k: su['ref'][k] for k in ('F_ref', 'mrt_legal', 'se_ref_zf', 'se_ref_mrt')},
               ideal_max=su['ideal_max'], ideal_feasible=su['ideal_feasible'], res={})
    if not su['ideal_feasible']:
        row['seconds'] = time.perf_counter() - t0
        return row
    um, usol = K.ideal_umin(su)
    row['ideal_umin'] = um
    row['ideal_umin_bill'] = {s: {} for s in K.SPLITS}
    views = K.Views(su, mg)
    tabs = {}
    for s in K.SPLITS:
        row['res'][s] = {}
        for c in K.CONFIGS[s]:
            nm = K.name(s, c)
            t1 = time.perf_counter()
            tab = views.table(s, c)
            tabs[(s, nm)] = tab
            t2 = time.perf_counter()
            dl = 0.0 if mode == 'cal' else float(delta[s][nm])
            res = K.select(s, c, tab, su['T'], dl)
            res['t_table'], res['t_select'] = t2 - t1, time.perf_counter() - t2
            row['ideal_umin_bill'][s][nm] = K.bill(s, usol, c)
            if res['feasible']:
                sc = K.sol_score(views, s, res['sol'])
                res['direct'] = K.direct(sc, s, c, res)
                if mode == 'cal':
                    se_e, se_t = K.chk_se(sc, s, c, res['c'])
                    pw = K.indep_power(sc, s, c, res['c'])
                    res['chk'] = dict(se_est=se_e, se_true=se_t, power_max_ratio=float(pw[0]),
                                      power_ok=bool(pw[0] <= 1 + 1e-6))
                else:
                    bl = K.blind(sc, s, c, res['c'], su['T'])
                    bl['bill_diff_full'] = int(bl['bytes_full'] - res['bill'])
                    bl['bill_diff_fast'] = int(bl['bytes_fast'] - res['bill'])
                    res['blind'] = bl
                    qmap, wmap = K.qw(s, c)
                    res['comp'] = W4.composition50(sc.st, s, qmap, wmap, K.B)
                res['t_check'] = time.perf_counter() - t2 - res['t_select']
            row['res'][s][nm] = res
    if tab_dir is not None:
        save_tables(tab_dir, d, noise, tabs)
    row['seconds'] = time.perf_counter() - t0
    return row


def cal_job(args):
    d, noise, mg, tab_dir = args
    return eval_state(d, noise, mg, None, 'cal', tab_dir)


def test_job(args):
    d, noise, mg, delta, tab_dir = args
    return eval_state(d, noise, mg, delta, 'test', tab_dir)


def phase_cal(a, run):
    pcal = json.loads((cw.RESULTS_DIR / a.pcal / 'pcal_ws.json').read_text())
    mg = margins(pcal)
    its = items(cw.LAYOUTS['cal'])
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(cal_job, [(d, n, mg, run.dir / 'tables') for d, n in its], chunksize=1))
    run.save_json('rows.json', rows)
    delta, kmap, stats = {s: {} for s in K.SPLITS}, {s: {} for s in K.SPLITS}, {s: {} for s in K.SPLITS}
    for s in K.SPLITS:
        for c in K.CONFIGS[s]:
            nm = K.name(s, c)
            e, viol, pmax = [], 0, 0.0
            for r in rows:
                x = r['res'].get(s, {}).get(nm)
                if not x or not x['feasible']:
                    continue
                e.append(max(0.0, (x['se_sel'] - x['chk']['se_est']) / r['T']))
                viol += int(not x['chk']['power_ok'])
                pmax = max(pmax, x['chk']['power_max_ratio'])
            stats[s][nm] = dict(n=len(e), q50=float(np.quantile(e, 0.5)) if e else None,
                                q99=float(np.quantile(e, 0.99)) if e else None, max=float(max(e)) if e else None,
                                power_violations=viol, power_max_ratio=pmax)
            kmap[s][nm] = 6.0 if viol else K_DEFAULT
        ok_q = [v['q99'] for v in stats[s].values() if v['n'] >= MIN_N]
        fb = max(ok_q) if ok_q else 0.0
        for nm, v in stats[s].items():
            delta[s][nm] = float(v['q99']) if v['n'] >= MIN_N else float(fb)
            v['delta'] = delta[s][nm]
            v['delta_source'] = 'q99' if v['n'] >= MIN_N else 'fallback_max'
    out = dict(delta=delta, k=kmap, stats=stats, pcal=a.pcal, m_q_missing=pcal['m_q'], n_states=len(rows),
               n_ideal_feasible=sum(1 for r in rows if r['ideal_feasible']))
    run.save_json('cal_ws.json', out)
    run.log('delta', json.dumps(delta, ensure_ascii=False))
    run.log('k', json.dumps(kmap, ensure_ascii=False))
    return True


def phase_test(a, run):
    cal = json.loads((cw.RESULTS_DIR / a.cal / 'cal_ws.json').read_text())
    pcal = json.loads((cw.RESULTS_DIR / cal['pcal'] / 'pcal_ws.json').read_text())
    mg = margins(pcal, cal['k'])
    its = items(cw.LAYOUTS['test'][:a.n_layouts] if a.n_layouts else cw.LAYOUTS['test'])
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(test_job, [(d, n, mg, cal['delta'], run.dir / 'tables') for d, n in its],
                                     chunksize=1)):
            rows.append(r)
            if (i + 1) % 30 == 0:
                run.log(f'{i + 1}/{len(its)} 个状态完成')
    run.save_json('rows.json', dict(rows=rows, mg=mg, delta=cal['delta'], k=cal['k'], cal=a.cal))
    return True


# ---------------------------------------------------------------- accept

def accept_job(args):
    d, noise = args
    cw.single_thread()
    cw.torch_single()
    t0 = time.perf_counter()
    rng = np.random.default_rng([20261201, d, abs(noise)])
    chk = {}
    su = K.setup(d, noise)
    chk['ideal_vs_d05'] = abs(su['ideal_max'] - su['ref']['se_ref_zf'])
    mg = margins(dict(m_q={s: {K.name(s, c): 0.0 for c in K.CONFIGS[s]} for s in K.SPLITS}))
    views = K.Views(su, mg)
    # 1) 账单键的充分性（每配置 200 个随机图样）
    key_conf = {}
    for s in K.SPLITS:
        for c in K.CONFIGS[s]:
            if not K.keyed(s, c):
                continue
            seen, bad = {}, 0
            for _ in range(200):
                kk = int(rng.integers(1, K.NG + 1))
                p = np.zeros(K.NG, int)
                p[rng.choice(K.NG, kk, replace=False)] = 1
                f = K.ru_bill_pat(s, tuple(p), c)
                key = K.bill_key(s, tuple(p))
                if key in seen and seen[key] != f:
                    bad += 1
                seen.setdefault(key, f)
            key_conf[f'{s}|{K.name(s, c)}'] = bad
    chk['bill_key_conflicts'] = int(sum(key_conf.values()))
    chk['bill_key_detail'] = key_conf
    # 2) 局部表与整状态直算；3) 快路径与完整序列化（随机激活）
    tabs = tables_all(views)
    loc = []
    ser = []
    for s in K.SPLITS:
        for c in K.CONFIGS[s]:
            nm = K.name(s, c)
            tab = tabs[(s, nm)]
            for t in range(2):
                sol = [int(x) for x in rng.integers(1, 16, K.NG)]
                res = dict(se_sel=K.sol_v(tab['v'], sol) / K.B,
                           c=[float(tab['c'][g, x - 1]) for g, x in enumerate(sol)])
                sc = K.sol_score(views, s, sol)
                dr = K.direct(sc, s, c, res)
                ok_tab = bool(all(tab['ok'][g, x - 1] for g, x in enumerate(sol)))
                loc.append(dict(split=s, cfg=nm, se_diff=dr['se_diff'], c_equal=dr['c_equal'], ok_equal=dr['ok'] == ok_tab))
                if t == 0:
                    bl = K.blind(sc, s, c, res['c'], su['T'])
                    ser.append(dict(split=s, cfg=nm, full_minus_bill=int(bl['bytes_full'] - K.bill(s, sol, c)),
                                    fast_minus_bill=int(bl['bytes_fast'] - K.bill(s, sol, c)),
                                    parse_bit_diff=float(bl['parse_bit_diff'])))
    chk['local_max_se_diff'] = float(max(x['se_diff'] for x in loc))
    chk['local_c_mismatch'] = int(sum(not x['c_equal'] for x in loc))
    chk['local_ok_mismatch'] = int(sum(not x['ok_equal'] for x in loc))
    chk['serial_max_abs_diff'] = int(max(max(abs(x['full_minus_bill']), abs(x['fast_minus_bill'])) for x in ser))
    chk['parse_max_bit_diff'] = float(max(x['parse_bit_diff'] for x in ser))
    chk['n_local'], chk['n_serial'] = len(loc), len(ser)
    # 4) DP 与穷举（前 4 个 PRG 的小实例）
    dp_bad, um_bad, n_dp = 0, 0, 0
    combos = np.array(list(itertools.product(range(K.NSUB), repeat=4)))
    for s in K.SPLITS:
        for c in [K.CONFIGS[s][0]] + [x for x in K.CONFIGS[s] if K.name(s, x) in ('bfp9', 'bfp5', 'bfp2')]:
            tab = tabs[(s, K.name(s, c))]
            v4 = np.where(tab['ok'][:4], tab['v'][:4], K.NEG)
            a_, b_ = K.slopes(s, c)
            ca, cb = max(1, int(round(a_ / 16))), int(round(b_ / 16))
            F, arg = K.dp(v4, ca, cb)
            fin = F.max(0)
            tot = v4[np.arange(4)[None], combos].sum(1)
            cost = (ca * K.POPC[combos]).sum(1) + cb * K.POPC[combos[:, 0]]
            for g in range(1, 4):
                cost = cost + cb * K.NEWRU[combos[:, g], combos[:, g - 1]]
            bf = np.full(len(fin), K.NEG)
            np.maximum.at(bf, cost, tot)
            same = np.allclose(np.where(np.isfinite(bf), bf, -1e300), np.where(np.isfinite(fin), fin, -1e300), rtol=0, atol=1e-9)
            dp_bad += int(not same)
            n_dp += 1
            for qv in (0.3, 0.6, 0.9, 0.99):
                fin_tot = tot[np.isfinite(tot)]
                vstar = float(np.quantile(fin_tot, qv))
                u_bf = int((K.POPC[combos].sum(1)[tot >= vstar]).min())
                u_dp, sol_dp = K.u_min(v4, vstar)
                um_bad += int(u_bf != u_dp or K.sol_v(v4, sol_dp) < vstar)
    chk['dp_vs_brute_mismatch'], chk['umin_vs_brute_mismatch'], chk['n_dp'] = dp_bad, um_bad, n_dp
    # 5) 入选解（δ = 0）的 4-PRG 块穷举（真实账单）
    blk_better, n_blk, n_sel = 0, 0, 0
    worst_gain = 0.0
    nc_better, nc_n, nc_gain = 0, 0, 0.0                # 非连续 4-PRG 集合（搜索邻域之外，只披露）
    for s in K.SPLITS:
        for c in K.CONFIGS[s]:
            nm = K.name(s, c)
            tab = tabs[(s, nm)]
            res = K.select(s, c, tab, su['T'], 0.0)
            if not res['feasible']:
                continue
            n_sel += 1
            v = np.where(tab['ok'], tab['v'], K.NEG)
            vstar = K.B * (su['T'] - K.TOL)
            for blk in ((0, 1, 2, 3), (11, 12, 13, 14), (21, 22, 23, 24), (0, 7, 14, 21), (3, 9, 15, 22), (5, 6, 18, 19)):
                contig = blk[-1] - blk[0] == 3
                base = list(res['sol'])
                rest = K.sol_v(v, base) - sum(v[g, base[g] - 1] for g in blk)
                vb = v[list(blk)][np.arange(4)[None], combos].sum(1) + rest
                okm = vb >= vstar
                best = res['bill']
                for idx in np.flatnonzero(okm):
                    sol = list(base)
                    for t, g in enumerate(blk):
                        sol[g] = int(K.SUBSETS[combos[idx, t]])
                    bb = K.bill(s, sol, c)
                    if bb < best:
                        best = bb
                if contig:
                    n_blk += 1
                    if best < res['bill']:
                        blk_better += 1
                        worst_gain = max(worst_gain, (res['bill'] - best) / res['bill'])
                else:
                    nc_n += 1
                    if best < res['bill']:
                        nc_better += 1
                        nc_gain = max(nc_gain, (res['bill'] - best) / res['bill'])
    chk['block_better'], chk['n_block'], chk['n_selected'], chk['block_worst_rel_gain'] = blk_better, n_blk, n_sel, worst_gain
    chk['noncontig_better'], chk['n_noncontig'], chk['noncontig_worst_rel_gain'] = nc_better, nc_n, nc_gain
    return dict(d=d, noise=noise, T=su['T'], chk=chk, seconds=time.perf_counter() - t0)


def phase_accept(a, run):
    its = items(cw.LAYOUTS['accept'])
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(accept_job, its, chunksize=1))
    run.save_json('rows.json', rows)
    agg = dict(
        ideal_vs_d05=max(r['chk']['ideal_vs_d05'] for r in rows),
        bill_key_conflicts=sum(r['chk']['bill_key_conflicts'] for r in rows),
        local_max_se_diff=max(r['chk']['local_max_se_diff'] for r in rows),
        local_c_mismatch=sum(r['chk']['local_c_mismatch'] for r in rows),
        local_ok_mismatch=sum(r['chk']['local_ok_mismatch'] for r in rows),
        serial_max_abs_diff=max(r['chk']['serial_max_abs_diff'] for r in rows),
        parse_max_bit_diff=max(r['chk']['parse_max_bit_diff'] for r in rows),
        dp_vs_brute_mismatch=sum(r['chk']['dp_vs_brute_mismatch'] for r in rows),
        umin_vs_brute_mismatch=sum(r['chk']['umin_vs_brute_mismatch'] for r in rows),
        block_better=sum(r['chk']['block_better'] for r in rows), n_block=sum(r['chk']['n_block'] for r in rows),
        block_worst_rel_gain=max(r['chk']['block_worst_rel_gain'] for r in rows),
        noncontig_better=sum(r['chk']['noncontig_better'] for r in rows),
        n_noncontig=sum(r['chk']['n_noncontig'] for r in rows),
        noncontig_worst_rel_gain=max(r['chk']['noncontig_worst_rel_gain'] for r in rows),
        n_local=sum(r['chk']['n_local'] for r in rows), n_serial=sum(r['chk']['n_serial'] for r in rows),
        n_dp=sum(r['chk']['n_dp'] for r in rows))
    passed = dict(
        ideal_vs_d05=agg['ideal_vs_d05'] <= 1e-9, bill_key=agg['bill_key_conflicts'] == 0,
        local=agg['local_max_se_diff'] <= 1e-8 and agg['local_c_mismatch'] == 0 and agg['local_ok_mismatch'] == 0,
        serial=agg['serial_max_abs_diff'] == 0 and agg['parse_max_bit_diff'] == 0,
        dp=agg['dp_vs_brute_mismatch'] == 0 and agg['umin_vs_brute_mismatch'] == 0,
        block=agg['block_better'] == 0)
    run.save_json('accept_summary.json', dict(agg=agg, passed=passed, all_passed=all(passed.values())))
    run.log('验收', json.dumps(passed, ensure_ascii=False), json.dumps(agg, ensure_ascii=False, default=cw.jd))
    return all(passed.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=('accept', 'pcal', 'cal', 'test'), required=True)
    ap.add_argument('--workers', type=int, default=48)
    ap.add_argument('--pcal', default=None)
    ap.add_argument('--cal', default=None)
    ap.add_argument('--n-layouts', type=int, default=0, help='只跑测试布局的前 n 个（先导估时用）')
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    name = dict(accept='ws_accept', pcal='ws_pcal', cal='ws_cal', test='ws_test')[a.phase]
    run = cw.Run(name, vars(a), tag=a.tag)
    t0 = time.perf_counter()
    ok = dict(accept=phase_accept, pcal=phase_pcal, cal=phase_cal, test=phase_test)[a.phase](a, run)
    run.log('用时', round(time.perf_counter() - t0, 1), 's', '通过' if ok else '未通过')
    run.finish(bool(ok))


import wide4 as W4  # noqa: E402  （账单构成 composition50；放在末尾，避免与 common_ws 的路径设置交叉）

if __name__ == '__main__':
    main()
