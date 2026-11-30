"""M4-02 50 PRB 的分步与允许多开天线的联合（任务书 tasks/brief_M4_02.md；plan §7）。

阶段：
  --phase pilot   先导布局 805–807 × 三档：完整流程（k = 3、δ = 0）计时，外推校准与盲测墙钟。
  --phase cal     校准布局 860–875 × 三档：冻结 k（默认 3，--k 6 为备选重放）、δ = 0 的初版各臂；入选解与 a0 上 7-1 的
                  BFP9/BFP7 重放在 128 slot 独立流上复核，入选解在复核样本上算 SE。规则（运行前登记）：
                  入选解或重放有超限 → 按备选 k = 6 重放校准；SE 裕度为各状态入选解 max(0, (SE_选码 − SE_复核)/T) 的最大值的 99% 分位，
                  7-1 按入选配置位宽组（≤5、6–8、≥9）各自冻结，组内状态 < 20 时沿用 7-1 总体值；7-2x 用总体值。写 cal50w.json。
  --phase test    盲测布局 970–1001（--reduced 为 970–985）× 三档：冻结 k、δ 下全部臂；入选解整状态直算核对、盲测、账单分项、
                  7-2x 全调制 IQ 解的 A.6 附加账单；在线求解与枚举逐状态核对。
  --phase timing  盲测状态中按种子 7 抽 24 个（覆盖可比较者）：单线程、批量为一的逐项计时（共同输入、样本网格、共享账单、
                  S_1 与 J_1 的在线求解（各自独立缓存）、全表精确参照、最终帧）。
"""

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import common4 as cm
import cand3 as C
import exp3 as E
import exp50 as X
import ledger3 as L
import lib50 as L5
import score4 as S
import w50 as W

V1R = cm.RESULTS_DIR / 'm3_val1r_20261129' / 'calibration.json'
LAYOUTS = dict(pilot=list(range(805, 808)), cal=list(range(860, 876)), test=list(range(970, 1002)),
               test_reduced=list(range(970, 986)))
NOISES = (-90, -70, -50)
GROUPS = ('le5', '6to8', 'ge9')
REPLAY = [('bfp', 9), ('bfp', 7)]


def group_of(q):
    w = int(q[1])
    return 'le5' if w <= 5 else ('6to8' if w <= 8 else 'ge9')


def sol_id(s):
    return f"{s['i']},{s['j']},{s['f']}"


def composition50(st, split, qmap, wmap, B):
    import bill4 as Bl
    led = E.Ledger(st, split, E.P0)
    items, tot = {}, 0
    for r in range(L5.N_RU):
        sts = X.plain_streams(led, r, qmap, wmap)
        if not sts:
            continue
        res = L.build_slot(sts, B, 2, st.tmpl, E.P0, split)
        tot += res.totals['frame_bytes']
        for k, v in res.by_item.items():
            items[k] = items.get(k, 0) + v
    cat = {c: float(sum(items.get(k, 0) for k in ks)) for c, ks in Bl.CATS.items()}
    other = float(sum(items.values()) - sum(cat.values()))
    cat['c_control'] += other
    cat['se45_ext'] = other
    cat['total'] = float(tot)
    return cat


def evaluate(base, su, split, mg, s, tb, blind=True):
    t0 = time.perf_counter()
    a, fi = s['i'], s['f']
    f = S.FAM[split][fi]
    B = su['B']
    sc = base.score(a, split, mg)
    qmap, wmap = W.qw50(split, f, B)
    cs, se, ok, rs = sc.exact(qmap, wmap, X.cs_init(sc, qmap, wmap))
    keys = su['acts'][a]['keys']
    loc = [tb.get(g, key, fi) for g, key in enumerate(keys)]
    se_loc = sum(x[3] for x in loc) / B
    out = dict(direct=dict(c_equal=[float(x) for x in cs] == [float(x[0]) for x in loc], ok_equal=bool(ok) == all(x[1] for x in loc),
                           se_diff=abs(se - se_loc), se=float(se), ok=bool(ok), max_r=float(max(rs))))
    if blind:
        bl = E.blind(sc, dict(qmap=qmap, wmap=wmap, c=list(cs)), su['T'])
        bl['bill_diff_full'] = int(bl['bytes_full'] - s['bill'])
        bl['bill_diff_fast'] = int(bl['bytes_fast'] - s['bill'])
        bl['two_sides_diff'] = abs(bl['se_est'] - bl['se_true'])
        out['blind'] = bl
        out['comp'] = composition50(sc.st, split, qmap, wmap, B)
        if split == '7-2x' and tuple(f[0]) == ('mod', 0):
            a6 = {}
            for sel in (False, True):
                r = X.arm_bytes(sc.st, qmap, wmap, E.P0, 'messages', sel)
                a6['selective' if sel else 'plain'] = dict(bytes=r['bytes'], n_frames=r['n_frames'])
            out['a6'] = a6
    out['seconds'] = time.perf_counter() - t0
    return out


def state_job(args):
    d, noise, cfg = args
    cm.single_thread()
    cm.torch_single()
    t0 = time.perf_counter()
    su = L5.setup50(d, noise)
    t_setup = time.perf_counter() - t0
    row = dict(d=d, noise=noise, T=su['T'], ref=su['ref'], coverage=su['coverage'], n0=su['n0'], a0=su.get('a0'),
               a0_rid=su.get('a0_rid'), acts=su.get('acts', []), ub_full_domain=su.get('ub_full_domain'),
               lib_max=su.get('lib_max'), lib_sizes=[len(l['keys']) for l in su['libs']], t_setup=t_setup, res={})
    if su['coverage'] != 'ok':
        row['seconds'] = time.perf_counter() - t0
        return row
    base = W.Base50(su)
    k = cfg['k']
    mg_all = S.power_margins(cfg['m_q'], k)
    rk = {}
    saved = {}
    for split in S.SPLITS:
        mg = mg_all[split]
        delta = np.array(cfg['delta'][split]) if isinstance(cfg['delta'][split], list) else cfg['delta'][split]
        hi = S.HIGH_IDX[split]
        tim = {}
        tt = time.perf_counter()
        tb = W.Tables50(base, split, mg)
        SE, OK, Q, cs = tb.full(su['T'], delta, su['B'])
        tim['tables'] = time.perf_counter() - tt
        tt = time.perf_counter()
        Kb = W.bills(su, split)
        tim['bills'] = time.perf_counter() - tt
        tt = time.perf_counter()
        out, fb, diag = W.arms_list(su, SE, OK, Q, Kb, hi)
        rel = W.check_relations(out)
        tim['arms'] = time.perf_counter() - tt
        sols = {}
        for arm, s in list(out.items()) + [(arm + '_fb', s) for arm, s in fb.items()]:
            if s is not None:
                sols.setdefault(sol_id(s), s)
        if cfg.get('replay') and split == '7-1':
            a0 = su['a0']
            for q in REPLAY:
                fi = S.FAM[split].index(q)
                sols.setdefault(f'{a0},0,{fi}', W._sol(su, Kb, SE, a0, fi, replay=True))
        tt = time.perf_counter()
        ev = {sid: evaluate(base, su, split, mg, s, tb, blind=cfg.get('blind', True)) for sid, s in sols.items()}
        tim['blind'] = time.perf_counter() - tt
        online = {}
        if cfg.get('online_check', True):
            for dl in (0.0,) + W.DELTAS:
                nb = su['n0'] if dl == 0.0 else W.budget(su['n0'], dl, su['B'])
                name = 'J0' if dl == 0.0 else f'J{W.dname(dl)}'
                online[name] = W.same(W.online_J(su, tb, Kb, delta, nb), out[name])
                if dl > 0:
                    online[f'S{W.dname(dl)}'] = W.same(W.online_S(su, tb, Kb, delta, nb, hi), out[f'S{W.dname(dl)}'])
        rk[split] = dict(arms=out, fb=fb, diag=diag, rel=rel, evals=ev, online_match=online, timing=tim,
                         n_local=tb.n_eval, n_q_feasible=int(Q.sum()),
                         delta=list(map(float, delta)) if np.ndim(delta) else float(delta),
                         Kb=Kb.tolist(), SE=SE.tolist(), OK=OK.tolist())
        if cfg.get('save_tables'):
            ks = sorted(tb.cache)
            saved[f'{split}_keys'] = np.array(ks, np.int64)
            saved[f'{split}_vals'] = np.array([tb.cache[x] for x in ks], float)
    row['res'][f'k{k}'] = rk
    if cfg.get('save_tables'):
        np.savez_compressed(cfg['out_dir'] + f'/tables/{d}_{noise}.npz', **saved)
    row['seconds'] = time.perf_counter() - t0
    return row


# ---------------------------------------------------------------- 计时

def timing_job(args):
    d, noise, cfg = args
    cm.single_thread()
    cm.torch_single()
    t0 = time.perf_counter()
    su = L5.setup50(d, noise)
    t_input = time.perf_counter() - t0
    row = dict(d=d, noise=noise, coverage=su['coverage'], t_input=t_input, res={})
    if su['coverage'] != 'ok':
        return row
    mg_all = S.power_margins(cfg['m_q'], cfg['k'])
    for split in S.SPLITS:
        mg = mg_all[split]
        delta = np.array(cfg['delta'][split]) if isinstance(cfg['delta'][split], list) else cfg['delta'][split]
        hi = S.HIGH_IDX[split]
        tt = time.perf_counter()
        Kb = W.bills(su, split)
        t_bills = time.perf_counter() - tt
        nb = W.budget(su['n0'], 1.0, su['B'])
        r = dict(t_bills=t_bills)
        for name in ('S1', 'J1', 'ref'):
            base = W.Base50(su)
            tt = time.perf_counter()
            st0 = base.view(su['a0'])
            st0.layer_grid('sel')
            for i in range(C.N_POW):
                st0.layer_grid('pow', i)
            st0.layer_grid('chk')
            t_grid = time.perf_counter() - tt
            tb = W.Tables50(base, split, mg)
            tt = time.perf_counter()
            if name == 'S1':
                sol = W.online_S(su, tb, Kb, delta, nb, hi)
            elif name == 'J1':
                sol = W.online_J(su, tb, Kb, delta, nb)
            else:
                SE, OK, Q, cs = tb.full(su['T'], delta, su['B'])
                out, fb, diag = W.arms_list(su, SE, OK, Q, Kb, hi)
                sol, sol_s = out['J1'], out['S1']
            t_solve = time.perf_counter() - tt
            t_out = 0.0
            if sol is not None:
                f = S.FAM[split][sol['f']]
                qmap, wmap = W.qw50(split, f, su['B'])
                sc = base.score(sol['i'], split, mg)
                cs_ = [tb.get(g, key, sol['f'])[0] for g, key in enumerate(su['acts'][sol['i']]['keys'])]
                tt = time.perf_counter()
                import diag3 as Dg
                Dg.final_frames(sc, dict(qmap=qmap, wmap=wmap, c=cs_), False)
                t_out = time.perf_counter() - tt
            r[name] = dict(t_grid=t_grid, t_solve=t_solve, t_out=t_out, n_local=tb.n_eval,
                           e2e=t_input + t_grid + t_bills + t_solve + t_out,
                           sol=None if sol is None else dict(i=int(sol['i']), f=int(sol['f']), bill=int(sol['bill'])))
            if name == 'ref':
                r['ref']['sol_S1'] = None if sol_s is None else dict(i=int(sol_s['i']), f=int(sol_s['f']), bill=int(sol_s['bill']))
        r['match_J1'] = _eq(r['J1']['sol'], r['ref']['sol'])
        r['match_S1'] = _eq(r['S1']['sol'], r['ref']['sol_S1'])
        row['res'][split] = r
    row['seconds'] = time.perf_counter() - t0
    return row


def _eq(a, b):
    if a is None or b is None:
        return a is None and b is None
    return (a['i'], a['f'], a['bill']) == (b['i'], b['f'], b['bill'])


# ---------------------------------------------------------------- 校准规则

def cal_rule(rows, k):
    kk = f'k{k}'
    viol = dict(arms=0, n_arms=0, replay=0, n_replay=0, max_ratio=0.0)
    per = {'7-1': [], '7-2x': []}
    grp = {g: [] for g in GROUPS}
    for r in rows:
        if r['coverage'] != 'ok':
            continue
        for split in S.SPLITS:
            x = r['res'][kk][split]
            sel = {sol_id(s) for s in x['arms'].values() if s is not None}
            for sid, ev in x['evals'].items():
                pm = ev['blind']['power_max_ratio']
                viol['max_ratio'] = max(viol['max_ratio'], pm)
                a, _, fi = (int(t) for t in sid.split(','))
                if sid in sel:
                    viol['n_arms'] += 1
                    viol['arms'] += int(pm > 1 + 1e-6)
                if split == '7-1' and a == r['a0'] and tuple(S.FAM[split][fi]) in REPLAY:
                    viol['n_replay'] += 1
                    viol['replay'] += int(pm > 1 + 1e-6)
            mx, mg_ = None, {}
            for s in x['arms'].values():
                if s is None:
                    continue
                ev = x['evals'][sol_id(s)]
                gap = max(0.0, (s['se_sel'] - ev['blind']['se_est']) / r['T'])
                mx = gap if mx is None else max(mx, gap)
                if split == '7-1':
                    g = group_of(S.FAM[split][s['f']])
                    mg_[g] = max(mg_.get(g, 0.0), gap)
            if mx is not None:
                per[split].append(mx)
            for g, v in mg_.items():
                grp[g].append(v)
    overall = {sp: float(np.quantile(v, 0.99)) if v else 0.0 for sp, v in per.items()}
    dg = {g: (float(np.quantile(v, 0.99)) if len(v) >= 20 else overall['7-1']) for g, v in grp.items()}
    vec = [dg[group_of(f)] for f in S.FAM['7-1']]
    stats = dict(overall={sp: dict(n=len(v), q50=float(np.quantile(v, 0.5)) if v else None, max=float(max(v)) if v else None,
                                   q99=overall[sp], p_true_q99_above_max=0.99 ** len(v)) for sp, v in per.items()},
                 groups={g: dict(n=len(v), q50=float(np.quantile(v, 0.5)) if v else None, max=float(max(v)) if v else None,
                                 q99=float(np.quantile(v, 0.99)) if v else None, used='q99' if len(v) >= 20 else 'overall',
                                 p_true_q99_above_max=0.99 ** len(v)) for g, v in grp.items()})
    ok = viol['arms'] == 0 and viol['replay'] == 0
    return dict(k=k, power_ok=ok, violations=viol, delta={'7-1': vec, '7-2x': overall['7-2x']}, delta_group=dg,
                delta_overall=overall, stats=stats)


# ---------------------------------------------------------------- 主程序

def run_states(run, items, cfg, workers, label, fn=state_job):
    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(fn, [(d, n, cfg) for d, n in items], chunksize=1)):
            rows.append(r)
            if (i + 1) % 16 == 0 or i + 1 == len(items):
                run.log(f'{label} {i + 1}/{len(items)}，{time.perf_counter() - t0:.0f} s')
    return rows, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=('pilot', 'cal', 'test', 'timing'), required=True)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--k', type=float, default=3.0)
    ap.add_argument('--cal', default=None)
    ap.add_argument('--reduced', action='store_true')
    ap.add_argument('--n-timing', type=int, default=24)
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    run = cm.Run(dict(pilot='m4w_pilot', cal='m4w_cal', test='m4w_test', timing='m4w_timing')[a.phase], vars(a), tag=a.tag)
    m_q = json.loads(V1R.read_text())['margins']
    (run.dir / 'tables').mkdir(exist_ok=True)
    if a.phase in ('pilot', 'cal'):
        lays = LAYOUTS[a.phase]
        items = [(d, n) for d in lays for n in NOISES]
        cfg = dict(k=a.k, m_q=m_q, delta={'7-1': 0.0, '7-2x': 0.0}, blind=True, replay=True, save_tables=True,
                   out_dir=str(run.dir), online_check=(a.phase == 'pilot'))
        rows, wall = run_states(run, items, cfg, a.workers, a.phase)
        run.save_json('rows.json', dict(rows=rows, k=a.k, layouts=lays, wall_s=wall))
        if a.phase == 'pilot':
            sec = [r['seconds'] for r in rows]
            est = dict(per_state_mean=float(np.mean(sec)), per_state_max=float(np.max(sec)), wall_s=wall,
                       test_96_wall_min=float(np.mean(sec)) * 96 / 16 / 60 * 1.1,
                       test_48_wall_min=float(np.mean(sec)) * 48 / 16 / 60 * 1.1,
                       cal_48_wall_min=float(np.mean(sec)) * 48 / 16 / 60 * 1.1)
            run.save_json('estimate.json', est)
            run.log('先导估时', est)
        else:
            rule = cal_rule(rows, a.k)
            rule.update(m_q=m_q, n_states=len(rows), coverage={c: sum(1 for r in rows if r['coverage'] == c)
                                                             for c in {r['coverage'] for r in rows}}, wall_s=wall)
            run.save_json('cal50w.json', rule)
            run.log('校准', json.dumps(dict(k=a.k, power_ok=rule['power_ok'], viol=rule['violations'], delta_group=rule['delta_group'],
                                           delta_overall=rule['delta_overall']), ensure_ascii=False))
        run.finish(True)
        return
    cal = json.loads((cm.RESULTS_DIR / a.cal / 'cal50w.json').read_text())
    lays = LAYOUTS['test_reduced'] if a.reduced else LAYOUTS['test']
    items = [(d, n) for d in lays for n in NOISES]
    if a.phase == 'test':
        cfg = dict(k=cal['k'], m_q=cal['m_q'], delta=cal['delta'], blind=True, replay=False, save_tables=True,
                   out_dir=str(run.dir), online_check=True)
        rows, wall = run_states(run, items, cfg, a.workers, 'test')
        run.save_json('rows.json', dict(rows=rows, cal=a.cal, k=cal['k'], delta=cal['delta'], layouts=lays, wall_s=wall))
        run.log('完成', len(rows), f'{wall:.0f} s')
        run.finish(True)
        return
    rng = np.random.default_rng(7)
    pick = [items[i] for i in sorted(rng.choice(len(items), size=min(a.n_timing, len(items)), replace=False))]
    cfg = dict(k=cal['k'], m_q=cal['m_q'], delta=cal['delta'])
    rows, wall = run_states(run, pick, cfg, a.workers, 'timing', fn=timing_job)
    run.save_json('rows.json', dict(rows=rows, cal=a.cal, picked=pick, wall_s=wall))
    run.finish(True)


if __name__ == '__main__':
    main()
