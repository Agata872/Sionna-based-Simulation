"""M4-01 小尺度分步、原嵌套与允许多开天线的联合（任务书 tasks/brief_M4_01.md；plan §7）。

阶段：
  --phase pilot   先导布局 800–803 × 三档噪声：完整流程（临时 k = 2、δ = 0）计时，外推校准与盲测墙钟。
  --phase cal     校准布局 820–851 × 三档：k ∈ {2, 3, 6} 各算一遍局部表与 δ = 0 的初版各臂，入选解在复核样本上算 SE、
                  在 128 slot 独立功率流上复核；另在 a0 上重放 7-1 统一 BFP9/BFP7（M3 规则）与 BFP4/6/8/10/11（扩展位宽审查）。
                  规则（运行前登记）：k = {2, 3, 6} 中，重放（BFP9/7 与扩展位宽）与各臂入选解在独立流上均无超限的最小值；
                  δ_s = 该 k 下各状态“各臂入选解 (SE_选码 − SE_复核)/T 的非负最大值”的 99% 分位（按切分）。冻结为 cal4.json。
  --phase test    测试布局 900–963（或预先固定的 900–931）× 三档：冻结 k、δ_s 下的全部臂，入选解整状态直算核对、盲测与账单分项。
  --phase timing  测试状态中按种子 7 抽 32 个：单线程端到端计时（S_1、J_1 在线求解与精确参照），并核对在线解 = 枚举解。
所有臂共用：同一候选库（lib4）、同一局部打分与整状态 Q（score4）、同一完整帧账单（bill4）。
"""

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import common4 as cm
import arms4 as A
import bill4 as Bl
import exp3 as E
import lib4 as Lb
import score4 as S

V1R = cm.RESULTS_DIR / 'm3_val1r_20261129' / 'calibration.json'
REPLAY = [('bfp', 9), ('bfp', 7), ('bfp', 4), ('bfp', 6), ('bfp', 8), ('bfp', 10), ('bfp', 11)]


def lib_summary(su):
    out = []
    for lib in su['lib']:
        out.append(dict(keys=lib['keys'], sizes=lib['sizes'], v=lib['v'], src=lib['src'], chain=lib['chain'],
                        swaps=lib['swaps']))
    return out


def evaluate(base, su, split, mg, s, tab, blind=True):
    """一个入选解：整状态直算核对局部表；盲测（复核样本 SE、128 slot 独立功率、完整序列化账本 + 反解析）；账单分项。"""
    f = S.FAM[split][s['f']]
    t0 = time.perf_counter()
    dr, sc = S.direct(base, split, mg, s['keys'][0], s['keys'][1], f)
    i, j, fi = s['i'], s['j'], s['f']
    loc_c = [float(tab['c'][0][i, fi]), float(tab['c'][1][j, fi])]
    loc_se = (tab['v'][0][i, fi] + tab['v'][1][j, fi]) / Lb.B
    loc_ok = bool(tab['ok'][0][i, fi] and tab['ok'][1][j, fi])
    out = dict(direct=dict(c_equal=loc_c == dr['c'], ok_equal=loc_ok == dr['ok'], se_diff=abs(dr['se'] - loc_se),
                           se=dr['se'], ok=dr['ok'], c=dr['c'], r=dr['r']))
    if blind:
        qmap, wmap = S.qw(split, f)
        sol = dict(qmap=qmap, wmap=wmap, c=dr['c'])
        bl = E.blind(sc, sol, su['T'])
        bl['bill_diff_full'] = int(bl['bytes_full'] - s['bill'])
        bl['bill_diff_fast'] = int(bl['bytes_fast'] - s['bill'])
        bl['two_sides_diff'] = abs(bl['se_est'] - bl['se_true'])
        out['blind'] = bl
        out['comp'] = Bl.composition(sc.st, split, qmap, wmap)
    out['seconds'] = time.perf_counter() - t0
    return out


def sol_id(s):
    return f"{s['i']},{s['j']},{s['f']}"


def state_job(args):
    d, noise, cfg = args
    cm.single_thread()
    cm.torch_single()
    t0 = time.perf_counter()
    su = Lb.setup(d, noise)
    t_setup = time.perf_counter() - t0
    gc, gk = Lb.m2_greedy_cost(su)
    row = dict(d=d, noise=noise, T=su['T'], ref=su['ref'], coverage=su['coverage'], n0=su['n0'],
               a0=None if su['a0'] is None else [int(su['lib'][0]['keys'][su['a0'][0]]), int(su['lib'][1]['keys'][su['a0'][1]])],
               a0_idx=su['a0'], n_tie=su['n_tie'], lib=lib_summary(su), m2_greedy=dict(cost=gc, keys=gk),
               ub_full_domain=su.get('ub_full_domain'), lib_max=su.get('lib_max'), t_setup=t_setup, res={})
    if su['coverage'] != 'ok':
        row['seconds'] = time.perf_counter() - t0
        return row
    base = S.Base(su)
    saved = {}
    for k in cfg['ks']:
        mg_all = S.power_margins(cfg['m_q'], k)
        rk = {}
        for split in S.SPLITS:
            mg = mg_all[split]
            tt = time.perf_counter()
            tab = S.tables(base, split, mg)
            t_tab = time.perf_counter() - tt
            tt = time.perf_counter()
            Kb = Bl.state_bills(su['lib'], split, np.array(cfg['bill'][split]))
            delta = cfg['delta'][split]
            out, fb, diag = A.arms_split(su, tab, Kb, delta, S.HIGH_IDX[split])
            rel = A.check_relations(out, su)
            t_arm = time.perf_counter() - tt
            sols = {}
            for a, s in list(out.items()) + [(a + '_fb', s) for a, s in fb.items()]:
                if s is not None:
                    sols.setdefault(sol_id(s), s)
            if cfg.get('replay') and split == '7-1':
                i0, j0 = su['a0']
                for q in REPLAY:
                    fi = S.FAM[split].index(q)
                    sols.setdefault(f'{i0},{j0},{fi}', dict(i=i0, j=j0, f=fi, keys=row['a0'], n=su['n0'],
                                                           bill=int(Kb[i0, j0, fi]),
                                                           se_sel=float((tab['v'][0][i0, fi] + tab['v'][1][j0, fi]) / Lb.B)))
            tt = time.perf_counter()
            ev = {sid: evaluate(base, su, split, mg, s, tab, blind=cfg.get('blind', True)) for sid, s in sols.items()}
            t_blind = time.perf_counter() - tt
            # 在线求解与枚举一致性（每个 Δ 的 S/J；共享已算的局部表，不计时）
            online = {}
            if cfg.get('online_check', True):
                lz = _TabLazy(tab)
                for dl in (0.0,) + A.DELTAS:
                    nb = su['n0'] if dl == 0.0 else A.budget(su['n0'], dl)
                    oj = A.online_J(su, lz, Kb, delta, nb)
                    name = 'J0' if dl == 0.0 else f'J{A.dname(dl)}'
                    online[name] = _same(oj, out[name])
                    if dl > 0:
                        os_ = A.online_S(su, lz, Kb, delta, nb, S.HIGH_IDX[split])
                        online[f'S{A.dname(dl)}'] = _same(os_, out[f'S{A.dname(dl)}'])
            rk[split] = dict(arms=out, fb=fb, diag=diag, rel=rel, evals=ev, online_match=online,
                             timing=dict(tables=t_tab, arms=t_arm, blind=t_blind),
                             n_q_feasible=int(A.q_matrix(su, tab, delta)[1].sum()), delta=delta)
            if cfg.get('save_tables'):
                for g in range(2):
                    for nm in ('c', 'ok', 'r', 'v'):
                        saved[f'k{k}_{split}_g{g}_{nm}'] = tab[nm][g]
        row['res'][f'k{k}'] = rk
    if cfg.get('save_tables'):
        np.savez_compressed(cfg['out_dir'] + f'/tables/{d}_{noise}.npz', **saved)
    row['seconds'] = time.perf_counter() - t0
    return row


class _TabLazy:
    """以完整局部表实现 LazyTable 接口（只用于一致性核对）。"""

    def __init__(self, tab):
        self.tab = tab

    def get(self, g, i, f):
        t = self.tab
        return t['c'][g][i, f], bool(t['ok'][g][i, f]), t['r'][g][i, f], t['v'][g][i, f]


def _same(a, b):
    if a is None or b is None:
        return a is None and b is None
    return (a['i'], a['j'], a['f'], a['bill']) == (b['i'], b['j'], b['f'], b['bill'])


# ---------------------------------------------------------------- 计时（在线求解）

def timing_job(args):
    d, noise, cfg = args
    cm.single_thread()
    cm.torch_single()
    t0 = time.perf_counter()
    su = Lb.setup(d, noise)
    t_input = time.perf_counter() - t0
    row = dict(d=d, noise=noise, coverage=su['coverage'], t_input=t_input, res={})
    if su['coverage'] != 'ok':
        return row
    k = cfg['k']
    mg_all = S.power_margins(cfg['m_q'], k)
    for split in S.SPLITS:
        mg = mg_all[split]
        delta = cfg['delta'][split]
        hi = S.HIGH_IDX[split]
        tabK = np.array(cfg['bill'][split])
        r = {}
        for name in ('S1', 'J1', 'ref'):
            base = S.Base(su)                                   # 各求解器独立缓存，公平计时
            tt = time.perf_counter()
            st0 = base.view(su['lib'][0]['keys'][0], su['lib'][1]['keys'][0])
            st0.layer_grid('sel')
            for i in range(16):
                st0.layer_grid('pow', i)
            st0.layer_grid('chk')
            t_grid = time.perf_counter() - tt
            tt = time.perf_counter()
            Kb = Bl.state_bills(su['lib'], split, tabK)
            nb = A.budget(su['n0'], 1.0)
            if name == 'ref':
                tab = S.tables(base, split, mg)
                out, fb, diag = A.arms_split(su, tab, Kb, delta, hi)
                sol, n_eval = out['J1'], int(sum(x.size for x in tab['done']))
                sol_s = out['S1']
            else:
                lz = S.LazyTable(base, split, mg)
                sol = A.online_S(su, lz, Kb, delta, nb, hi) if name == 'S1' else A.online_J(su, lz, Kb, delta, nb)
                n_eval = lz.n_eval
            t_solve = time.perf_counter() - tt
            t_out = 0.0
            if sol is not None:
                f = S.FAM[split][sol['f']]
                qmap, wmap = S.qw(split, f)
                tt = time.perf_counter()
                dr, sc = S.direct(base, split, mg, int(su['lib'][0]['keys'][sol['i']]), int(su['lib'][1]['keys'][sol['j']]), f)
                import diag3 as Dg
                Dg.final_frames(sc, dict(qmap=qmap, wmap=wmap, c=dr['c']), False)
                t_out = time.perf_counter() - tt
            r[name] = dict(t_grid=t_grid, t_solve=t_solve, t_out=t_out, n_eval=n_eval,
                           e2e=t_input + t_grid + t_solve + t_out,
                           sol=None if sol is None else dict(i=int(sol['i']), j=int(sol['j']), f=int(sol['f']), bill=int(sol['bill'])))
            if name == 'ref':
                r['ref']['sol_S1'] = None if sol_s is None else dict(i=sol_s['i'], j=sol_s['j'], f=sol_s['f'], bill=sol_s['bill'])
        r['match_J1'] = _same(r['J1']['sol'], r['ref']['sol'])
        r['match_S1'] = _same(r['S1']['sol'], r['ref']['sol_S1'])
        row['res'][split] = r
    row['seconds'] = time.perf_counter() - t0
    return row


# ---------------------------------------------------------------- 阶段

def bill_tables(run):
    t0 = time.perf_counter()
    tabs = {s: Bl.pattern_table(s) for s in S.SPLITS}
    run.save_json('bill_tables.json', dict(tables={s: v.tolist() for s, v in tabs.items()},
                                           fam={s: [list(map(list, f)) if s == '7-2x' else list(f) for f in S.FAM[s]]
                                                for s in S.SPLITS},
                                           seconds=time.perf_counter() - t0))
    return {s: v.tolist() for s, v in tabs.items()}


def run_states(run, items, cfg, workers, label):
    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(state_job, [(d, n, cfg) for d, n in items], chunksize=1)):
            rows.append(r)
            if (i + 1) % 16 == 0 or i + 1 == len(items):
                run.log(f'{label} {i + 1}/{len(items)}，{time.perf_counter() - t0:.0f} s')
    return rows, time.perf_counter() - t0


def cal_rule(rows, ks):
    """k 与 δ_s 的冻结规则（运行前登记于 experiments.md M4-01 冻结口径）。"""
    arms = set(A.ARMS)
    viol, stats = {}, {}
    for k in ks:
        v = dict(replay_bfp97=0, replay_ext=0, arms=0, n_replay=0, n_arms=0, max_ratio_arms=0.0, max_ratio_replay=0.0)
        for r in rows:
            if r['coverage'] != 'ok':
                continue
            rk = r['res'][f'k{k}']
            i0, j0 = r['a0_idx']
            for split in S.SPLITS:
                x = rk[split]
                sel = {A_sol_id(s) for a, s in x['arms'].items() if s is not None and a in arms}
                for sid, ev in x['evals'].items():
                    pm = ev['blind']['power_max_ratio']
                    over = pm > 1 + 1e-6
                    if split == '7-1':
                        ii, jj, fi = (int(t) for t in sid.split(','))
                        q = tuple(S.FAM[split][fi])
                        if (ii, jj) == (i0, j0) and q in REPLAY:
                            v['n_replay'] += 1
                            v['max_ratio_replay'] = max(v['max_ratio_replay'], pm)
                            if q in (('bfp', 9), ('bfp', 7)):
                                v['replay_bfp97'] += int(over)
                            else:
                                v['replay_ext'] += int(over)
                    if sid in sel:
                        v['n_arms'] += 1
                        v['arms'] += int(over)
                        v['max_ratio_arms'] = max(v['max_ratio_arms'], pm)
        viol[k] = v
    k_sel = next((k for k in ks if viol[k]['replay_bfp97'] == 0 and viol[k]['replay_ext'] == 0 and viol[k]['arms'] == 0), None)
    k_used = k_sel if k_sel is not None else max(ks)
    delta, per_state = {}, {}
    for split in S.SPLITS:
        vals = []
        for r in rows:
            if r['coverage'] != 'ok':
                continue
            x = r['res'][f'k{k_used}'][split]
            ds = []
            for a, s in x['arms'].items():
                if s is None:
                    continue
                ev = x['evals'][A_sol_id(s)]
                ds.append(max(0.0, (s['se_sel'] - ev['blind']['se_est']) / r['T']))
            if ds:
                vals.append(max(ds))
        delta[split] = float(np.quantile(vals, 0.99)) if vals else 0.0
        per_state[split] = dict(n=len(vals), q50=float(np.quantile(vals, 0.5)) if vals else None,
                                q90=float(np.quantile(vals, 0.9)) if vals else None,
                                max=float(np.max(vals)) if vals else None)
    return dict(k=k_used, k_rule_satisfied=k_sel is not None, violations={str(k): v for k, v in viol.items()},
                delta=delta, delta_stats=per_state)


def A_sol_id(s):
    return sol_id(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=('pilot', 'cal', 'test', 'timing'), required=True)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--cal', default=None, help='冻结校准目录（test/timing）')
    ap.add_argument('--reduced', action='store_true', help='测试改用预先固定的 900–931')
    ap.add_argument('--n-timing', type=int, default=32)
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    name = dict(pilot='m4_pilot', cal='m4_cal', test='m4_test', timing='m4_timing')[a.phase]
    run = cm.Run(name, vars(a), tag=a.tag)
    v1r = json.loads(V1R.read_text())
    m_q = v1r['margins']
    bill = bill_tables(run)
    (run.dir / 'tables').mkdir(exist_ok=True)
    if a.phase == 'pilot':
        items = [(d, n) for d in cm.LAYOUTS['pilot'] for n in cm.NOISES]
        cfg = dict(ks=[2.0], m_q=m_q, bill=bill, delta={'7-1': 0.0, '7-2x': 0.0}, blind=True, replay=True,
                   save_tables=True, out_dir=str(run.dir))
        rows, wall = run_states(run, items, cfg, a.workers, 'pilot')
        sec = [r['seconds'] for r in rows]
        est = dict(per_state_p50=float(np.median(sec)), per_state_max=float(np.max(sec)), per_state_mean=float(np.mean(sec)),
                   test_192_wall_min=float(np.mean(sec)) * 192 / 16 / 60 * 1.1,
                   test_96_wall_min=float(np.mean(sec)) * 96 / 16 / 60 * 1.1,
                   cal_96_x3k_wall_min=float(np.mean(sec)) * 96 * 3 / 16 / 60 * 1.1, wall_s=wall)
        run.save_json('rows.json', rows)
        run.save_json('estimate.json', est)
        run.log('先导估时', est)
        run.finish(True)
        return
    if a.phase == 'cal':
        items = [(d, n) for d in cm.LAYOUTS['cal'] for n in cm.NOISES]
        ks = [2.0, 3.0, 6.0]
        cfg = dict(ks=ks, m_q=m_q, bill=bill, delta={'7-1': 0.0, '7-2x': 0.0}, blind=True, replay=True,
                   save_tables=True, out_dir=str(run.dir), online_check=False)
        rows, wall = run_states(run, items, cfg, a.workers, 'cal')
        run.save_json('rows.json', rows)
        rule = cal_rule(rows, ks)
        cal = dict(k=rule['k'], m_q=m_q, delta=rule['delta'], rule=rule, n_states=len(rows),
                   coverage={c: sum(1 for r in rows if r['coverage'] == c) for c in {r['coverage'] for r in rows}},
                   source=dict(m_q=str(V1R.relative_to(cm.STUDY_DIR)), layouts=cm.LAYOUTS['cal'], noises=cm.NOISES),
                   wall_s=wall)
        run.save_json('cal4.json', cal)
        run.log('冻结', dict(k=cal['k'], delta=cal['delta'], ok=rule['k_rule_satisfied'], viol=rule['violations']))
        run.finish(True)
        return
    cal = json.loads((cm.RESULTS_DIR / a.cal / 'cal4.json').read_text())
    lays = cm.LAYOUTS['test_reduced'] if a.reduced else cm.LAYOUTS['test']
    if a.phase == 'test':
        items = [(d, n) for d in lays for n in cm.NOISES]
        cfg = dict(ks=[cal['k']], m_q=cal['m_q'], bill=bill, delta=cal['delta'], blind=True, replay=False,
                   save_tables=True, out_dir=str(run.dir), online_check=True)
        rows, wall = run_states(run, items, cfg, a.workers, 'test')
        run.save_json('rows.json', dict(rows=rows, cal=a.cal, k=cal['k'], delta=cal['delta'], layouts=lays, wall_s=wall))
        run.log('完成', len(rows), f'{wall:.0f} s')
        run.finish(True)
        return
    # timing
    items = [(d, n) for d in lays for n in cm.NOISES]
    rng = np.random.default_rng(7)
    pick = [items[i] for i in sorted(rng.choice(len(items), size=a.n_timing, replace=False))]
    cfg = dict(k=cal['k'], m_q=cal['m_q'], bill=bill, delta=cal['delta'])
    t0 = time.perf_counter()
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(timing_job, [(d, n, cfg) for d, n in pick], chunksize=1))
    run.save_json('rows.json', dict(rows=rows, cal=a.cal, picked=pick, wall_s=time.perf_counter() - t0))
    run.log('完成', len(rows), f'{time.perf_counter() - t0:.0f} s')
    run.finish(True)


if __name__ == '__main__':
    main()
