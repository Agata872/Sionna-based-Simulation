"""M4-C1b / M4-E1b：7-1 按位宽组的选码裕度（校准诊断；任务书 tasks/brief_M4_01_review.md）。

--phase cal（M4-C1b）：只读 M4-C1 的原始行（冻结 k 下 δ = 0 初版各臂入选解，不含回退与重放）。按配置位宽分组
  ≤5、6–8、≥9；每个状态在每组内取入选解 max(0, (SE_选码 − SE_复核,估计侧)/T) 的最大值，再对组内有入选解的状态取 99% 分位；
  组内状态 < 20 时沿用 M4-C1 的公共值。7-2x 沿用 M4-C1。写 cal4b.json（7-1 为按配置的裕度向量）。
--phase test（M4-E1b）：只读 M4-E1 冻结的局部表（tables/*.npz）与行；逐状态重建候选库并与 M4-E1 核对；
  7-1 用按配置的裕度重选全部臂（枚举与在线求解同一门限），新入选解整状态直算核对并盲测；
  7-2x 用原裕度重选，与 M4-E1 逐臂核对一致后只读复用其盲测。输出与 M4-E1 同结构的 rows.json，供 summ4 汇总。
"""

import argparse
import copy
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import common4 as cm
import arms4 as A
import bill4 as Bl
import exp4 as X4
import lib4 as Lb
import score4 as S

MIN_STATES = 20
GROUP_NAMES = ('le5', '6to8', 'ge9')


def group_of(q):
    w = int(q[1])
    return 'le5' if w <= 5 else ('6to8' if w <= 8 else 'ge9')


def phase_cal(a, run):
    C1 = cm.RESULTS_DIR / a.cal
    cal = json.loads((C1 / 'cal4.json').read_text())
    rows = json.loads((C1 / 'rows.json').read_text())
    k = f"k{cal['k']}"
    common = cal['delta']['7-1']
    per = {g: [] for g in GROUP_NAMES}
    who = {g: [] for g in GROUP_NAMES}
    for r in rows:
        if r['coverage'] != 'ok':
            continue
        x = r['res'][k]['7-1']
        best = {}
        for arm, s in x['arms'].items():
            if s is None:
                continue
            ev = x['evals'][X4.sol_id(s)]
            g = group_of(S.FAM['7-1'][s['f']])
            v = max(0.0, (s['se_sel'] - ev['blind']['se_est']) / r['T'])
            if g not in best or v > best[g][0]:
                best[g] = (v, arm, r['d'], r['noise'], r['T'], str(S.FAM['7-1'][s['f']]))
        for g, b in best.items():
            per[g].append(b[0])
            who[g].append(b)
    delta_g, stats = {}, {}
    for g in GROUP_NAMES:
        v = np.array(per[g])
        n = len(v)
        q99 = float(np.quantile(v, 0.99)) if n else None
        delta_g[g] = q99 if n >= MIN_STATES else common
        top = sorted(who[g], reverse=True)[:3]
        stats[g] = dict(n_states=n, q50=float(np.quantile(v, 0.5)) if n else None, q90=float(np.quantile(v, 0.9)) if n else None,
                        q99=q99, max=float(v.max()) if n else None, used='q99' if n >= MIN_STATES else 'common',
                        top3=[dict(gap=t[0], arm=t[1], d=t[2], noise=t[3], T=t[4], cfg=t[5]) for t in top],
                        p_true_q99_above_sample_max=float(0.99 ** n) if n else None)
    vec = [float(delta_g[group_of(f)]) for f in S.FAM['7-1']]
    out = dict(k=cal['k'], m_q=cal['m_q'], delta={'7-1': vec, '7-2x': cal['delta']['7-2x']}, delta_group=delta_g, stats=stats,
               common=common, min_states=MIN_STATES,
               groups={g: [str(f) for f in S.FAM['7-1'] if group_of(f) == g] for g in GROUP_NAMES}, source=a.cal,
               n_cal_states=sum(1 for r in rows if r['coverage'] == 'ok'),
               p_true_q99_above_sample_max_common=float(0.99 ** sum(1 for r in rows if r['coverage'] == 'ok')))
    run.save_json('cal4b.json', out)
    run.log('按位宽组裕度', json.dumps(dict(delta_group=delta_g, n={g: stats[g]['n_states'] for g in GROUP_NAMES}), ensure_ascii=False))


def test_job(args):
    e1, cfg = args
    cm.single_thread()
    cm.torch_single()
    t0 = time.perf_counter()
    row = {k: v for k, v in e1.items() if k != 'res'}
    row['res'] = {}
    if e1['coverage'] != 'ok':
        row['seconds'] = time.perf_counter() - t0
        return row
    d, noise = e1['d'], e1['noise']
    su = Lb.setup(d, noise)
    lib_ok = [list(map(int, l['keys'])) for l in su['lib']] == [list(map(int, l['keys'])) for l in e1['lib']] and \
        su['n0'] == e1['n0'] and abs(su['T'] - e1['T']) == 0.0
    t = np.load(cfg['tables_dir'] + f'/{d}_{noise}.npz')
    k = f"k{cfg['k']}"
    base = S.Base(su)
    mg_all = S.power_margins(cfg['m_q'], cfg['k'])
    rk = {}
    for split in S.SPLITS:
        tab = {nm: [t[f'{k}_{split}_g{g}_{nm}'] for g in range(2)] for nm in ('c', 'ok', 'r', 'v')}
        Kb = Bl.state_bills(su['lib'], split, np.array(cfg['bill'][split]))
        delta = np.array(cfg['delta'][split]) if split == '7-1' else cfg['delta'][split]
        out, fb, diag = A.arms_split(su, tab, Kb, delta, S.HIGH_IDX[split])
        rel = A.check_relations(out, su)
        lz = X4._TabLazy(tab)
        online = {}
        for dl in (0.0,) + A.DELTAS:
            nb = su['n0'] if dl == 0.0 else A.budget(su['n0'], dl)
            name = 'J0' if dl == 0.0 else f'J{A.dname(dl)}'
            online[name] = X4._same(A.online_J(su, lz, Kb, delta, nb), out[name])
            if dl > 0:
                online[f'S{A.dname(dl)}'] = X4._same(A.online_S(su, lz, Kb, delta, nb, S.HIGH_IDX[split]), out[f'S{A.dname(dl)}'])
        if split == '7-2x':
            e = e1['res'][k][split]
            same = all(X4._same(out[a], e['arms'][a]) for a in A.ARMS)
            rk[split] = copy.deepcopy(e)
            rk[split].update(e1_consistent=same, online_match_e1b=online)
            continue
        sols = {}
        for arm, s in list(out.items()) + [(arm + '_fb', s) for arm, s in fb.items()]:
            if s is not None:
                sols.setdefault(X4.sol_id(s), s)
        ev = {sid: X4.evaluate(base, su, split, mg_all[split], s, tab) for sid, s in sols.items()}
        rk[split] = dict(arms=out, fb=fb, diag=diag, rel=rel, evals=ev, online_match=online,
                         n_q_feasible=int(A.q_matrix(su, tab, delta)[1].sum()), delta=list(map(float, delta)),
                         same_as_e1={a: X4._same(out[a], e1['res'][k][split]['arms'][a]) for a in A.ARMS})
    row['res'][k] = rk
    row['lib_consistent'] = bool(lib_ok)
    row['seconds'] = time.perf_counter() - t0
    return row


def phase_test(a, run):
    E1 = cm.RESULTS_DIR / a.test
    T = json.loads((E1 / 'rows.json').read_text())
    c4b = json.loads((cm.RESULTS_DIR / a.calgrp / 'cal4b.json').read_text())
    if c4b['k'] != T['k'] or c4b['delta']['7-2x'] != T['delta']['7-2x']:
        raise ValueError('M4-C1b 与 M4-E1 的 k 或 7-2x 裕度不一致')
    bill = json.loads((E1 / 'bill_tables.json').read_text())['tables']
    cfg = dict(k=T['k'], m_q=c4b['m_q'], delta=c4b['delta'], bill=bill, tables_dir=str(E1 / 'tables'))
    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(test_job, [(e1, cfg) for e1 in T['rows']], chunksize=1)):
            rows.append(r)
            if (i + 1) % 32 == 0 or i + 1 == len(T['rows']):
                run.log(f'{i + 1}/{len(T["rows"])}，{time.perf_counter() - t0:.0f} s')
    run.save_json('rows.json', dict(rows=rows, cal=a.calgrp, test=a.test, k=T['k'], delta=c4b['delta'], layouts=T['layouts'],
                                    wall_s=time.perf_counter() - t0, diagnostic='M4-E1b'))
    ok = [r for r in rows if r['coverage'] == 'ok']
    run.log('完成', dict(n=len(rows), lib_consistent=sum(r['lib_consistent'] for r in ok), n_ok=len(ok),
                       e1_consistent_72=sum(r['res'][f"k{T['k']}"]['7-2x']['e1_consistent'] for r in ok)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=('cal', 'test'), required=True)
    ap.add_argument('--cal', default='m4_cal_20261130')
    ap.add_argument('--calgrp', default='m4_calgrp_20261130')
    ap.add_argument('--test', default='m4_test_20261130')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    run = cm.Run('m4_calgrp' if a.phase == 'cal' else 'm4_testgrp', vars(a), tag=a.tag)
    (phase_cal if a.phase == 'cal' else phase_test)(a, run)
    run.finish(True)


if __name__ == '__main__':
    main()
