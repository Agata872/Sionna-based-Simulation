"""M3-C1：分支定界证书的适用域核查（4 PRB，M3-E1 的打分设置）。

候选域 D_f：两 PRG 候选对中，候选打分的 SE 之和 ≥ B·T·(1 + δ) 且候选功率可行者（exp3.search 的预筛）。
真实可行域 D_true：缩小族全部组合逐个按部署规则精算（初始缩放 c₀ → 冻结功率样本复核、必要时收缩 → 选码样本 SE），
SE ≥ T·(1 + δ_组合) 且功率可行。δ 的定义与 exp3.search 相同（各 PRG 所用配置对的相对裕度取最大）。
报告 |D_f \\ D_true|、|D_true \\ D_f|、两边最优字节与分支定界的解。
"""

import argparse
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import cand3 as C
import common3 as cm
import exp3 as E

FAM = {'7-1': [('bfp', 5), ('bfp', 7), ('bfp', 9), ('fx', 16)],
       '7-2x': ([('mod', 0), ('bfp', 5), ('bfp', 9)], [('bfp', 9), ('bfp', 5), ('fx', 16)])}


def load_cal():
    cal = json.loads((cm.RESULTS_DIR / 'm3_val1r_20261129' / 'calibration.json').read_text())
    margins = {s: dict(cal['margins'][s], __rho__=cal['rho'][s]) for s in cal['margins']}
    return margins, cal['se_margins']


def combo_delta(sc, split, q, w):
    vals = [0.0]
    for g in range(2):
        qs = q[2 * g:2 * g + 2]
        if split == '7-1':
            vals += [sc.se_margin.get(str(x), 0.0) for x in qs]
        else:
            vals += [sc.se_margin.get(str((x, w[g])), 0.0) for x in qs]
    return max(vals)


def job(args):
    item, splits = args
    cm.single_thread()
    import torch
    torch.set_num_threads(1)
    margins, se_m = load_cal()
    st = C.State(item['layout'], item['noise'], [np.array([(int(k) >> j) & 1 for j in range(C.M)], bool) for k in item['masks']],
                 item['T'])
    T = st.T
    out = dict(layout=item['layout'], noise=item['noise'], subset=item['subset'])
    for split in splits:
        sc = E.Score(st, split, margins[split], se_m[split])
        led = E.Ledger(st, split, E.P0)
        fam = FAM[split]
        t0 = time.perf_counter()
        ca = [E.prg_candidates(sc, g, fam=fam) for g in range(2)]
        bb, info = E.search(sc, led, ca, T)
        t_bb = time.perf_counter() - t0
        # 候选域 D_f
        Df = set()
        for a0 in ca[0]:
            for a1 in ca[1]:
                d = max(a0['d'], a1['d'])
                if a0['ok'] and a1['ok'] and a0['se'] + a1['se'] >= st.B * T * (1 + d) - E.TOL:
                    key = (tuple(a0['qs']) + tuple(a1['qs']), None if split == '7-1' else (a0['w'], a1['w']))
                    Df.add(key)
        # 真实可行域 D_true（全组合精算）
        if split == '7-1':
            space = [(tuple(q), None) for q in itertools.product(fam, repeat=4)]
        else:
            space = [(tuple(q), tuple(w)) for q in itertools.product(fam[0], repeat=4) for w in itertools.product(fam[1], repeat=2)]
        t0 = time.perf_counter()
        rec = []
        for q, w in space:
            ql, wl = list(q), (None if w is None else list(w))
            byt = int(led.bytes(ql, wl))
            cs0 = []
            for g in range(2):
                qs = ql[2 * g:2 * g + 2]
                cs0.append(sc.scale71(g, qs) if split == '7-1' else sc.scale72(g, qs, wl[g])[0])
            cs, se_x, okx, rs = sc.exact(ql, wl, cs0)
            d = combo_delta(sc, split, ql, wl)
            feas = bool(okx and se_x >= T * (1 + d) - E.TOL)
            shrunk = any(abs(a - b) > 1e-15 for a, b in zip(cs, cs0))
            rec.append(dict(q=ql, w=wl, bytes=byt, se=float(se_x), ok=bool(okx), feas=feas, delta=d, shrunk=bool(shrunk),
                            in_Df=(q, w) in Df))
        t_ex = time.perf_counter() - t0
        tru = [x for x in rec if x['feas']]
        best_true = min(tru, key=lambda x: x['bytes']) if tru else None
        miss = [x for x in rec if x['feas'] and not x['in_Df']]
        false = [x for x in rec if x['in_Df'] and not x['feas']]
        best_Df_true = min([x for x in tru if x['in_Df']], key=lambda x: x['bytes']) if any(x['in_Df'] for x in tru) else None
        out[split] = dict(
            n_space=len(space), n_Df=len(Df), n_true=len(tru), n_missed=len(miss), n_false=len(false),
            n_shrunk=sum(x['shrunk'] for x in rec), n_shrunk_feasible=sum(x['shrunk'] and x['feas'] for x in rec),
            bb_bytes=None if bb is None else int(bb['bytes']), bb_cfg=None if bb is None else [bb['qmap'], bb['wmap']],
            true_opt_bytes=None if best_true is None else best_true['bytes'],
            true_opt_cfg=None if best_true is None else [best_true['q'], best_true['w']],
            true_opt_in_Df=None if best_true is None else best_true['in_Df'],
            best_in_Df_and_true=None if best_Df_true is None else best_Df_true['bytes'],
            missed_cheaper_than_bb=sum(1 for x in miss if bb is not None and x['bytes'] < bb['bytes']),
            missed_examples=sorted(miss, key=lambda x: x['bytes'])[:3], false_examples=sorted(false, key=lambda x: x['bytes'])[:3],
            bb_info=info, t_bb=t_bb, t_exhaustive=t_ex)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--n-random', type=int, default=20)
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    run = cm.Run('m3_cert', vars(a), tag=a.tag)
    fz = E.load_frozen()
    items_all = {}
    for it in fz['states']:
        if not it['exact_feasible']:
            continue
        src = it['greedy_back'] if it['greedy_back']['found'] else it['exact']
        items_all[(it['layout'], it['noise_dbm'])] = dict(layout=it['layout'], noise=it['noise_dbm'], T=it['T'], masks=src['masks'])
    train = sorted(k for k in items_all if k[1] in (-90, -70, -50))
    rng = np.random.default_rng(3)
    pick = [train[i] for i in sorted(rng.choice(len(train), size=a.n_random, replace=False))]
    R = json.loads((cm.RESULTS_DIR / 'm3_test_20261129' / 'rows.json').read_text())['rows']
    rej = {sp: sorted((r['layout'], r['noise']) for r in R if (r[sp]['strategies']['per_prb'].get('info') or {}).get('n_rejected', 0) > 0)
           for sp in ('7-1', '7-2x')}
    jobs = [(dict(items_all[k], subset='random'), ('7-1', '7-2x')) for k in pick]
    for sp in ('7-1', '7-2x'):
        jobs += [(dict(items_all[k], subset=f'rejected_{sp}'), (sp,)) for k in rej[sp]]
    run.log('样本', dict(random=len(pick), rejected={sp: len(v) for sp, v in rej.items()}, jobs=len(jobs)))
    t0 = time.perf_counter()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(job, jobs, chunksize=1))
    summ = {}
    for subset in ('random', 'rejected_7-1', 'rejected_7-2x'):
        for sp in ('7-1', '7-2x'):
            v = [r[sp] for r in res if r['subset'] == subset and sp in r]
            if not v:
                continue
            summ[f'{subset}|{sp}'] = dict(
                n_states=len(v), same_opt=sum(1 for x in v if x['bb_bytes'] == x['true_opt_bytes']),
                bb_worse=sum(1 for x in v if x['bb_bytes'] is not None and x['true_opt_bytes'] is not None and x['bb_bytes'] > x['true_opt_bytes']),
                bb_none_true_exists=sum(1 for x in v if x['bb_bytes'] is None and x['true_opt_bytes'] is not None),
                max_gap_bytes=max([(x['bb_bytes'] - x['true_opt_bytes']) for x in v if x['bb_bytes'] is not None and x['true_opt_bytes'] is not None] or [0]),
                n_missed_total=sum(x['n_missed'] for x in v), n_false_total=sum(x['n_false'] for x in v),
                n_true_total=sum(x['n_true'] for x in v), n_Df_total=sum(x['n_Df'] for x in v),
                states_with_missed=sum(1 for x in v if x['n_missed'] > 0),
                missed_cheaper_than_bb=sum(x['missed_cheaper_than_bb'] for x in v),
                n_shrunk_total=sum(x['n_shrunk'] for x in v))
    run.save_json('cert_rows.json', res)
    run.save_json('cert_summary.json', summ)
    run.log('完成', len(res), f'{time.perf_counter() - t0:.0f} s', summ)
    run.finish(all(s['bb_worse'] == 0 and s['bb_none_true_exists'] == 0 for s in summ.values()))


if __name__ == '__main__':
    main()
