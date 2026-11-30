"""M2-V1：对 M2-E1/E3 的胜出解做独立抽查（不调用 zf2/methods2 的打分；只用 env2 生成同一信道）。

对每个抽查状态与方法：把保存的掩码解码为天线集合，按 np.linalg.pinv 与显式 UE 循环重算
  W̃ = pinv(Ĥ_{g,0,S})，c² = P_max / max_j Σ_u |W̃_ju|²，W = c W̃；逐天线功率 ≤ P_max、总功率 ≤ |S| P_max；
  每个 PRB b：G = Ĥ_b[:, S] W（估计）与 H_b[:, S] W（真实），r_b = Σ_u log₂(1 + |G_uu|² / (Σ_{v≠u} |G_uv|² + σ²))；
  与保存的 est/true（每 PRB 平均）对比，检查成本 Σ_g n_g |S_g|、估计侧达标 Σ r_b ≥ B·T、候选评估数 ≤ 预算。
规模格另对少数状态独立重算 T（整 RU 全枚举，pinv 逐掩码）并重测端到端时延（GNN、ru_beam、greedy_back）。
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import common2 as cm
import env2

SEEDS = (17, 37, 71)
SMALL = {'main': dict(M=16, K=4, U=4, B=4, P=2, eps=0.0), 'prg1': dict(M=16, K=4, U=4, B=4, P=1, eps=0.0),
         'prg4': dict(M=16, K=4, U=4, B=4, P=4, eps=0.0), 'eps10': dict(M=16, K=4, U=4, B=4, P=2, eps=0.1),
         'k2': dict(M=16, K=2, U=4, B=4, P=2, eps=0.0), 'u8': dict(M=16, K=4, U=8, B=4, P=2, eps=0.0)}
SCALE = {'n32': dict(M=32, K=4, U=4, B=4, P=2, eps=0.0), 'n64': dict(M=64, K=4, U=4, B=4, P=2, eps=0.0),
         'combo': dict(M=64, K=8, U=6, B=4, P=2, eps=0.0)}


def key_to_set(key, M):
    k = int(key) % (1 << 64)                     # int64 补码（M = 64 时最高位）
    return np.array([(k >> j) & 1 for j in range(M)], bool)


def independent(Hh_g, H_g, S, P, s2):
    H0 = Hh_g[0][:, S]
    Wt = np.linalg.pinv(H0)
    q = np.sum(np.abs(Wt) ** 2, axis=1)
    W = np.sqrt(P / q.max()) * Wt
    pw = np.sum(np.abs(W) ** 2, axis=1)
    U = H0.shape[0]
    est = tru = 0.0
    for b in range(Hh_g.shape[0]):
        for Hx, which in ((Hh_g[b], 'e'), (H_g[b], 't')):
            G = Hx[:, S] @ W
            r = 0.0
            for u in range(U):
                I = sum(abs(G[u, v]) ** 2 for v in range(U) if v != u)
                r += np.log2(1 + abs(G[u, u]) ** 2 / (I + s2))
            if which == 'e':
                est += r
            else:
                tru += r
    return est, tru, pw.max() / P, pw.sum() / (S.sum() * P), np.abs(H0 @ W - np.sqrt(P / q.max()) * np.eye(U)).max()


def check_state(Dd, groups, masks, P, s2, saved_est, saved_true, T, B):
    est = tru = 0.0
    cost = 0
    pmax = ptot = zres = 0.0
    for g, S in zip(groups, masks):
        e, t, pm, pt, zr = independent(Dd['Hh'][g], Dd['H'][g], S, P, s2)
        est, tru, cost = est + e, tru + t, cost + len(g) * int(S.sum())
        pmax, ptot, zres = max(pmax, pm), max(ptot, pt), max(zres, zr)
    return dict(est_err=abs(est / B - saved_est), true_err=abs(tru / B - saved_true), est_ok=bool(est / B >= T - 1e-9),
                pmax_over=pmax, ptot_over=ptot, zf_resid=zres, cost=cost)


def ru_T(Dd, groups, M, K, U, P, s2, B):
    N = M // K
    ref = 0.0
    for g in groups:
        best = -np.inf
        for k in range(1, 2 ** N):
            S = np.repeat(((k >> np.arange(N)) & 1).astype(bool), K)
            if S.sum() < U:
                continue
            H0 = Dd['Hh'][g][0][:, S]
            if np.linalg.matrix_rank(H0) < U:
                continue
            best = max(best, independent(Dd['Hh'][g], Dd['H'][g], S, P, s2)[0])
        ref += best
    return 0.98 * ref / B


def main():
    cm.single_thread()
    ap = argparse.ArgumentParser()
    ap.add_argument('--exact', required=True)
    ap.add_argument('--eval', required=True)
    ap.add_argument('--models', required=True)
    ap.add_argument('--n-small', type=int, default=30)
    ap.add_argument('--n-scale', type=int, default=12)
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    run = cm.Run('m2_verify', vars(a), tag=a.tag)
    rows = {(r['cell'], r['d']): r for r in json.loads((Path(a.exact) / 'rows.json').read_text())}
    small = json.loads((Path(a.eval) / 'small.json').read_text())
    scale = json.loads((Path(a.eval) / 'scale.json').read_text())
    rng = np.random.default_rng(20261129)
    worst = {}
    recs = []

    def upd(tag, c, extra=None):
        w = worst.setdefault(tag, dict(n=0, est_err=0.0, true_err=0.0, est_fail=0, pmax_over=0.0, ptot_over=0.0,
                                       zf_resid=0.0, cost_mismatch=0, budget_over=0))
        w['n'] += 1
        for k in ('est_err', 'true_err', 'pmax_over', 'ptot_over', 'zf_resid'):
            w[k] = max(w[k], float(c[k]))
        w['est_fail'] += int(not c['est_ok'])
        w['cost_mismatch'] += int(c.get('cost_mismatch', 0))
        if extra:
            w['budget_over'] += int(extra)

    for cell, c in SMALL.items():
        ds = rng.choice(np.arange(500, 700), a.n_small, replace=False)
        groups = env2.prgs(c['B'], c['P'])
        for d in ds:
            Dd = env2.drop(int(d), c['M'], c['K'], c['U'], c['B'], c['eps'])
            n = str(rng.choice([-90, -80, -70, -60, -50]))
            v = rows[(cell, int(d))]['res'][n]
            s2 = env2.noise_mw(int(n))
            for m in ('exact', 'greedy_back', 'ru_count'):
                x = v[m]
                if not x.get('found'):
                    continue
                masks = [key_to_set(k, c['M']) for k in x['masks']]
                r = check_state(Dd, groups, masks, env2.P_MAX, s2, x['est'], x['true'], v['T'], c['B'])
                r['cost_mismatch'] = int(abs(r['cost'] / c['B'] - x['ant_per_prb']) > 1e-9)
                upd(f'{cell}|{m}', r)
            for s in SEEDS:
                x = small[f'{cell}|{int(d)}'][n][f'gnn_s{s}']
                if not x['found']:
                    continue
                masks = [key_to_set(k, c['M']) for k in x['masks']]
                r = check_state(Dd, groups, masks, env2.P_MAX, s2, x['est'] / c['B'], x['true'] / c['B'], v['T'], c['B'])
                r['cost_mismatch'] = int(r['cost'] != x['cost'])
                budget = len(groups) * 4 * (c['M'] - c['U'] + 1)
                upd(f'{cell}|gnn', r, x['evals'] > budget)
                recs.append(dict(cell=cell, d=int(d), noise=int(n), seed=s, **{k: (float(v_) if not isinstance(v_, bool) else v_)
                                                                             for k, v_ in r.items()}))
    t_checks = []
    for cell, c in SCALE.items():
        groups = env2.prgs(c['B'], c['P'])
        ds = rng.choice(np.arange(500, 700), a.n_scale, replace=False)
        for i, d in enumerate(ds):
            Dd = env2.drop(int(d), c['M'], c['K'], c['U'], c['B'], c['eps'])
            R = scale[f'{cell}|{int(d)}']
            n = str(rng.choice(sorted(R.keys(), key=int)))
            v = R[n]
            s2 = env2.noise_mw(int(n))
            if i < (2 if cell == 'n64' else 4):
                t0 = time.perf_counter()
                Tind = ru_T(Dd, groups, c['M'], c['K'], c['U'], env2.P_MAX, s2, c['B'])
                t_checks.append(dict(cell=cell, d=int(d), noise=int(n), T_saved=v['T'], T_ind=Tind,
                                     rel_err=abs(Tind - v['T']) / v['T'], seconds=time.perf_counter() - t0))
            for m in ('greedy_back', 'ru_beam', 'ru_level', 'gnn_s17', 'gnn_s37', 'gnn_s71'):
                x = v[m]
                if not x['found']:
                    continue
                if m.startswith('gnn'):
                    masks = [key_to_set(k, c['M']) for k in x['masks']]
                else:
                    masks = []
                    for idx in x['masks']:
                        S = np.zeros(c['M'], bool)
                        S[idx] = True
                        masks.append(S)
                r = check_state(Dd, groups, masks, env2.P_MAX, s2, x['est'] / c['B'], x['true'] / c['B'], v['T'], c['B'])
                r['cost_mismatch'] = int(r['cost'] != x['cost'])
                budget = len(groups) * 4 * (c['M'] - c['U'] + 1) if m.startswith('gnn') else None
                upd(f"{cell}|{m.split('_s')[0] if m.startswith('gnn') else m}", r,
                    (x['evals'] > budget) if budget else None)
    # 端到端时延复测（单线程，一次一个状态，与 eval2.timing_job 同一函数路径）
    import eval2 as E
    import gnn2 as G
    import methods2 as mt
    import zf2
    ms = E.models(a.models)
    timing = {}
    for cell in ('n32', 'n64'):
        c = SCALE[cell]
        groups = env2.prgs(c['B'], c['P'])
        T_ = {'gnn': [], 'ru_beam': [], 'greedy_back': []}
        for d in range(500, 510):
            Dd = env2.drop(d, c['M'], c['K'], c['U'], c['B'], c['eps'])
            s2 = env2.noise_mw(-70)
            ru = mt.ru_level_masks(c['M'], c['K'], c['U'])
            tgt = 0.98 * sum(zf2.eval_masks(Dd['Hh'][g], Dd['H'][g], ru, env2.P_MAX, [s2])[0].max() for g in groups)
            t0 = time.perf_counter()
            G.decode_state(ms[('gnn', 17)], Dd['Hh'], Dd['H'], groups, c['K'], c['U'], env2.P_MAX, s2, tgt)
            T_['gnn'].append((time.perf_counter() - t0) * 1e3)
            for name in ('ru_beam', 'greedy_back'):
                t0 = time.perf_counter()
                opts = []
                for g in groups:
                    sc = mt.PRGScorer(Dd['Hh'][g], Dd['H'][g], env2.P_MAX, s2)
                    mk = mt.ru_beam(sc, Dd['Hh'][g], c['K'], c['U'], 16) if name == 'ru_beam' else mt.greedy_back(sc, c['M'], c['U'])
                    opts.append(mt.options_from(sc, mk, len(g)))
                mt.solve_state(opts, tgt)
                T_[name].append((time.perf_counter() - t0) * 1e3)
        timing[cell] = {k: dict(p50_ms=float(np.median(v)), max_ms=float(np.max(v)), n=len(v)) for k, v in T_.items()}
    out = dict(worst=worst, T_checks=t_checks, retiming=timing, gnn_records=recs)
    run.save_json('verify.json', out)
    for k, w in worst.items():
        run.log(k, w)
    for t in t_checks:
        run.log('T', t)
    run.log('retiming', timing)
    ok = all(w['est_err'] < 1e-8 and w['true_err'] < 1e-8 and w['est_fail'] == 0 and w['pmax_over'] <= 1 + 1e-9
             and w['ptot_over'] <= 1 + 1e-9 and w['cost_mismatch'] == 0 and w['budget_over'] == 0 for w in worst.values()) \
        and all(t['rel_err'] < 1e-9 for t in t_checks)
    run.log('all_pass', ok)
    run.finish(ok)


if __name__ == '__main__':
    main()
