"""M2-D2：区分候选生成器与学习器的限制（plan §2.3“区分生成候选与打分的影响”）。只作诊断，不进入任何策略。

主单元测试布局 500–699、5 档噪声，与 GNN 同一生成器（prefix_swap，前缀加 3 种近门限替换）、同一打分器与状态级 DP：
  label_oracle：以该测试状态自身的精确标签（各尺寸估计最优掩码中含天线 j 的比例，来自 M2-E1 labels_main.npz）作分数；
                这是“完美复现标签的学习器”在此解码器下的上限，不可部署。
  label_oracle_prefix：同一分数只取前缀（U..M，无替换）。
  gnn_prefix：GNN（3 个种子）只取前缀，量化替换的贡献。
嵌套性：前 40 个测试布局，每 PRG 完整枚举，检查各尺寸 m = U..M 的估计最优掩码 S*_m 是否满足 S*_m ⊂ S*_{m+1}；
  全链嵌套意味着存在一个排序，其前缀恰为各尺寸最优（单排序前缀解码可达精确）。
失败形态解剖（读 M2-E3 small.json）：GNN 在主单元未找到的全部 (布局, 噪声, 种子) 与超额最大的 30 个状态，
  记录候选集最大估计值 / 目标，以及精确解各 PRG 掩码在 GNN 排序中的位置（是否前缀、落在前 m 名外的根数、是否在候选集）。
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import common2 as cm
import env2
import methods2 as mt
import zf2

NOISES = (-90, -80, -70, -60, -50)
M, K, U, B, P = 16, 4, 4, 4, 2
SEEDS = (17, 37, 71)


def prefixes(score):
    order = np.argsort(-np.asarray(score), kind='stable')
    masks = np.zeros((M - U + 1, M), bool)
    for i, m in enumerate(range(U, M + 1)):
        masks[i, order[:m]] = True
    return masks


def decode(Dd, groups, gen, s2, target):
    opts = []
    ev = 0
    for gi, g in enumerate(groups):
        sc = mt.PRGScorer(Dd['Hh'][g], Dd['H'][g], env2.P_MAX, s2)
        opts.append(mt.options_from(sc, gen(gi), len(g)))
        ev += sc.evals
    cost, _ = mt.solve_state(opts, target)
    return cost, ev


def job(args):
    d, lab, rows_d, model_dir, nest = args
    cm.single_thread()
    import torch
    import gnn2 as G
    import eval2 as E
    torch.set_num_threads(1)
    ms = E.models(model_dir)
    Dd = env2.drop(d, M, K, U, B, 0.0)
    groups = env2.prgs(B, P)
    out = {}
    for k, n in enumerate(NOISES):
        v = rows_d[str(n)]
        s2 = env2.noise_mw(n)
        tgt = v['T'] * B
        ex = v['exact']['ant_per_prb']
        r = {}
        c, ev = decode(Dd, groups, lambda gi: mt.prefix_swap(lab[gi, k], U, M), s2, tgt)
        r['label_oracle'] = dict(found=c is not None, excess=(c / B - ex) if c is not None else None, evals=ev)
        c, ev = decode(Dd, groups, lambda gi: prefixes(lab[gi, k]), s2, tgt)
        r['label_oracle_prefix'] = dict(found=c is not None, excess=(c / B - ex) if c is not None else None, evals=ev)
        feats = [G.features(Dd['Hh'][g], K, env2.P_MAX, s2) for g in groups]
        for s in SEEDS:
            with torch.no_grad():
                lg = ms[('gnn', s)](*G.batch(feats), K).numpy()
            c, ev = decode(Dd, groups, lambda gi: prefixes(lg[gi]), s2, tgt)
            r[f'gnn_prefix_s{s}'] = dict(found=c is not None, excess=(c / B - ex) if c is not None else None, evals=ev)
        out[str(n)] = r
    if nest:
        masks, _ = zf2.all_masks(M, U)
        sizes = masks.sum(1)
        sig = [env2.noise_mw(n) for n in NOISES]
        ne = []
        for g in groups:
            est, _, _, _ = zf2.eval_masks(Dd['Hh'][g], Dd['H'][g], masks, env2.P_MAX, sig)
            for k in range(len(NOISES)):
                best = [masks[np.flatnonzero(sizes == m)[np.argmax(est[k, sizes == m])]] for m in range(U, M + 1)]
                pairs = [bool(np.all(best[i] <= best[i + 1])) for i in range(len(best) - 1)]
                ne.append(dict(noise=NOISES[k], nested_pairs=float(np.mean(pairs)), full_chain=bool(all(pairs))))
        out['nest'] = ne
    return d, out


def anatomy(args):
    """GNN 失败形态解剖：一个 (布局, 噪声, 种子)。返回候选集能达到的最大估计值相对目标的缺口，
    以及精确解每个 PRG 的掩码在 GNN 排序中的位置（是否为前缀、有几根落在前 m 名之外、最差名次、是否在候选集中）。"""
    d, n, s, rows_d, model_dir = args
    cm.single_thread()
    import torch
    import gnn2 as G
    import eval2 as E
    torch.set_num_threads(1)
    ms = E.models(model_dir)
    Dd = env2.drop(d, M, K, U, B, 0.0)
    groups = env2.prgs(B, P)
    v = rows_d[str(n)]
    s2 = env2.noise_mw(n)
    tgt = v['T'] * B
    feats = [G.features(Dd['Hh'][g], K, env2.P_MAX, s2) for g in groups]
    with torch.no_grad():
        lg = ms[('gnn', s)](*G.batch(feats), K).numpy()
    best, per = 0.0, []
    for gi, g in enumerate(groups):
        sc = mt.PRGScorer(Dd['Hh'][g], Dd['H'][g], env2.P_MAX, s2)
        cand = mt.prefix_swap(lg[gi], U, M)
        best += float(np.max(sc.est(cand)))
        ex = ((int(v['exact']['masks'][gi]) >> np.arange(M)) & 1).astype(bool)
        order = np.argsort(-lg[gi], kind='stable')
        rank = np.empty(M, int)
        rank[order] = np.arange(M)
        m = int(ex.sum())
        per.append(dict(exact_size=m, worst_rank=int(rank[ex].max()), n_outside_top_m=int((rank[ex] >= m).sum()),
                        exact_in_candidates=bool(np.any(np.all(cand == ex[None], axis=1))),
                        n_candidates=int(len(cand))))
    return dict(d=d, noise=n, seed=s, max_candidate_est_over_target=best / tgt, prg=per)


def main():
    cm.single_thread()
    ap = argparse.ArgumentParser()
    ap.add_argument('--exact', required=True)
    ap.add_argument('--models', required=True)
    ap.add_argument('--eval', required=True)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--n-nest', type=int, default=40)
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    run = cm.Run('m2_decoder_diag', vars(a), tag=a.tag)
    z = np.load(Path(a.exact) / 'labels_main.npz')
    lab = {int(d): z['labels'][i] for i, d in enumerate(z['layouts'])}
    rows = {r['d']: r['res'] for r in json.loads((Path(a.exact) / 'rows.json').read_text()) if r['cell'] == 'main'}
    test = list(env2.SPLITS['test'])
    jobs = [(d, lab[d], rows[d], a.models, i < a.n_nest) for i, d in enumerate(test)]
    small = json.loads((Path(a.eval) / 'small.json').read_text())
    nf, hi = [], []
    for d in test:
        for n in NOISES:
            for s in SEEDS:
                x = small[f'main|{d}'][str(n)][f'gnn_s{s}']
                if not x['found']:
                    nf.append((d, n, s))
                else:
                    hi.append((x['cost'] / B - rows[d][str(n)]['exact']['ant_per_prb'], d, n, s))
    hi = [(d, n, s) for _, d, n, s in sorted(hi, reverse=True)[:30]]
    with ProcessPoolExecutor(a.workers) as ex:
        res = dict(ex.map(job, jobs, chunksize=4))
        anat_nf = list(ex.map(anatomy, [(d, n, s, rows[d], a.models) for d, n, s in nf]))
        anat_hi = list(ex.map(anatomy, [(d, n, s, rows[d], a.models) for d, n, s in hi]))
    run.save_json('decoder_diag.json', {str(d): r for d, r in res.items()})
    run.save_json('anatomy.json', dict(not_found=anat_nf, top_excess=anat_hi))
    summ = {}
    for grp, ns in (('train_noises', ('-90', '-70', '-50')), ('held_noises', ('-80', '-60'))):
        for m in ['label_oracle', 'label_oracle_prefix'] + [f'gnn_prefix_s{s}' for s in SEEDS]:
            f = {d: [float(res[d][n][m]['found']) for n in ns] for d in test}
            e = {d: [res[d][n][m]['excess'] for n in ns if res[d][n][m]['found']] for d in test}
            fb = cm.boot(np.array([np.mean(v) for v in f.values()]))
            eb = cm.boot(np.array([np.mean(v) if v else np.nan for v in e.values()]))
            summ[f'{grp}|{m}'] = dict(found=fb, excess=eb,
                                      evals=float(np.mean([res[d][n][m]['evals'] for d in test for n in ns])))
    nest = [x for d in test if 'nest' in res[d] for x in res[d]['nest']]
    summ['nest'] = dict(n=len(nest), nested_pairs_mean=float(np.mean([x['nested_pairs'] for x in nest])),
                        full_chain_rate=float(np.mean([x['full_chain'] for x in nest])),
                        by_noise={str(n): float(np.mean([x['full_chain'] for x in nest if x['noise'] == n])) for n in NOISES})
    for name, A in (('not_found', anat_nf), ('top_excess', anat_hi)):
        prg = [p for x in A for p in x['prg']]
        summ[f'anatomy_{name}'] = dict(
            n_states=len(A), by_noise={str(n): sum(1 for x in A if x['noise'] == n) for n in NOISES},
            n_layouts=len({x['d'] for x in A}),
            max_cand_over_target=[float(np.min([x['max_candidate_est_over_target'] for x in A])) if A else None,
                                  float(np.median([x['max_candidate_est_over_target'] for x in A])) if A else None],
            exact_prg_is_prefix=float(np.mean([p['n_outside_top_m'] == 0 for p in prg])) if prg else None,
            exact_prg_in_candidates=float(np.mean([p['exact_in_candidates'] for p in prg])) if prg else None,
            outside_top_m_mean=float(np.mean([p['n_outside_top_m'] for p in prg])) if prg else None,
            worst_rank_minus_size_median=float(np.median([p['worst_rank'] - p['exact_size'] + 1 for p in prg])) if prg else None)
    run.save_json('summary.json', summ)
    for k, v in summ.items():
        run.log(k, v)
    run.finish(True)


if __name__ == '__main__':
    main()
