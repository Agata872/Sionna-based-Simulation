"""DFH-20261203-03 · 正式组全量独立核查（只读扫描行文件 + 重新生成同一信道；登记见主题根 experiments.md 的 ZC-V1）。

每个 (布局, 噪声, PRB)：
  V1 算法 2：accept_zfcmp.alg2_indep（论文字面叙述的独立实现）与记录的有序序列逐项相同；alg2u 用本文件的独立循环实现核对。
  V2 GNN：新建模型实例（batch = 1）重算 logit 与记录逐位相同；由记录的 logit 重建冻结序（float32 sigmoid + 稳定排序）与 logit 序。
  V3 掩码：hex35 / hexbest 由排序重建一致；排序为排列。
  V4 SE：8 个方法全部 61 个前缀用 SVD 右伪逆 + 显式循环（accept_zfcmp.svd_zf）重算，与记录最大相对差 ≤ 1e-8（近零绝对差），
     峰值功率/P_max 与 1 的差 ≤ 1e-8，κ 相对差 ≤ 1e-8，秩判据一致；由独立 SE 重新取最佳前缀（并列取最小 N），N 不同时两者 SE 相对差 ≤ 1e-8。
  V5 全开：N = 64 各方法 SE 相同，且与 P64 正式链文件的 N = 64 理想值相对差 ≤ 1e-12。
产出 verify.json（all_ok）。
"""

import os

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'

import argparse                                                   # noqa: E402
import json                                                       # noqa: E402
import time                                                       # noqa: E402
from concurrent.futures import ProcessPoolExecutor                # noqa: E402

import numpy as np                                                # noqa: E402

import common_dfh as cd                                           # noqa: E402
import zfcmp as Z                                                 # noqa: E402
import accept_zfcmp as A                                          # noqa: E402

import env2                                                       # noqa: E402

TOL = 1e-8


def alg2u_indep(h):
    pw = (h.real ** 2 + h.imag ** 2).tolist()
    Uu, N = len(pw), len(pw[0])
    chosen, seen = [], set()
    while len(chosen) < N:
        picks = []
        for u in range(Uu):
            best = max((n for n in range(N) if n not in seen), key=lambda n: pw[u][n])
            picks.append((pw[u][best], -u, best))
        for _, _, n in sorted(picks, reverse=True):
            if n not in seen:
                seen.add(n)
                chosen.append(n)
    return chosen


def fresh_models():
    import torch
    import gnn10 as G
    torch.set_num_threads(1)
    out = {}
    for s in Z.SEEDS:
        ck = torch.load(Z.ckpt_path(s), weights_only=False)
        m = G.BiGNN(ck['d'], ck['rounds'], ck['mix'])
        m.load_state_dict(ck['state'])
        out[s] = m.eval()
    return out


def job(args):
    src, d, chain_dir = args
    cd.single_thread()
    t0 = time.perf_counter()
    with __import__('gzip').open(src / 'rows' / f'{d}.json.gz', 'rt', encoding='utf-8') as f:
        row = json.load(f)
    D = env2.drop(d, Z.M, Z.K1, Z.U, Z.B, 0.0)
    models = fresh_models()
    ch = json.loads((chain_dir / f'{d}.json').read_text())
    r = dict(d=d, n_states=0, alg2_mismatch=0, alg2u_mismatch=0, logit_maxdiff=0.0, order_mismatch=0, hex_mismatch=0,
             n_se=0, se_rel_max=0.0, peak_dev_max=0.0, kappa_rel_max=0.0, rank_mismatch=0, n_rank_fail=0,
             best_N_mismatch=0, best_se_rel_max_when_N_differs=0.0, full_on_not_equal=0, full_vs_p64_rel_max=0.0)
    for nz in Z.NOISES:
        s2 = env2.noise_mw(nz)
        for b in range(Z.B):
            h = D['H'][b]
            rec = row['noises'][str(nz)]['prbs'][b]
            r['n_states'] += 1
            if A.alg2_indep(h)[0] != rec['orders']['alg2']:
                r['alg2_mismatch'] += 1
            if alg2u_indep(h) != rec['orders']['alg2u']:
                r['alg2u_mismatch'] += 1
            for s in Z.SEEDS:
                act = Z.gnn_logits(models[s], h, s2)
                lg = np.array(rec['gnn'][str(s)]['logit'])
                r['logit_maxdiff'] = max(r['logit_maxdiff'], float(np.max(np.abs(act.astype(np.float64) - lg))))
                a32 = lg.astype(np.float32)
                sg = 1 / (1 + np.exp(-a32))
                if (np.argsort(-sg, kind='stable').tolist() != rec['orders'][f'gnn{s}']
                        or np.argsort(-lg, kind='stable').tolist() != rec['orders'][f'gnnL{s}']):
                    r['order_mismatch'] += 1
            full = set()
            for k in Z.METHODS:
                order = rec['orders'][k]
                masks = Z.prefix_masks(np.array(order))
                if sorted(order) != list(range(Z.M)) or rec['hex35'][k] != Z.mask_hex(masks[Z.RAP - Z.NMIN]):
                    r['hex_mismatch'] += 1
                se_ind = np.full(len(Z.NS_ALL), np.nan)
                for i, n in enumerate(Z.NS_ALL):
                    v = A.svd_zf(h, masks[i], s2, env2.P_MAX)
                    ok_rec = rec['ok'][k] is True or rec['ok'][k][i]
                    if v['rank_ok'] != ok_rec:
                        r['rank_mismatch'] += 1
                    if not ok_rec:
                        r['n_rank_fail'] += 1
                        continue
                    se_ind[i] = v['se']
                    r['n_se'] += 1
                    r['se_rel_max'] = max(r['se_rel_max'], A.rel(v['se'], rec['se'][k][i]))
                    r['peak_dev_max'] = max(r['peak_dev_max'], abs(v['peak'] - 1.0), abs(rec['peak'][k][i] - 1.0))
                    r['kappa_rel_max'] = max(r['kappa_rel_max'], A.rel(v['kappa'], rec['kappa'][k][i]))
                nb, sb = Z.best_prefix(se_ind)
                if nb != rec['best'][k]['N']:
                    r['best_N_mismatch'] += 1
                    r['best_se_rel_max_when_N_differs'] = max(r['best_se_rel_max_when_N_differs'], A.rel(sb, rec['best'][k]['se']))
                if rec['best'][k]['N'] is not None and rec['hexbest'][k] != Z.mask_hex(masks[rec['best'][k]['N'] - Z.NMIN]):
                    r['hex_mismatch'] += 1
                full.add(rec['se'][k][-1])
            if len(full) != 1:
                r['full_on_not_equal'] += 1
            r['full_vs_p64_rel_max'] = max(r['full_vs_p64_rel_max'],
                                           A.rel(ch['noises'][str(nz)]['prbs'][b]['vals_all'][-1], rec['se']['alg2'][-1]))
    r['seconds'] = time.perf_counter() - t0
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', required=True)
    p.add_argument('--p64', default='p64_formal_20261203')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--tag', default=None)
    a = p.parse_args()
    assert a.workers <= 8
    Z.set_dims()
    src = cd.RESULTS_DIR / a.src
    chain_dir = cd.RESULTS_DIR / a.p64 / 'chains'
    run = cd.Run('zfcmp_verify', vars(a), a.tag)

    def body(run):
        layouts = sorted(int(p.name.split('.')[0]) for p in (src / 'rows').glob('*.json.gz'))
        with ProcessPoolExecutor(a.workers) as ex:
            out = list(ex.map(job, [(src, d, chain_dir) for d in layouts]))
        tot = dict(layouts=layouts, per_layout=out)
        for k in ('n_states', 'alg2_mismatch', 'alg2u_mismatch', 'order_mismatch', 'hex_mismatch', 'n_se', 'rank_mismatch',
                  'n_rank_fail', 'best_N_mismatch', 'full_on_not_equal'):
            tot[k] = int(sum(x[k] for x in out))
        for k in ('logit_maxdiff', 'se_rel_max', 'peak_dev_max', 'kappa_rel_max', 'best_se_rel_max_when_N_differs',
                  'full_vs_p64_rel_max'):
            tot[k] = float(max(x[k] for x in out))
        tot['all_ok'] = bool(tot['alg2_mismatch'] == 0 and tot['alg2u_mismatch'] == 0 and tot['logit_maxdiff'] == 0.0
                             and tot['order_mismatch'] == 0 and tot['hex_mismatch'] == 0 and tot['rank_mismatch'] == 0
                             and tot['se_rel_max'] <= TOL and tot['peak_dev_max'] <= TOL and tot['kappa_rel_max'] <= TOL
                             and (tot['best_N_mismatch'] == 0 or tot['best_se_rel_max_when_N_differs'] <= TOL)
                             and tot['full_on_not_equal'] == 0 and tot['full_vs_p64_rel_max'] <= 1e-12)
        run.save_json('verify.json', tot)
        run.log('核查', {k: v for k, v in tot.items() if k not in ('per_layout', 'layouts')})
        return tot['all_ok']
    cd.main_guard(run, body)


if __name__ == '__main__':
    main()
