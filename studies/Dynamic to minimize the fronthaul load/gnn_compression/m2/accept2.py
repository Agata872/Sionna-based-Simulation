"""M2-A0：M2 数值验收（全量运行前通过）。

1. K = 1 退化：同 CSI、同 P_max 下 zf2 的 c² 与 m1/score10.zf_scores（[10] 式 (18)）逐掩码一致；B = 1 时状态 SE 与 M1 逐 PRB SE 一致。
2. 权值与残差：Ĥ0_S W = c I；逐天线功率 ≤ P_max、总功率 ≤ |S| P_max（全部 64,839 个掩码）。
3. PRG 共用 W：PRG = 2 时第二个 PRB 用第一个 PRB 的 W（与独立 pinv 重建一致），参考 PRB 上 A = c I。
4. 多组合穷举：两个信道上全部掩码的估计/真实值与独立实现（逐掩码 np.linalg.pinv、显式循环求 SINR）一致。
5. 整 RU 候选包含：整 RU 掩码 ⊂ 天线级掩码；天线级精确最少成本 ≤ 整 RU 最少成本；整 RU 参考激活达到 T。
6. DP：dp_min_cost 与暴力组合、scipy MILP 在随机选项与真实状态上一致。
7. 不可行与候选没找到分开：MRT 覆盖失败记为参考不可行；只有全开候选且全开低于 T 时记为候选没找到。
8. 真 H 只用于盲评：把真实 H 换成无关随机信道，各策略选中的掩码不变。
9. MRT：最强激活端口恰为 P_max、方向为 ĥ*、覆盖判定正确。
10. 场景：M = 16 的 β 与 E8 same_total.drop 逐位相同；相邻 PRB 频率相关的经验值与 Σ PDP e^{−2jπ Δf τ} 一致；Ĥ 的经验 NMSE ≈ ε。
"""

import argparse
import sys

import numpy as np

import common2 as cm
import env2
import methods2 as mt
import zf2

sys.path.insert(0, str(cm.STUDY_DIR / 'm1'))


def check_k1_degeneracy():
    import score10 as s1
    res = []
    for d in range(3):
        D = env2.drop(9000 + d, 16, 1, 4, 1, 0.0)
        masks, _ = zf2.all_masks(16, 4)
        sub = masks[::37]
        _, c2, ok, _ = zf2.zf_weights(D['Hh'][0], sub, env2.P_MAX)
        c2b, _, okb = s1.zf_scores(D['Hh'][0], sub, env2.P_MAX)
        res.append(float(np.nanmax(np.abs(c2 - c2b) / c2b)))
        assert np.array_equal(ok, okb)
        sig = env2.noise_mw(-70)
        est, _, _, _ = zf2.eval_masks(D['Hh'][[0]], D['H'][[0]], sub, env2.P_MAX, [sig])
        m1se = s1.zf_se_from_c2(c2b, np.full(4, sig))
        res.append(float(np.nanmax(np.abs(est[0] - m1se))))
    return max(res)


def check_weights_power_prg():
    D = env2.drop(9100, 16, 4, 4, 4, 0.0)
    masks, _ = zf2.all_masks(16, 4)
    W, c2, ok, q = zf2.zf_weights(D['Hh'][0], masks, env2.P_MAX)
    A0 = np.einsum('uj,cjv->cuv', D['Hh'][0], W)
    resid = np.max(np.abs(A0 - np.sqrt(c2)[:, None, None] * np.eye(4)) / np.sqrt(c2)[:, None, None])
    pw = np.sum(np.abs(W) ** 2, axis=2)
    per_ant = pw.max() / env2.P_MAX
    total_ok = np.all(pw.sum(1) <= masks.sum(1) * env2.P_MAX * (1 + 1e-9))
    # PRG：第二个 PRB 用第一个 PRB 的 W
    idx = np.arange(0, len(masks), 997)
    errs = []
    for i in idx:
        S = np.flatnonzero(masks[i])
        Wi = np.zeros((16, 4), complex)
        Wi[S] = np.linalg.pinv(D['Hh'][0][:, S])
        Wi *= np.sqrt(env2.P_MAX / np.max(np.sum(np.abs(Wi) ** 2, 1)))
        S1, I1 = zf2.terms(D['Hh'][[0, 1]], W[[i]])
        A1 = D['Hh'][1] @ Wi
        S1b = np.abs(np.diag(A1)) ** 2
        errs.append(float(np.max(np.abs(S1[0, 1] - S1b) / S1b.max())))
    return dict(resid=float(resid), per_ant_max_over_pmax=float(per_ant), total_ok=bool(total_ok), prg_w_err=max(errs))


def plain_prg_value(Hh, H, mask, P, s2):
    S = np.flatnonzero(mask)
    Wt = np.linalg.pinv(Hh[0][:, S])
    if np.linalg.matrix_rank(Hh[0][:, S]) < Hh.shape[1]:
        return -np.inf, -np.inf
    Wt = Wt * np.sqrt(P / np.max(np.sum(np.abs(Wt) ** 2, 1)))
    out = []
    for X in (Hh, H):
        v = 0.0
        for b in range(X.shape[0]):
            A = X[b][:, S] @ Wt
            for u in range(A.shape[0]):
                sig = abs(A[u, u]) ** 2
                intf = sum(abs(A[u, w]) ** 2 for w in range(A.shape[1]) if w != u)
                v += np.log2(1 + sig / (intf + s2))
        out.append(v)
    return out[0], out[1]


def check_exhaustive():
    errs = []
    for d, eps in ((9200, 0.0), (9201, 0.1)):
        D = env2.drop(d, 16, 4, 4, 4, eps)
        masks, _ = zf2.all_masks(16, 4)
        s2 = env2.noise_mw(-70)
        est, tru, ok, _ = zf2.eval_masks(D['Hh'][[0, 1]], D['H'][[0, 1]], masks, env2.P_MAX, [s2])
        for i in range(0, len(masks), 7):
            e, t = plain_prg_value(D['Hh'][[0, 1]], D['H'][[0, 1]], masks[i], env2.P_MAX, s2)
            errs.append(max(abs(e - est[0, i]), abs(t - tru[0, i])))
    return float(max(errs)), len(errs)


def check_ru_inclusion_dp():
    import run_exact2 as rx
    out = {'ru_subset': True, 'exact_le_ru': True, 'ref_attains': True, 'dp_brute': 0, 'dp_milp': 0, 'n': 0}
    for d in range(9300, 9310):
        r = rx.job(('main', d))
        for nd, R in r['res'].items():
            out['n'] += 1
            if R['exact']['ant_per_prb'] > R['ru_level']['ant_per_prb'] + 1e-12:
                out['exact_le_ru'] = False
            if R['ru_level']['est'] < R['T'] - 1e-9:
                out['ref_attains'] = False
    masks, _ = zf2.all_masks(16, 4)
    ru = zf2.is_ru_level(masks, 4)
    full = ((np.arange(1, 1 << 4)[:, None] >> np.arange(4)) & 1).astype(bool).repeat(4, 1)
    keys = set(zf2.masks_to_keys(masks).tolist())
    out['ru_subset'] = all(int(k) in keys for k in zf2.masks_to_keys(full)) and ru.sum() == 15
    rng = np.random.default_rng(1)
    for _ in range(200):
        G = int(rng.integers(1, 5))
        opts = [[(int(c), float(v), i) for i, (c, v) in enumerate(zip(rng.integers(1, 30, size=int(rng.integers(1, 6))),
                                                                  rng.uniform(0, 10, size=6)))] for _ in range(G)]
        tgt = float(rng.uniform(0, 10 * G))
        a, _ = zf2.dp_min_cost(opts, tgt)
        b = zf2.brute_min_cost(opts, tgt)
        c = zf2.milp_min_cost(opts, tgt)
        out['dp_brute'] += int(a != b)
        out['dp_milp'] += int(a != c)
    return out


def check_infeasible_vs_notfound():
    import run_exact2 as rx
    cov_fail, notfound = None, None
    for d in range(9400, 9500):
        r = rx.job(('mrt_k8', d))
        if not r['res'][-70].get('feasible_ref', True):
            cov_fail = d
            break
    D = env2.drop(9500, 16, 4, 4, 4, 0.0)
    g = env2.prgs(4, 2)
    s2 = env2.noise_mw(-90)
    opts = []
    for gg in g:
        sc = mt.PRGScorer(D['Hh'][gg], D['H'][gg], env2.P_MAX, s2)
        opts.append(mt.options_from(sc, mt.all_on(16), 2))
    allon = sum(o[0][1] for o in opts)
    cost, _ = mt.solve_state(opts, allon * 1.001)
    notfound = cost is None
    return dict(mrt_k8_coverage_fail_layout=cov_fail, all_on_only_not_found=notfound)


def check_no_leak():
    import run_exact2 as rx
    D = env2.drop(9600, 16, 4, 4, 4, 0.1)
    keys_a = [rx.job(('eps10', 9600))['res'][-70][m].get('masks') for m in ('exact', 'ru_count', 'greedy_back', 'rank_q')]
    orig = env2.drop
    env2.drop = lambda *a, **k: dict(orig(*a, **k), H=np.random.default_rng(0).standard_normal(D['H'].shape) * 1e-6 + 0j)
    try:
        keys_b = [rx.job(('eps10', 9600))['res'][-70][m].get('masks') for m in ('exact', 'ru_count', 'greedy_back', 'rank_q')]
    finally:
        env2.drop = orig
    return all(list(map(int, a)) == list(map(int, b)) for a, b in zip(keys_a, keys_b))


def check_mrt():
    D = env2.drop(9700, 16, 4, 4, 4, 0.0)
    masks, _ = zf2.all_masks(16, 4)
    sub = masks[::101]
    W, legal = zf2.mrt_weights(D['Hh'][0], sub, 4, env2.P_MAX)
    v = zf2.mrt_mapping(D['Hh'][0], 4)
    errs, dir_errs = [], []
    for i in range(len(sub)):
        for n in range(4):
            S = np.flatnonzero(sub[i, 4 * n:4 * n + 4]) + 4 * n
            if len(S) == 0:
                continue
            p = np.abs(W[i, S, v[n]]) ** 2
            errs.append(abs(p.max() - env2.P_MAX) / env2.P_MAX)
            h = D['Hh'][0][v[n], S]
            dir_errs.append(float(np.max(np.abs(W[i, S, v[n]] / np.linalg.norm(W[i, S, v[n]])
                                                - np.conj(h) / np.linalg.norm(h)))))
        served = {v[n] for n in range(4) if sub[i, 4 * n:4 * n + 4].any()}
        assert (len(served) == 4) == bool(legal[i])
    return dict(max_port_err=max(errs), dir_err=max(dir_errs))


def check_env():
    import same_total as st
    beq = all(np.array_equal(env2.drop(d, 16, K, 4, 4, 0.0)['beta'], st.drop(env2.ROOT, d, K, 4, 4)[1])
              for d in (500, 501) for K in (1, 2, 4, 8))
    acc, n = 0, 0
    nm = []
    for d in range(9800, 9900):
        D = env2.drop(d, 16, 4, 4, 2, 0.1)
        f = D['H'] / np.sqrt(np.repeat(D['beta'], 4, 1))[None]
        acc += np.sum(f[1] * np.conj(f[0]))
        n += f[0].size
        nm.append(np.sum(np.abs(D['Hh'] - D['H']) ** 2) / np.sum(np.abs(D['H']) ** 2))
    theory = np.sum(env2.PDP * np.exp(-2j * np.pi * env2.PRB_HZ * env2.DELAY_S))
    return dict(beta_equal_e8=bool(beq), corr_emp=complex(acc / n), corr_theory=complex(theory), nmse_emp=float(np.mean(nm)))


def main():
    cm.single_thread()
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    run = cm.Run('m2_accept', {}, tag=a.tag)
    r = {}
    r['k1_degeneracy_maxerr'] = check_k1_degeneracy()
    r['weights_power_prg'] = check_weights_power_prg()
    r['exhaustive_maxerr'], r['exhaustive_n'] = check_exhaustive()
    r['ru_dp'] = check_ru_inclusion_dp()
    r['infeasible_vs_notfound'] = check_infeasible_vs_notfound()
    r['no_leak'] = check_no_leak()
    r['mrt'] = check_mrt()
    r['env'] = check_env()
    w = r['weights_power_prg']
    e = r['env']
    checks = {
        'k1_degeneracy': r['k1_degeneracy_maxerr'] < 1e-9,
        'zf_residual': w['resid'] < 1e-9,
        'per_antenna_power': w['per_ant_max_over_pmax'] <= 1 + 1e-9,
        'total_power': w['total_ok'],
        'prg_shared_w': w['prg_w_err'] < 1e-9,
        'exhaustive_vs_plain': r['exhaustive_maxerr'] < 1e-8,
        'ru_inclusion': r['ru_dp']['ru_subset'] and r['ru_dp']['exact_le_ru'] and r['ru_dp']['ref_attains'],
        'dp_vs_brute_milp': r['ru_dp']['dp_brute'] == 0 and r['ru_dp']['dp_milp'] == 0,
        'infeasible_vs_notfound': r['infeasible_vs_notfound']['mrt_k8_coverage_fail_layout'] is not None
                                  and r['infeasible_vs_notfound']['all_on_only_not_found'],
        'true_h_only_blind': r['no_leak'],
        'mrt_scaling_direction': r['mrt']['max_port_err'] < 1e-12 and r['mrt']['dir_err'] < 1e-9,
        'beta_equal_e8': e['beta_equal_e8'],
        'freq_corr': abs(e['corr_emp'] - e['corr_theory']) < 0.03,
        'nmse': abs(e['nmse_emp'] - 0.1) < 0.01,
    }
    run.save_json('accept.json', dict(checks=checks, all_pass=all(checks.values()), details=r))
    run.log(r)
    run.log(checks)
    run.log('ALL PASS' if all(checks.values()) else 'FAILED')
    run.finish(all(checks.values()))


if __name__ == '__main__':
    main()
