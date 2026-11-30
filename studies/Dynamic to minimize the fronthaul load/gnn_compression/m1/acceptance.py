"""M1 数值验收（运行前通过才做全量）。

1. 20 个信道（4 个确定性 + 16 个随机）上，用独立的明文循环（纯 Python 复数运算；ZF 用 SVD 伪逆）对所有 8 AP 动作打分：
   MRT 开放域全部 4^8 = 65,536 个分配（包含主域 2^8 个），ZF 全部 2^8 个子集（含不可行者）。
   与被检评分器比较：SE 绝对差 ≤ 1e-8，每 AP 功率相对差 ≤ 1e-6，不可行判断一致。
2. 专项：复共轭、跨 AP 相干、跨 UE 按流求功率、ZF 满秩与残差、RAP 只取去重前缀、UE/AP 重编号、
   单 PRB 两种 SE 口径一致、多 PRB 两口径有可解释差别（ZF 全开满足 Jensen 不等式）、
   超出穷举上限时拒绝（不完整候选不能称为真值）、κ 的分母、式 (6) 字面读法的固定样本差。
3. 与仓库旧代码的只读交叉核对：路损与噪声公式（cfsim）、算法 2 顺序（heuristics10.zf_order）、
   算法 1 的全局解释（heuristics10.mrt_path）、增益筛选（heuristics10.zf_path，cfsim 设为式 (18)）。
4. M1-02 补充（结果写入新目录，默认 --name m1_acceptance --tag 由调用者给出）：
   含零信道的确定性 MRT 用例（服务零增益目标的 AP 视为关断，评分、功率、UE 资源掩码一致）；
   参与比较的有效候选全为有限数值；零信道下 GNN 特征有限；与 M1-01 src 快照逐位回归（证明已有结果不变）。
   随机种子用 zlib.crc32(name)（M1-A0 运行前已从 hash() 改成，跨解释器稳定）。
用法：python acceptance.py --name m1_acceptance_v2 [--workers 8]
"""

import argparse
import cmath
import math
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import algos10 as al
import common
import score10 as sc
import sim10

SE_TOL, P_TOL = 1e-8, 1e-6


# ---------------------------------------------------------------- 独立明文评分（不调用 score10 / algos10）

def plain_mrt(h, p, assign, noise):
    U, N = len(h), len(h[0])
    w = [[0j] * U for _ in range(N)]
    for n in range(N):
        v = assign[n]
        if v >= 0 and abs(h[v][n]) > 0:                       # 零增益的服务目标视为关断
            hv = h[v][n]
            w[n][v] = math.sqrt(p) * hv.conjugate() / abs(hv)
    se = 0.0
    for u in range(U):
        amps = []
        for v in range(U):
            s = 0j
            for n in range(N):
                s += h[u][n] * w[n][v]
            amps.append(s)
        sig = abs(amps[u]) ** 2
        intf = 0.0
        for v in range(U):
            if v != u:
                intf += abs(amps[v]) ** 2
        se += math.log2(1 + sig / (intf + noise[u]))
    power = [sum(abs(w[n][v]) ** 2 for v in range(U)) for n in range(N)]
    served = [any(abs(w[n][u]) > 0 for n in range(N)) for u in range(U)]
    return se, power, served


def plain_zf(h_np, p, mask, noise):
    """返回 (se, power) 或 None（|S| < U 或秩不足）。用 SVD 伪逆，与被检的 Gram 求逆独立。"""
    U, N = h_np.shape
    S = [n for n in range(N) if mask[n]]
    if len(S) < U:
        return None
    hs = h_np[:, S]
    sv = np.linalg.svd(hs, compute_uv=False)
    if sv[-1] <= 1e-6 * sv[0]:
        return None
    Wt = np.linalg.pinv(hs)                                       # [|S|, U]
    rowp = [sum(abs(Wt[i, u]) ** 2 for u in range(U)) for i in range(len(S))]
    c = math.sqrt(p / max(rowp))
    w = [[0j] * U for _ in range(N)]
    for i, n in enumerate(S):
        for u in range(U):
            w[n][u] = c * complex(Wt[i, u])
    se = 0.0
    for u in range(U):
        amps = [sum(complex(h_np[u, n]) * w[n][v] for n in range(N)) for v in range(U)]
        sig = abs(amps[u]) ** 2
        intf = sum(abs(amps[v]) ** 2 for v in range(U) if v != u)
        se += math.log2(1 + sig / (intf + noise[u]))
    power = [sum(abs(w[n][v]) ** 2 for v in range(U)) for n in range(N)]
    return se, power


# ---------------------------------------------------------------- 测试信道

def channels():
    out = []
    N, U = 8, 3
    out.append(('ones', np.ones((U, N), complex), 'rank 1：ZF 全部不可行'))
    out.append(('dft', np.array([[cmath.exp(2j * math.pi * u * n / N) for n in range(N)] for u in range(U)]),
                '单位模、DFT 相位'))
    diag = np.array([[1.0 if n % U == u else 0.01 * cmath.exp(1j * (u + 2 * n)) for n in range(N)] for u in range(U)])
    out.append(('diagdom', diag * 1e-4, '近似对角、弱泄漏'))
    twin = np.array([[cmath.exp(1j * 0.3 * n * (1 + (u == 2))) * (1 + 0.1 * n) for n in range(N)] for u in range(U)])
    twin[1] = twin[0]
    out.append(('twin', twin * 1e-4, 'UE 0、1 信道相同：ZF 全部不可行'))
    zc = np.array([[cmath.exp(2j * math.pi * (u + 1) * n / 7) * (1 + 0.2 * u) for n in range(N)] for u in range(U)]) * 1e-4
    zc[0, 2] = 0                                                  # 单个零增益
    zc[:, 5] = 0                                                  # AP 5 到所有 UE 为零
    zc[2, 0] = 0
    out.append(('zeros', zc, '含零信道：服务零增益目标的 AP 视为关断'))
    for d in range(16):
        out.append((f'rand{d}', sim10.drop(8, 3, 1, 9000 + d)['h'][0], '随机布局（验收专用编号 9000+）'))
    return out


def check_channel(item):
    name, h, _ = item
    U, N = h.shape
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    p = 10.0
    scale = np.mean(np.abs(h) ** 2) * p
    noise = scale * 10 ** (rng.uniform(-3, 0, U))                # 各 UE 不同的噪声，覆盖高低 SNR
    hl = [[complex(h[u, n]) for n in range(N)] for u in range(U)]
    # MRT：开放域全部动作
    assign = al.open_assignments(N, U)
    se_vec = al.mrt_se_batch(h, p, assign, [noise])[0]
    eff = sc.effective_assign(h, assign)
    alloc_vec = sc.mrt_alloc(eff, U)
    max_se_err, max_p_err, n_nonfinite, alloc_mismatch = 0.0, 0.0, int((~np.isfinite(se_vec)).sum()), 0
    for c in range(len(assign)):
        se, pw, served = plain_mrt(hl, p, list(assign[c]), noise)
        n_nonfinite += int(not math.isfinite(se))
        max_se_err = max(max_se_err, abs(se - se_vec[c]))
        pw_vec = np.where(eff[c] >= 0, p, 0.0)
        for n in range(N):
            max_p_err = max(max_p_err, abs(pw[n] - pw_vec[n]) / p)
        alloc_mismatch += int(list(map(bool, alloc_vec[c])) != served)
    # 主域是开放域的子集：核对主域穷举与开放域中对应动作一致
    masks, a_main, se_main = al.exhaustive_mrt_main(h, p, [noise])
    key = {tuple(a): i for i, a in enumerate(assign)}
    main_err = max(abs(se_main[0, i] - se_vec[key[tuple(a)]]) for i, a in enumerate(a_main))
    # ZF：全部 2^8 子集
    allm = al.all_masks(N)
    c2, q, ok = sc.zf_scores(h, allm, p)
    se_z = sc.zf_se_from_c2(c2, noise)
    zf_se_err, zf_p_err, feas_mismatch, n_feas = 0.0, 0.0, 0, 0
    for c in range(len(allm)):
        ref = plain_zf(h, p, allm[c], noise)
        if (ref is None) != (not ok[c]):
            feas_mismatch += 1
            continue
        if ref is None:
            continue
        n_feas += 1
        n_nonfinite += int(not (math.isfinite(ref[0]) and np.isfinite(se_z[c])))
        zf_se_err = max(zf_se_err, abs(ref[0] - se_z[c]))
        pw_vec = c2[c] * q[c]
        zf_p_err = max(zf_p_err, max(abs(ref[1][n] - pw_vec[n]) / p for n in range(N)))
        if c % 37 == 0:                                          # 抽查 evaluate() 的显式权值路径
            ev = sc.evaluate(h[None], 'zf', allm[c][None], p, noise)
            zf_se_err = max(zf_se_err, abs(ev['se10'] - ref[0]))
    # evaluate() 的掩码与功率也走有效分配：抽查一批动作
    ev_mismatch = 0
    for c in range(0, len(assign), 509):
        ev = sc.evaluate(h[None], 'mrt', assign[c][None], p, noise)
        ev_mismatch += int(list(ev['alloc'][0]) != list(alloc_vec[c]) or not np.allclose(ev['power'][0],
                                                                                       np.where(eff[c] >= 0, p, 0.0))
                           or abs(ev['se10'] - se_vec[c]) > SE_TOL)
    return dict(name=name, n_mrt=len(assign), mrt_se_err=max_se_err, mrt_p_err=max_p_err, main_vs_open_err=main_err,
                n_zf=len(allm), n_zf_feasible=n_feas, zf_se_err=zf_se_err, zf_p_err=zf_p_err,
                zf_feas_mismatch=feas_mismatch, n_nonfinite_compared=n_nonfinite, alloc_mismatch=alloc_mismatch,
                evaluate_mismatch=ev_mismatch, n_zero_gain_entries=int((np.abs(h) == 0).sum()))


# ---------------------------------------------------------------- 专项

def special_tests():
    res = {}
    p = 10.0
    # 复共轭与跨 AP 相干：两个 AP 服务同一 UE，幅度 = √p(|h1| + |h2|)
    h = np.array([[0.3 * cmath.exp(1.1j), 0.2 * cmath.exp(-2.0j)], [0.05j, 0.07]], complex)
    A = sc.mrt_amplitudes(sc.mrt_gain_table(h, p), np.array([[0, 0]]))[0]
    res['coherent_amp_err'] = abs(A[0, 0] - math.sqrt(p) * (0.3 + 0.2))
    res['conj_real_positive'] = abs(A[0, 0].imag) < 1e-12 and A[0, 0].real > 0
    # 按流求功率：两个 AP 分别服务 UE 0、1，UE 0 处 Σ|A_0v|² 与 |Σ A_0v|² 不同
    h3 = np.array([[1.0, 0.5 * cmath.exp(0.7j), 0.4 * cmath.exp(2.1j)],
                   [0.3 * cmath.exp(-1.3j), 1.0, 0.2],
                   [0.25j, 0.6 * cmath.exp(0.4j), 1.0]], complex)
    A = sc.mrt_amplitudes(sc.mrt_gain_table(h3, p), np.array([[0, 1, 2]]))[0]
    S, I = sc.stream_terms(A)
    manual = abs(A[0, 1]) ** 2 + abs(A[0, 2]) ** 2
    res['stream_power_err'] = abs(I[0] - manual)
    res['literal_differs'] = abs(sc.literal_interference(A)[0] - manual) > 1e-6
    # ZF：|S| < U 与秩不足不可行；可行子集残差与功率
    rng = np.random.default_rng(5)
    hz = (rng.standard_normal((3, 6)) + 1j * rng.standard_normal((3, 6))) / math.sqrt(2)
    m_small = np.array([[1, 1, 0, 0, 0, 0]], bool)
    res['zf_small_infeasible'] = not sc.zf_scores(hz, m_small, p)[2][0]
    hz_def = hz.copy()
    hz_def[2] = 0.5 * hz_def[0] + 0.5 * hz_def[1]
    res['zf_rankdef_infeasible'] = not sc.zf_scores(hz_def, np.ones((1, 6), bool), p)[2][0]
    W = sc.zf_weights(hz, np.ones(6, bool), p)
    c2 = sc.zf_scores(hz, np.ones((1, 6), bool), p)[0][0]
    res['zf_residual'] = float(np.max(np.abs(hz @ W - math.sqrt(c2) * np.eye(3))))
    pw = np.sum(np.abs(W) ** 2, 1)
    res['zf_pmax_rel_err'] = abs(pw.max() - p) / p
    res['zf_power_violation'] = bool(np.any(pw > p * (1 + 1e-9)))
    # RAP：同一 AP 是所有 UE 的最强 AP 时只出现一次，前缀长度正确
    pwm = np.array([[9, 1, 5, 2, 3, 0.5], [8, 2, 1, 6, 0.4, 3], [7, 5, 0.3, 1, 4, 2]], float)
    hr = np.sqrt(pwm).astype(complex)
    order = al.zf_order(hr)
    res['rap_order'] = order.tolist()
    res['rap_order_ok'] = order.tolist() == [0, 3, 2, 1, 4, 5] and len(set(order.tolist())) == 6
    res['rap_prefix_ok'] = all(al.alg2(hr, r)[0].sum() == r for r in range(1, 7))
    # 重编号：UE 置换 π、AP 置换 σ 下，置换后动作的 SE 不变；穷举最优不变
    d = sim10.drop(8, 3, 1, 9100)
    h = d['h'][0]
    noise = sim10.noise_mw(d['z'], -70)
    pi, sg = np.array([2, 0, 1]), np.array([3, 7, 0, 5, 1, 6, 2, 4])
    hp = h[pi][:, sg]
    npn = noise[pi]
    assign = al.open_assignments(8, 3)[::97]
    inv_pi = np.argsort(pi)
    assign_p = np.where(assign[:, sg] >= 0, inv_pi[np.maximum(assign[:, sg], 0)], -1)
    se0 = al.mrt_se_batch(h, p, assign, [noise])[0]
    se1 = al.mrt_se_batch(hp, p, assign_p, [npn])[0]
    res['relabel_mrt_err'] = float(np.max(np.abs(se0 - se1)))
    res['relabel_zf_best_err'] = float(abs(np.max(al.exhaustive_zf(h, p, [noise])[1])
                                           - np.max(al.exhaustive_zf(hp, p, [npn])[1])))
    res['relabel_main_best_err'] = float(abs(np.max(al.exhaustive_mrt_main(h, p, [noise])[2])
                                             - np.max(al.exhaustive_mrt_main(hp, p, [npn])[2])))
    # 相位不变性：每 UE、每 AP 乘单位相位，所有动作的 SE 不变
    ph_u = np.exp(1j * rng.uniform(0, 2 * np.pi, 3))
    ph_n = np.exp(1j * rng.uniform(0, 2 * np.pi, 8))
    hph = ph_u[:, None] * h * ph_n[None]
    res['phase_mrt_err'] = float(np.max(np.abs(al.mrt_se_batch(hph, p, assign, [noise])[0] - se0)))
    res['phase_zf_err'] = float(np.max(np.abs(al.exhaustive_zf(hph, p, [noise])[1] - al.exhaustive_zf(h, p, [noise])[1])))
    # 单 PRB：SE_10 = 逐 PRB SE
    errs = []
    for c in range(0, len(assign), 7):
        ev = sc.evaluate(h[None], 'mrt', assign[c][None], p, noise)
        errs.append(abs(ev['se10'] - ev['se_prb']))
    res['single_prb_two_conventions_err'] = float(max(errs))
    # 多 PRB：ZF 全开时 SE_10 ≥ 逐 PRB 平均（Jensen），且一般不相等；MRT 也一般不相等
    D = sim10.drop(64, 10, 10, 9200)
    nz = sim10.noise_mw(D['z'], -70)
    ev_z = sc.evaluate(D['h'], 'zf', np.ones((10, 64), bool), 1.0, nz)
    res['multi_prb_zf'] = dict(se10=ev_z['se10'], se_prb=ev_z['se_prb'], jensen_ok=ev_z['se10'] >= ev_z['se_prb'] - 1e-9)
    acts = np.stack([al.alg1(D['h'][b], 1.0, nz)[0] for b in range(10)])
    ev_m = sc.evaluate(D['h'], 'mrt', acts, 1.0, nz)
    res['multi_prb_mrt_alg1'] = dict(se10=ev_m['se10'], se_prb=ev_m['se_prb'], se10_literal=ev_m['se10_literal'])
    # 不完整候选不能称为真值：超出上限即拒绝
    refuse = []
    for f, args in ((al.all_masks, (17,)), (al.open_assignments, (9, 3))):
        try:
            f(*args)
            refuse.append(False)
        except ValueError:
            refuse.append(True)
    res['enumeration_refuses_beyond_limit'] = all(refuse)
    # κ：全开 MRT = 1；Round Robin = 不同最强 AP 数 / N
    ev_all = sc.evaluate(D['h'], 'mrt', np.stack([al.strongest_map(D['h'][b]) for b in range(10)]), 1.0, nz)
    rr = al.round_robin(D['h'])
    ev_rr = sc.evaluate(D['h'], 'mrt', rr, 1.0, nz)
    n_best = len(np.unique(np.argmax(np.mean(np.abs(D['h']) ** 2, 0), axis=1)))
    res['kappa_all_on_mrt'] = ev_all['kappa']
    res['kappa_rr_err'] = abs(ev_rr['kappa'] - n_best / 64)
    # 式 (6) 字面读法：固定 5 个样本上主域全开与算法 1 的差
    lit = []
    for k in range(5):
        Dk = sim10.drop(8, 3, 1, 9300 + k)
        nk = sim10.noise_mw(Dk['z'], -70)
        for name, a in (('all_on', al.strongest_map(Dk['h'][0])), ('alg1', al.alg1(Dk['h'][0], p, nk)[0])):
            ev = sc.evaluate(Dk['h'], 'mrt', a[None], p, nk)
            lit.append(dict(layout=9300 + k, algo=name, se10=ev['se10'], se10_literal=ev['se10_literal']))
    res['literal_eq6_sample'] = lit
    return res


# ---------------------------------------------------------------- 与旧代码交叉核对（只读导入）

def cross_check_legacy():
    sys.path.insert(0, str(common.REPO_DIR / 'studies' / 'dynamic_split'))
    import cfsim
    import heuristics10 as H10
    res = {}
    d2d = np.linspace(10, 400, 200)
    for los in (True, False):
        a = sim10.pathloss_m2135_db(d2d, np.full_like(d2d, los, dtype=bool))
        b = cfsim._pathloss_m2135_db(d2d, np.full_like(d2d, los, dtype=bool))
        res[f'pathloss_los{int(los)}_maxdiff'] = float(np.max(np.abs(a - b)))
    z_rng = np.random.default_rng(123)
    a = cfsim.noise_per_ue(np.random.default_rng(123), 1e-7, 10)
    b = sim10.noise_mw(z_rng.standard_normal(10), -70)
    res['noise_formula_maxreldiff'] = float(np.max(np.abs(a - b) / b))
    order_eq, alg1_eq, gain_eq = [], [], []
    cfsim.set_zf_norm('inversion')
    for d in range(16):
        D = sim10.drop(8, 3, 1, 9400 + d)
        h = D['h'][0]
        nz = sim10.noise_mw(D['z'], -70)
        order_eq.append(np.array_equal(al.zf_order(h), H10.zf_order(h[None])))
        ours = al.alg1(h, cfsim.P_MAX_PRB_MW, nz, 'global')[0]
        path = H10.mrt_path(h[None], nz, 'shannon')
        theirs = -np.ones(8, int)
        theirs[path[-1][0]] = path[-1][1]
        alg1_eq.append(np.array_equal(ours, theirs))
        mine = al.zf_gain_only(h, cfsim.P_MAX_PRB_MW, nz)[0]
        zp = H10.zf_path(h[None], nz, 'shannon')
        theirs = np.zeros(8, bool)
        theirs[zp[-1][0]] = True
        gain_eq.append(np.array_equal(mine, theirs))
    res['zf_order_equal'] = f'{sum(order_eq)}/16'
    res['alg1_global_equal_heuristics10'] = f'{sum(alg1_eq)}/16'
    res['zf_gain_only_equal_heuristics10'] = f'{sum(gain_eq)}/16'
    res['note'] = 'heuristics10 用 cfsim.P_MAX_PRB_MW = 10 mW，故此处比较取 p = 10 mW'
    return res


def tdl_power_check():
    vals = [np.mean(np.abs(sim10.drop(64, 10, 10, 9500 + k)['h']) ** 2 / sim10.drop(64, 10, 10, 9500 + k)['beta'][None])
            for k in range(30)]
    return dict(mean_small_scale_power=float(np.mean(vals)), n_drops=30)


def zero_channel_gnn_features():
    """合法零信道输入下 GNN 特征全为有限数值（单个零、整列零、整行零、全零）。"""
    import gnn10 as G
    base = sim10.drop(8, 3, 1, 9650)['h'][0]
    nz = sim10.noise_mw(np.zeros(3), -70)
    cases = {}
    for name in ('single', 'ap_column', 'ue_row', 'all'):
        h = base.copy()
        if name == 'single':
            h[0, 2] = 0
        elif name == 'ap_column':
            h[:, 5] = 0
        elif name == 'ue_row':
            h[1, :] = 0
        else:
            h[:] = 0
        f = G.features(h, 10.0, nz)
        cases[name] = bool(all(np.all(np.isfinite(x)) for x in f))
    return cases


def snapshot_regression(old_src, tmpdir):
    """同一组非零随机信道上，M1-01 快照与当前代码的输出逐位相同（子进程运行，避免模块重名）。"""
    import subprocess
    outs = {}
    for tag, src in (('old', old_src), ('new', str(common.M1_DIR))):
        f = f'{tmpdir}/regress_{tag}.npz'
        subprocess.run([sys.executable, '-B', str(common.M1_DIR / 'regress_snapshot.py'), '--src', src, '--out', f],
                       check=True, env={**__import__('os').environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
                                        'MKL_NUM_THREADS': '1'})
        outs[tag] = np.load(f)
    keys = sorted(outs['old'].files)
    diff = {k: float(np.max(np.abs(np.asarray(outs['old'][k], complex) - np.asarray(outs['new'][k], complex))))
            for k in keys}
    return dict(n_arrays=len(keys), same_keys=keys == sorted(outs['new'].files), max_abs_diff=max(diff.values()),
                n_nonzero_diff=sum(v > 0 for v in diff.values()), old_src=old_src)


def main():
    common.single_thread()
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--name', default='m1_acceptance')
    ap.add_argument('--tag', default=None)
    ap.add_argument('--old-src', default=str(common.RESULTS_DIR / 'm1_eval_20261128' / 'src'))
    args = ap.parse_args()
    run = common.Run(args.name, dict(se_tol=SE_TOL, p_tol=P_TOL, workers=args.workers, old_src=args.old_src),
                     tag=args.tag)
    chans = channels()
    with ProcessPoolExecutor(args.workers) as ex:
        per = list(ex.map(check_channel, chans))
    for r, (_, _, desc) in zip(per, chans):
        r['desc'] = desc
        run.log(r)
    spec = special_tests()
    run.log('special', spec)
    legacy = cross_check_legacy()
    run.log('legacy', legacy)
    tdl = tdl_power_check()
    run.log('tdl', tdl)
    zc = zero_channel_gnn_features()
    run.log('zero-channel gnn features finite', zc)
    reg = snapshot_regression(args.old_src, str(run.dir))
    run.log('snapshot regression', reg)
    checks = {
        'mrt_all_actions_se': max(r['mrt_se_err'] for r in per) <= SE_TOL,
        'mrt_all_actions_power': max(r['mrt_p_err'] for r in per) <= P_TOL,
        'main_domain_subset_of_open': max(r['main_vs_open_err'] for r in per) <= SE_TOL,
        'zf_all_subsets_se': max(r['zf_se_err'] for r in per) <= SE_TOL,
        'zf_all_subsets_power': max(r['zf_p_err'] for r in per) <= P_TOL,
        'zf_feasibility_agrees': sum(r['zf_feas_mismatch'] for r in per) == 0,
        'ones_and_twin_all_infeasible': all(r['n_zf_feasible'] == 0 for r in per if r['name'] in ('ones', 'twin')),
        'coherent_conjugate': spec['coherent_amp_err'] < 1e-12 and spec['conj_real_positive'],
        'stream_power': spec['stream_power_err'] < 1e-12 and spec['literal_differs'],
        'zf_rank_residual_power': (spec['zf_small_infeasible'] and spec['zf_rankdef_infeasible']
                                   and spec['zf_residual'] < 1e-9 and spec['zf_pmax_rel_err'] < 1e-9
                                   and not spec['zf_power_violation']),
        'rap_dedup_prefix': spec['rap_order_ok'] and spec['rap_prefix_ok'],
        'relabel_invariance': max(spec['relabel_mrt_err'], spec['relabel_zf_best_err'],
                                  spec['relabel_main_best_err']) <= SE_TOL,
        'phase_invariance': max(spec['phase_mrt_err'], spec['phase_zf_err']) <= 1e-9,
        'single_prb_conventions_equal': spec['single_prb_two_conventions_err'] <= 1e-12,
        'multi_prb_zf_jensen': spec['multi_prb_zf']['jensen_ok'],
        'refuse_incomplete_enumeration': spec['enumeration_refuses_beyond_limit'],
        'kappa_definition': abs(spec['kappa_all_on_mrt'] - 1) < 1e-12 and spec['kappa_rr_err'] < 1e-12,
        'legacy_pathloss': max(legacy['pathloss_los1_maxdiff'], legacy['pathloss_los0_maxdiff']) == 0,
        'legacy_noise_formula': legacy['noise_formula_maxreldiff'] < 1e-12,
        'legacy_zf_order': legacy['zf_order_equal'] == '16/16',
        'legacy_alg1_global': legacy['alg1_global_equal_heuristics10'] == '16/16',
        'legacy_gain_only': legacy['zf_gain_only_equal_heuristics10'] == '16/16',
        'tdl_unit_power': abs(tdl['mean_small_scale_power'] - 1) < 0.05,
        'compared_candidates_finite': sum(r['n_nonfinite_compared'] for r in per) == 0,
        'alloc_mask_consistent': sum(r['alloc_mismatch'] for r in per) == 0,
        'evaluate_consistent': sum(r['evaluate_mismatch'] for r in per) == 0,
        'zero_channel_case_present': any(r['n_zero_gain_entries'] > 0 for r in per),
        'gnn_features_finite_zero_channel': all(zc.values()),
        'regression_vs_m1_01_snapshot': reg['same_keys'] and reg['max_abs_diff'] == 0.0,
    }
    summary = dict(checks=checks, all_pass=all(checks.values()), per_channel=per, special=spec, legacy=legacy, tdl=tdl,
                   zero_channel_gnn=zc, snapshot_regression=reg,
                   max_errors=dict(mrt_se=max(r['mrt_se_err'] for r in per), mrt_power=max(r['mrt_p_err'] for r in per),
                                   zf_se=max(r['zf_se_err'] for r in per), zf_power=max(r['zf_p_err'] for r in per)))
    run.save_json('acceptance.json', summary)
    run.log('checks', checks)
    run.log('ALL PASS' if summary['all_pass'] else 'FAILED')
    run.finish(summary['all_pass'])
    return 0 if summary['all_pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
