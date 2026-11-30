"""M1-E6（M1-02 预注册诊断）：路损参考与外部干扰模型能否解释 M1-E2 的 MRT 中位数偏差。

场景同 M1-E2：64 AP、10 UE、10 PRB、P_max = 1 mW/PRB、5 dBi、15 kHz，评分与 M1-E2 相同（score10/algos10）。
四组配置 = {路损：M.2135-1 UMi（M1-E2 原用）, ITU-R M.2412-0 UMi street canyon（[10] §II-A 的 [28]）}
          × {噪声：i.i.d. 4.8 dB 对数正态（M1-E2 原用）, [10] 图 5 的 68 个外部干扰 AP 的几何干扰}。
配对：同一布局的 UE 位置、LOS 均匀随机数、标准正态阴影、小尺度抽头和噪声正态数完全复用 sim10.drop 的子流，
  只替换路损公式与阴影标准差（M.2135：3/4 dB；M.2412：4/7.82 dB）。M.2135 配置的信道与 sim10.drop 逐位相同（验收）。
M.2412-0 UMi-SC 未在项目内；其公式按本地 TR 38.901 V18.0.0 表 7.4.1-1（UMi street canyon）实现并核对：
  LOS：PL1 = 32.4 + 21 log10(d3D) + 20 log10(fc)（10 m ≤ d2D ≤ d'BP），
       PL2 = 32.4 + 40 log10(d3D) + 20 log10(fc) − 9.5 log10(d'BP² + (hBS − hUT)²)（d'BP ≤ d2D ≤ 5 km），σ_SF = 4 dB；
  NLOS：max(PL_LOS, 35.3 log10(d3D) + 22.4 + 21.3 log10(fc) − 0.3(hUT − 1.5))，σ_SF = 7.82 dB；
  d'BP = 4 h'BS h'UT fc/c，h' = h − 1 m；LOS 概率与 sim10 相同（表 7.4.2-1）。
外部干扰站（任务书给定、Codex 已从图 5 核对）：图坐标 r = −2..9，y = 17.32 + 34.64 r；r 偶数 x = −50 + 40 j，
  r 奇数 x = −30 + 40 j，j = 0..10；去掉 r = 0..7 且 0 ≤ x < 320 的 64 个服务站，余 68 个；x 镜像为 320 − x 以对齐 sim10 网格。
  每 UE 的干扰 = Σ_k 外部链路平均功率（同一套路损、LOS 与阴影；新子流 k = 4；小尺度取平均），非相干叠加；
  在标定布局 3000–3199 上把全部 UE 的线性均值缩放到 1，再乘标称噪声；每 UE 固定、各 PRB 共用。
样本：标定 3000–3199，盲测 3200–3699；噪声 −90/−70/−60/−50 dBm；方法：MRT 算法 1（mapped）、ZF 全开、算法 2 RAP 35、RR。
判据（任务书预注册，对每个非基线配置 X，基线 = M.2135 + 对数正态）：
  (1) −60 dBm MRT 中位数的绝对误差 |med_X − 21.5| ≤ 0.5·|med_base − 21.5|；(2) 配对 bootstrap 95% 区间支持误差下降
  （e_base − e_X 的下界 > 0）；(3) |med_X − 21.5|/21.5 ≤ 10%；(4) ZF 全开 κ 与 0.137 的相对差 ≤ 10%；(5) 三档趋势成立。
  五条同时成立才称该组合解释了偏差；否则量化残差。M1-E2 原结果不改。
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import algos10 as al
import common
import score10 as sc
import sim10

N_AP, N_UE, N_PRB = 64, 10, 10
P = sim10.p_max_mw(N_PRB)
NOISES = (-90, -70, -60, -50)
CAL = range(3000, 3200)
TEST = range(3200, 3700)
PL_MODELS = ('m2135', 'm2412')
NOISE_MODELS = ('lognormal', 'geometric')
PAPER_MEDIAN, PAPER_KAPPA = 21.5, 0.137
METHODS = ('mrt_alg1_mapped', 'zf_all_on', 'zf_alg2_rap35', 'mrt_round_robin')


def pathloss_m2412_db(d2d, los, fc=sim10.FC_GHZ, h_bs=sim10.H_BS, h_ut=sim10.H_UT):
    """TR 38.901 表 7.4.1-1 UMi street canyon（M.2412-0 UMi-SC 同式）。"""
    d3d = np.sqrt(d2d ** 2 + (h_bs - h_ut) ** 2)
    d_bp = 4 * (h_bs - 1.0) * (h_ut - 1.0) * fc * 1e9 / 3e8
    pl1 = 32.4 + 21 * np.log10(d3d) + 20 * np.log10(fc)
    pl2 = 32.4 + 40 * np.log10(d3d) + 20 * np.log10(fc) - 9.5 * np.log10(d_bp ** 2 + (h_bs - h_ut) ** 2)
    pl_los = np.where(d2d <= d_bp, pl1, pl2)
    pl_nlos = 35.3 * np.log10(d3d) + 22.4 + 21.3 * np.log10(fc) - 0.3 * (h_ut - 1.5)
    return np.where(los, pl_los, np.maximum(pl_los, pl_nlos))


def pathloss_db(model, d2d, los):
    return sim10.pathloss_m2135_db(d2d, los) if model == 'm2135' else pathloss_m2412_db(d2d, los)


def sigma_db(model, los):
    return np.where(los, 3.0, 4.0) if model == 'm2135' else np.where(los, 4.0, 7.82)


def external_sites():
    """[10] 图 5 的 68 个外部干扰 AP（图坐标），x 镜像为 320 − x 以对齐 sim10 的服务网格。"""
    pts = []
    for r in range(-2, 10):
        for j in range(11):
            x = (-50 + 40 * j) if r % 2 == 0 else (-30 + 40 * j)
            if 0 <= r <= 7 and 0 <= x < 320:
                continue
            pts.append((320.0 - x, 17.32 + 34.64 * r))
    return np.array(pts)


def components(d):
    """逐步复现 sim10.drop(64, 10, 10, d) 的随机抽样（同一子流、同一顺序），返回构造信道所需的全部底层量。"""
    ap = sim10.ap_positions(N_AP)
    w, hgt = sim10.area(N_AP)
    ue = sim10.seed(N_AP, N_UE, N_PRB, d, 0).uniform((0, 0), (w, hgt), size=(N_UE, 2))
    d2d = np.maximum(np.linalg.norm(ue[:, None] - ap[None], axis=-1), 10.0)
    rng_ls = sim10.seed(N_AP, N_UE, N_PRB, d, 1)
    los = rng_ls.random(d2d.shape) < sim10.los_probability(d2d)
    z_sf = rng_ls.standard_normal(d2d.shape)
    rng_ss = sim10.seed(N_AP, N_UE, N_PRB, d, 2)
    tau = np.arange(16) * 25e-9
    ds = np.where(los, 49e-9, 100e-9)[..., None]
    pdp = np.exp(-tau / ds)
    pdp /= pdp.sum(-1, keepdims=True)
    k_lin = np.where(los, 10 ** 0.9, 0.0)[..., None]
    taps = (rng_ss.standard_normal(pdp.shape) + 1j * rng_ss.standard_normal(pdp.shape)) * np.sqrt(pdp / 2)
    taps = taps * np.sqrt(1 / (1 + k_lin))
    taps[..., 0] += np.sqrt(k_lin[..., 0] / (1 + k_lin[..., 0])) * np.exp(2j * np.pi * rng_ss.random(d2d.shape))
    f = sim10.prb_freqs(N_PRB)
    g = np.einsum('unt,bt->bun', taps, np.exp(-2j * np.pi * f[:, None] * tau[None]))
    z = sim10.seed(N_AP, N_UE, N_PRB, d, 3).standard_normal(N_UE)
    ext = external_sites()
    d_ext = np.maximum(np.linalg.norm(ue[:, None] - ext[None], axis=-1), 10.0)
    rng_x = sim10.seed(N_AP, N_UE, N_PRB, d, 4)
    los_ext = rng_x.random(d_ext.shape) < sim10.los_probability(d_ext)
    z_ext = rng_x.standard_normal(d_ext.shape)
    return dict(ue=ue, d2d=d2d, los=los, z_sf=z_sf, g=g, z=z, d_ext=d_ext, los_ext=los_ext, z_ext=z_ext)


def beta(model, d2d, los, z_sf):
    return 10 ** ((sim10.ANT_GAIN_DBI - pathloss_db(model, d2d, los) - z_sf * sigma_db(model, los)) / 10)


def channel(model, c):
    return np.sqrt(beta(model, c['d2d'], c['los'], c['z_sf']))[None] * c['g']


def ext_interference(model, c):
    """每 UE 外部干扰的未归一化功率 Σ_k β_ext[u, k]（小尺度取平均，非相干叠加）。"""
    return beta(model, c['d_ext'], c['los_ext'], c['z_ext']).sum(1)


def cal_job(d):
    common.single_thread()
    c = components(d)
    return {m: ext_interference(m, c) for m in PL_MODELS}


def test_job(args):
    d, calib = args
    common.single_thread()
    c = components(d)
    ref = sim10.drop(N_AP, N_UE, N_PRB, d)
    out = dict(d=d, pairing_maxdiff=float(np.max(np.abs(channel('m2135', c) - ref['h']))),
               beta_maxreldiff=float(np.max(np.abs(beta('m2135', c['d2d'], c['los'], c['z_sf']) / ref['beta'] - 1))),
               z_equal=bool(np.array_equal(c['z'], ref['z'])), rows={}, noise_stats={})
    center = np.array(sim10.area(N_AP)) / 2
    w, hgt = sim10.area(N_AP)
    pos_center = np.linalg.norm(c['ue'] - center, axis=1)
    pos_edge = np.min(np.stack([c['ue'][:, 0], w - c['ue'][:, 0], c['ue'][:, 1], hgt - c['ue'][:, 1]]), axis=0)
    for pl in PL_MODELS:
        hB = channel(pl, c)
        b_srv = beta(pl, c['d2d'], c['los'], c['z_sf'])
        rel_geo = ext_interference(pl, c) / calib[pl]
        out['noise_stats'][pl] = dict(rel_geo=rel_geo.tolist(), pos_center=pos_center.tolist(), pos_edge=pos_edge.tolist(),
                                      best_serving_db=(10 * np.log10(b_srv.max(1))).tolist(),
                                      sum_serving_db=(10 * np.log10(b_srv.sum(1))).tolist(),
                                      rel_lognormal=(sim10.noise_mw(c['z'], 0.0)).tolist())
        for nm in NOISE_MODELS:
            for nd in NOISES:
                nz = sim10.noise_mw(c['z'], nd) if nm == 'lognormal' else 10 ** (nd / 10) * rel_geo
                acts = np.stack([al.alg1(hB[b], P, nz, 'mapped')[0] for b in range(N_PRB)])
                r1 = sc.evaluate(hB, 'mrt', acts, P, nz)
                rz = sc.evaluate(hB, 'zf', np.ones((N_PRB, N_AP), bool), P, nz)
                r2 = sc.evaluate(hB, 'zf', np.stack([al.alg2(hB[b], 35)[0] for b in range(N_PRB)]), P, nz)
                rr = sc.evaluate(hB, 'mrt', al.round_robin(hB), P, nz)
                out['rows'][(pl, nm, nd)] = {m: (r['se10'], r['kappa'], float(r['n_active'].mean()), r['served'])
                                             for m, r in zip(METHODS, (r1, rz, r2, rr))}
    return out


def formula_checks():
    """路损公式的独立标量核对（不调用上面的向量实现）与旧实现交叉核对。"""
    import math
    import sys
    sys.path.insert(0, str(common.REPO_DIR / 'studies' / 'dynamic_split'))
    import cfsim
    fc, hbs, hut = 4.0, 10.0, 1.5
    dbp = 4 * 9.0 * 0.5 * 4e9 / 3e8                                 # 240 m
    res = {'d_bp_m': dbp}
    errs = []
    for d, los in ((10.0, True), (40.0, True), (150.0, True), (240.0, True), (300.0, True),
                   (20.0, False), (100.0, False), (400.0, False)):
        d3 = math.sqrt(d * d + (hbs - hut) ** 2)
        pl1 = 32.4 + 21 * math.log10(d3) + 20 * math.log10(fc)
        pl2 = 32.4 + 40 * math.log10(d3) + 20 * math.log10(fc) - 9.5 * math.log10(dbp ** 2 + (hbs - hut) ** 2)
        plos = pl1 if d <= dbp else pl2
        ref2412 = plos if los else max(plos, 35.3 * math.log10(d3) + 22.4 + 21.3 * math.log10(fc) - 0.3 * (hut - 1.5))
        if los:
            ref2135 = (22.0 * math.log10(d) + 28.0 + 20 * math.log10(fc) if d <= dbp else
                       40 * math.log10(d) + 7.8 - 18 * math.log10(hbs - 1) - 18 * math.log10(hut - 1) + 2 * math.log10(fc))
        else:
            ref2135 = 36.7 * math.log10(d) + 22.7 + 26 * math.log10(fc)
        a = np.array([d])
        l = np.array([los])
        e1 = abs(float(pathloss_m2412_db(a, l)[0]) - ref2412)
        e2 = abs(float(sim10.pathloss_m2135_db(a, l)[0]) - ref2135)
        e3 = abs(float(cfsim._pathloss_db(a, np.sqrt(a ** 2 + 8.5 ** 2), l)[0]) - ref2412)
        errs.append((e1, e2, e3))
        res[f'd{int(d)}_{"los" if los else "nlos"}'] = dict(m2412=ref2412, m2135=ref2135)
    res['max_err_m2412_vs_scalar'] = max(e[0] for e in errs)
    res['max_err_m2135_vs_scalar'] = max(e[1] for e in errs)
    res['max_err_cfsim_m2412_vs_scalar'] = max(e[2] for e in errs)
    return res


def paired_median_errors(se_base, se_x, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    L = len(se_base)
    idx = rng.integers(0, L, size=(n_boot, L))
    eb = np.abs(np.median(se_base[idx], axis=1) - PAPER_MEDIAN)
    ex = np.abs(np.median(se_x[idx], axis=1) - PAPER_MEDIAN)
    d = eb - ex
    return dict(e_base=float(abs(np.median(se_base) - PAPER_MEDIAN)), e_x=float(abs(np.median(se_x) - PAPER_MEDIAN)),
                diff_ci=(float(np.mean(d)), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))),
                ratio=float(abs(np.median(se_x) - PAPER_MEDIAN) / abs(np.median(se_base) - PAPER_MEDIAN)))


def pearson_ci(x, y, groups, n_boot=2000, seed=0):
    """按布局聚类 bootstrap 的 Pearson 相关。x, y [L, U]。"""
    rng = np.random.default_rng(seed)
    L = x.shape[0]
    r0 = float(np.corrcoef(x.ravel(), y.ravel())[0, 1])
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, L, L)
        bs.append(np.corrcoef(x[i].ravel(), y[i].ravel())[0, 1])
    return (r0, float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975)))


def main():
    common.single_thread()
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    ext = external_sites()
    params = dict(N=N_AP, U=N_UE, B=N_PRB, p_mw=P, noises_dbm=NOISES, calib=[CAL.start, CAL.stop - 1],
                  test=[TEST.start, TEST.stop - 1], pl_models=PL_MODELS, noise_models=NOISE_MODELS, n_external=len(ext),
                  external_sites=ext.tolist(), paper_median=PAPER_MEDIAN, paper_kappa=PAPER_KAPPA)
    run = common.Run('m1_anchor_pl_noise', params, tag=a.tag)
    fc = formula_checks()
    run.log('formula checks', fc)
    with ProcessPoolExecutor(a.workers) as ex:
        cal = list(ex.map(cal_job, CAL, chunksize=8))
        calib = {m: float(np.mean(np.concatenate([c[m] for c in cal]))) for m in PL_MODELS}
        run.log('calibration mean raw interference', calib)
        rows = list(ex.map(test_job, [(d, calib) for d in TEST], chunksize=4))
    rows.sort(key=lambda r: r['d'])
    acc = dict(n_external=len(ext), n_external_ok=len(ext) == 68,
               pairing_maxdiff=max(r['pairing_maxdiff'] for r in rows),
               beta_maxreldiff=max(r['beta_maxreldiff'] for r in rows),
               noise_z_equal=all(r['z_equal'] for r in rows),
               formula_ok=max(fc['max_err_m2412_vs_scalar'], fc['max_err_m2135_vs_scalar'],
                              fc['max_err_cfsim_m2412_vs_scalar']) < 1e-9)
    acc['pass'] = acc['n_external_ok'] and acc['pairing_maxdiff'] == 0.0 and acc['noise_z_equal'] and acc['formula_ok']
    run.log('acceptance', acc)
    # 原始数据
    arr = {}
    for pl in PL_MODELS:
        for nm in NOISE_MODELS:
            for nd in NOISES:
                for m in METHODS:
                    arr[f'{pl}__{nm}__{nd}__{m}'] = np.array([r['rows'][(pl, nm, nd)][m] for r in rows])
    np.savez_compressed(run.dir / 'diag.npz', layouts=np.array([r['d'] for r in rows]),
                        cols=np.array(['se10', 'kappa', 'n_active_per_prb', 'served']), **arr)
    # 几何噪声统计
    nstats = {}
    for pl in PL_MODELS:
        g = np.array([r['noise_stats'][pl]['rel_geo'] for r in rows])
        lg = np.array([r['noise_stats'][pl]['rel_lognormal'] for r in rows])
        gdb, ldb = 10 * np.log10(g), 10 * np.log10(lg)
        feats = {k: np.array([r['noise_stats'][pl][k] for r in rows]) for k in
                 ('pos_center', 'pos_edge', 'best_serving_db', 'sum_serving_db')}
        nstats[pl] = dict(geometric=dict(linear_mean=float(g.mean()), db_std=float(gdb.std()), db_mean=float(gdb.mean()),
                                         corr={k: pearson_ci(gdb, v, None) for k, v in feats.items()}),
                          lognormal=dict(linear_mean=float(lg.mean()), db_std=float(ldb.std()),
                                         corr={k: pearson_ci(ldb, v, None) for k, v in feats.items()}),
                          calib_raw_mean=calib[pl])
    run.log('noise stats', json.dumps({pl: {k: v for k, v in s.items() if k != 'calib_raw_mean'} for pl, s in nstats.items()},
                                      default=float, ensure_ascii=False))
    # 汇总与判据
    summ = {}
    base = arr['m2135__lognormal__-60__mrt_alg1_mapped'][:, 0]
    for pl in PL_MODELS:
        for nm in NOISE_MODELS:
            key = f'{pl}+{nm}'
            S = {}
            for nd in NOISES:
                S[str(nd)] = {m: dict(mean=common.bootstrap_ci(arr[f'{pl}__{nm}__{nd}__{m}'][:, 0]),
                                      median=common.bootstrap_ci(arr[f'{pl}__{nm}__{nd}__{m}'][:, 0], stat=np.median),
                                      kappa=float(arr[f'{pl}__{nm}__{nd}__{m}'][:, 1].mean()),
                                      n_active=float(arr[f'{pl}__{nm}__{nd}__{m}'][:, 2].mean()),
                                      served=float(arr[f'{pl}__{nm}__{nd}__{m}'][:, 3].mean())) for m in METHODS}
            mean = lambda nd, m: S[str(nd)][m]['mean'][0]                       # noqa: E731
            trends = {'-90: zf_all > mrt_heur > rr': mean(-90, 'zf_all_on') > mean(-90, 'mrt_alg1_mapped') > mean(-90, 'mrt_round_robin'),
                      '-70: mrt_heur > zf_all > rr': mean(-70, 'mrt_alg1_mapped') > mean(-70, 'zf_all_on') > mean(-70, 'mrt_round_robin'),
                      '-50: mrt_heur > zf_all': mean(-50, 'mrt_alg1_mapped') > mean(-50, 'zf_all_on')}
            med = S['-60']['mrt_alg1_mapped']['median'][0]
            kap = S['-60']['zf_all_on']['kappa']
            S['anchors'] = dict(mrt_median_m60=med, rel_diff_median=(med - PAPER_MEDIAN) / PAPER_MEDIAN,
                                zf_kappa=kap, rel_diff_kappa=(kap - PAPER_KAPPA) / PAPER_KAPPA, trends=trends,
                                rr_median_m60=S['-60']['mrt_round_robin']['median'][0])
            if key != 'm2135+lognormal':
                x = arr[f'{pl}__{nm}__-60__mrt_alg1_mapped'][:, 0]
                pm = paired_median_errors(base, x)
                crit = {'(1) e_x <= 0.5 e_base': pm['e_x'] <= 0.5 * pm['e_base'],
                        '(2) paired CI of e_base - e_x > 0': pm['diff_ci'][1] > 0,
                        '(3) |median - 21.5|/21.5 <= 10%': abs(med - PAPER_MEDIAN) / PAPER_MEDIAN <= 0.10,
                        '(4) |kappa - 0.137|/0.137 <= 10%': abs(kap - PAPER_KAPPA) / PAPER_KAPPA <= 0.10,
                        '(5) three trends': all(trends.values())}
                S['criteria'] = dict(paired=pm, checks=crit, explains=all(crit.values()))
            summ[key] = S
            run.log(key, json.dumps(S['anchors'], default=float, ensure_ascii=False),
                    json.dumps(S.get('criteria', {}), default=float, ensure_ascii=False))
    run.save_json('summary.json', dict(acceptance=acc, formula_checks=fc, noise_stats=nstats, configs=summ))
    run.finish(acc['pass'])


if __name__ == '__main__':
    main()
