"""DFH-20261203-01 · 16 RU 整 RU 后向链位宽扫描（登记见主题根 experiments.md，计划 plan.md 同名节）。

口径（plan.md DFH-20261203-01；模型、编解码、账本与打分复用 model_dfh / m2 / m3 / m4，不改动）：
- env2 M = 64（16 RU × 4 天线，n_col = 8，8 行），U = 4，B = 50，PRG = 2，64QAM，完美 CSI，P_max = 10 mW/天线/PRB，
  噪声 −90/−70/−50 dBm，信道根种子 20261129（M ≠ 16 时种子末尾追加 M）。
- D05：每个 PRG 在全部 2^16 − 1 = 65535 个整 RU 子集上取理想 ZF 最大值与合法 MRT 最大值（zf2.eval_masks，按 CHUNK 分块；
  S/I 项每个子集只算一次，三档噪声共用），T = 0.98·max(ΣZF, 合法 ΣMRT)/B。整 RU ZF 理想上限低于 T 的状态标 d05_zf_below_T。
- 链：每个 PRG 从全开开始逐级删去一个 RU，保留删后理想 ZF 值最大的子集（并列取掩码整数最小者）。每个 n = 1…16 所有 PRG 恰开 n 个 RU；
  链与 codec、切分无关（每个 (布局, 噪声) 一条），按构造逐 PRG 嵌套。
- 扫描：每个 (切分, 格式) 对全部 16 个 n 计算选码指标（model_dfh.Views：冻结功率样本 16 slot，限值 1 − 3·m_q；选码样本 1 slot
  真实重构 SE；判据 SE ≥ T·(1 + δ)），不提前停止；同时保存逐 PRG SE、c、功率比、状态级 SE/目标与 P0 线路字节（快路径账本）。
- 选点：最小筛选达标 n；随后独立复核（复核样本 SE ≥ T，128 slot 独立功率流最大比 ≤ 1）。状态：pass_verified / recheck_fail /
  no_candidate；另标 d05_zf_below_T。
- 见证（同族降位增补）：同 (布局, 噪声, 切分, 族)，9 位 pass_verified 于 n9；低位 w 于 n_w > n9 pass_verified；固定低位臂（w 于 n9 链状态）
  独立 SE < T；n_w 掩码逐 PRG 为 n9 掩码超集；wire(w, n_w) < wire(9, n9)。对初步见证补齐基准、固定低位与增补三臂的 128 slot 功率与
  完整序列化/逐帧反解析核对（--ser witness）；--ser all 另对全部选点做逐帧核对。
"""

import os

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'

import argparse                                                   # noqa: E402
import json                                                       # noqa: E402
import time                                                       # noqa: E402
import traceback                                                  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np                                                # noqa: E402

import common_dfh as cd                                           # noqa: E402

M16, K, U, PRG, B50 = 64, 4, 4, 2, 50
KAPPA = 0.98
TOL = 1e-9
NOISES = (-90, -70, -50)
LAY16 = dict(pilot=[4400, 4401], formal=list(range(4410, 4422)))
CHUNK = 4096
FAMS = ('bfp', 'bs', 'mu')
WIDTHS = tuple(range(9, 2, -1))
N_IND = 128


def popcount(x):
    return bin(int(x)).count('1')


# ---------------------------------------------------------------- D05 与链（每个布局一次，三档噪声共用 S/I 项）

def d05_layout(d, M=M16, B=B50, noises=NOISES, chunk=CHUNK, kappa=KAPPA):
    import env2
    import zf2
    t0 = time.perf_counter()
    N = M // K
    D = env2.drop(d, M, K, U, B, 0.0)
    groups = env2.prgs(B, PRG)
    G = len(groups)
    s2s = [env2.noise_mw(n) for n in noises]
    subs = np.arange(1, 1 << N, dtype=np.int64)
    S = len(subs)
    vz = np.full((len(noises), G, S), -np.inf)
    vm = np.full((len(noises), G, S), -np.inf)
    okz = np.zeros((G, S), bool)
    okm = np.zeros((G, S), bool)
    ant_ru = np.arange(M) // K
    for gi, g in enumerate(groups):
        for a in range(0, S, chunk):
            sb = subs[a:a + chunk]
            masks = ((sb[:, None] >> ant_ru[None]) & 1).astype(bool)
            e, _, ok, _ = zf2.eval_masks(D['Hh'][g], D['H'][g], masks, env2.P_MAX, s2s, 'zf', K)
            vz[:, gi, a:a + chunk] = e
            okz[gi, a:a + chunk] = ok
            em, _, ok, _ = zf2.eval_masks(D['Hh'][g], D['H'][g], masks, env2.P_MAX, s2s, 'mrt', K)
            vm[:, gi, a:a + chunk] = em
            okm[gi, a:a + chunk] = ok
    t_eval = time.perf_counter() - t0
    pop = np.array([popcount(s) for s in subs])
    idx_pop = {n: np.flatnonzero(pop == n) for n in range(1, N + 1)}
    out = dict(d=d, M=M, N=N, B=B, G=G, n_subsets=int(S), chunk=chunk, zf_rank_ok=int(okz.sum()), mrt_legal_masks=int(okm.sum()),
               seconds_eval=t_eval, noises={})
    mrt_legal = bool(okm.any(1).all())
    for k, noise in enumerate(noises):
        z = vz[k]
        ref_zf = float(np.sum(z.max(1)))
        ref_mrt = float(np.sum(vm[k].max(1))) if mrt_legal else None
        F_ref = 'mrt' if (mrt_legal and ref_mrt > ref_zf) else 'zf'
        T = kappa * (ref_mrt if F_ref == 'mrt' else ref_zf) / B
        chain = np.zeros((N + 1, G), np.int64)
        for gi in range(G):
            cur = (1 << N) - 1
            chain[N, gi] = cur
            for n in range(N, 1, -1):
                cands = [cur & ~(1 << r) for r in range(N) if (cur >> r) & 1]
                vals = [float(z[gi, c - 1]) for c in cands]
                best = max(vals)
                cur = min(c for c, v in zip(cands, vals) if v == best)
                chain[n - 1, gi] = cur
        chain_v = np.array([[float(z[gi, chain[n, gi] - 1]) if n else 0.0 for gi in range(G)] for n in range(N + 1)])
        best_v = np.zeros((N + 1, G))
        best_s = np.zeros((N + 1, G), np.int64)
        for n in range(1, N + 1):
            ii = idx_pop[n]
            j = np.argmax(z[:, ii], axis=1)                          # 并列取第一个 = 整数最小
            best_v[n] = z[np.arange(G), ii[j]]
            best_s[n] = subs[ii[j]]
        out['noises'][str(noise)] = dict(
            noise=noise, T=float(T), F_ref=F_ref, se_ref_zf=ref_zf / B, se_ref_mrt=None if ref_mrt is None else ref_mrt / B,
            mrt_legal=mrt_legal, zf_ub=ref_zf / B, zf_reaches=bool(ref_zf / B >= T - TOL),
            zf_argmax=[int(subs[i]) for i in z.argmax(1)], mrt_argmax=[int(subs[i]) for i in vm[k].argmax(1)],
            chain=chain.tolist(), chain_v=chain_v.tolist(),
            chain_se=[float(np.sum(chain_v[n])) / B if n else None for n in range(N + 1)],
            best_size_se=[float(np.sum(best_v[n])) / B if n else None for n in range(N + 1)],
            best_size_subs=best_s.tolist(),
            chain_nested=bool(all((chain[n - 1, gi] & chain[n, gi]) == chain[n - 1, gi] for n in range(2, N + 1)
                                  for gi in range(G))),
            chain_popcount_ok=bool(all(popcount(chain[n, gi]) == n for n in range(1, N + 1) for gi in range(G))))
    out['seconds'] = time.perf_counter() - t0
    return out


def d05_job(args):
    d, M, B = args
    cd.single_thread()
    return d05_layout(d, M, B)


# ---------------------------------------------------------------- 扫描作业（布局, 噪声, 切分, 族）

def make_su(info, nz):
    """model_dfh.Views 所需的状态字典（与 model_dfh.setup 同字段子集）。"""
    import env2
    d, M, B = info['d'], info['M'], info['B']
    D = env2.drop(d, M, K, U, B, 0.0)
    return dict(d=d, noise=nz['noise'], M=M, N=M // K, B=B, G=B // PRG, D=D, groups=env2.prgs(B, PRG),
                s2=env2.noise_mw(nz['noise']), T=nz['T'], F_ref=nz['F_ref'], zf_ub=nz['zf_ub'], zf_reaches=nz['zf_reaches'])


def fam_formats16(split, fam):
    import model_dfh as MD
    out = [(fam, w) for w in WIDTHS]
    if fam == 'bfp' and split == '7-2x':
        out.append(MD.MOD)                                        # Cat B 固定 64QAM 调制压缩单点参照
    return out


def eval_point(V, MD, split, subs, qmap, su, power=True, ser=False):
    ev = V.evaluate(split, subs, qmap)
    sc = V.score_for(split, subs)
    sol = MD.make_sol(split, qmap, ev['c'], su['G'])
    t = time.perf_counter()
    b = MD.blind(sc, sol, su['T'], power=power, ser=ser, n_ind=N_IND)
    out = dict(se_est=b['se_est'], se_true=b['se_true'], attain_true=b['attain_true'], attain_est=b['attain_est'],
               seconds=time.perf_counter() - t)
    if power:
        out.update(power_max_ratio=b['power_max_ratio'], power_se=b['power_se'], power_n=b['power_n'],
                   power_ok=b['power_ok'])
    if ser:
        s = b['ser']
        out['ser'] = dict(ok=s['ok'], bad=s['bad'], checks=s['checks'], total=s['total'])
    return out


def sweep_job(args):
    info, noise, split, fam, ser_mode = args
    cd.single_thread()
    cd.set_dims(info['M'])
    import model_dfh as MD
    t0 = time.perf_counter()
    nz = info['noises'][str(noise)]
    mt = MD.margin_table()
    su = make_su(info, nz)
    V = MD.Views(su, mt)
    N, G, B = su['N'], su['G'], su['B']
    chain = nz['chain']
    fmts = fam_formats16(split, fam)
    d = info['d']
    row = dict(d=d, noise=noise, split=split, fam=fam, M=info['M'], N=N, B=B, G=G, T=nz['T'], F_ref=nz['F_ref'],
               se_ref_zf=nz['se_ref_zf'], se_ref_mrt=nz['se_ref_mrt'], mrt_legal=nz['mrt_legal'], zf_ub=nz['zf_ub'],
               zf_reaches=nz['zf_reaches'], chain=chain, chain_se=nz['chain_se'], best_size_se=nz['best_size_se'],
               seeds=dict(channel_root=20261129, ue=[20261129, d, 0, info['M']], los=[20261129, d, 1, K, info['M']],
                          small=[20261129, d, 2, info['M']],
                          symbols={k: [c, d, abs(noise), 'i'] for k, c in (('sel', 1), ('chk', 2), ('pow', 3), ('ind', 194))}),
               margins={MD.name(q): dict(m_q=mt['m_q'][split][str(q)], power_limit=1 - mt['mg'][split][str(q)],
                                         delta=mt['delta'][split][MD.name(q)], src_m=mt['src_m'][split][MD.name(q)],
                                         src_delta=mt['src_delta'][split][MD.name(q)]) for q in fmts},
               margin_files=mt['files'], ser_mode=ser_mode)
    tm = {}
    scan = {}
    for q in fmts:
        t = time.perf_counter()
        qmap = MD.uniform(q, B)
        tgt = V.target(split, qmap)
        pts = []
        for n in range(1, N + 1):
            subs = chain[n]
            ev = V.evaluate(split, subs, qmap)
            bl = MD.bill(split, subs, qmap, B, N)
            pts.append(dict(n=n, se=ev['se'], ok_power=ev['ok'], feasible=V.feasible(split, ev, qmap), r_max=max(ev['r']),
                            c=ev['c'], v=ev['v'], wire=bl['wire'], frame=bl['frame'], frames=bl['frames'],
                            peak_wire=bl['peak_wire'], ru_prg=n * G))
        feas = [p['n'] for p in pts if p['feasible']]
        n_sel = feas[0] if feas else None
        scan[MD.name(q)] = dict(fmt=MD.name(q), width=None if q[0] == 'mod' else q[1], target=tgt,
                                delta=mt['delta'][split][MD.name(q)], power_limit=1 - mt['mg'][split][str(q)], pts=pts,
                                n_sel=n_sel, feasible_ns=feas,
                                screen_nonmonotone=bool(feas and feas != list(range(feas[0], N + 1))))
        tm['scan_' + MD.name(q)] = time.perf_counter() - t
    # 选点独立复核
    for q in fmts:
        s = scan[MD.name(q)]
        t = time.perf_counter()
        if s['n_sel'] is None:
            s['status'] = 'no_candidate'
        else:
            s['check'] = eval_point(V, MD, split, chain[s['n_sel']], MD.uniform(q, B), su, power=True,
                                    ser=(ser_mode == 'all'))
            ok = s['check']['attain_true'] and s['check']['power_ok']
            if ser_mode == 'all':
                ok = ok and s['check']['ser']['ok']
            s['status'] = 'pass_verified' if ok else 'recheck_fail'
            s['wire_sel'] = s['pts'][s['n_sel'] - 1]['wire']
        s['d05_zf_below_T'] = not nz['zf_reaches']
        tm['check_' + MD.name(q)] = time.perf_counter() - t
    row['scan'] = scan
    # 同族降位增补见证
    t = time.perf_counter()
    row['witness'] = witnesses(V, MD, split, fam, scan, chain, su, ser_mode)
    tm['witness'] = time.perf_counter() - t
    row['n_local'] = V.n_local
    row['timing'] = tm
    row['seconds'] = time.perf_counter() - t0
    return row


def witnesses(V, MD, split, fam, scan, chain, su, ser_mode):
    """9 位基准 → 每个低位 w 的分类；初步净节省见证补齐三臂完整检查。"""
    B = su['B']
    base = scan[f'{fam}9']
    out = dict(base_status=base['status'], items=[])
    if base['status'] != 'pass_verified':
        return out
    n9 = base['n_sel']
    w9 = base['pts'][n9 - 1]['wire']
    base_full = None
    for w in WIDTHS[1:]:
        s = scan[f'{fam}{w}']
        it = dict(w=w, n9=n9, wire9=w9, status_w=s['status'], n_w=s['n_sel'])
        if s['status'] != 'pass_verified':
            it['kind'] = 'low_not_verified'
            out['items'].append(it)
            continue
        nw = s['n_sel']
        ww = s['pts'][nw - 1]['wire']
        it.update(wire_w=ww, saving=1 - ww / w9)
        if nw < n9:
            it['kind'] = 'fewer_rus_than_9bit'
        elif nw == n9:
            it['kind'] = 'same_n'
        else:
            sup = all((chain[n9][g] & chain[nw][g]) == chain[n9][g] for g in range(su['G']))
            fl = eval_point(V, MD, split, chain[n9], MD.uniform((fam, w), B), su, power=True, ser=False)
            it.update(superset=sup, fixed_low=fl, fixed_low_screen=dict(
                se=s['pts'][n9 - 1]['se'], feasible=s['pts'][n9 - 1]['feasible'], ok_power=s['pts'][n9 - 1]['ok_power']))
            if fl['attain_true']:
                it['kind'] = 'fixed_low_attains_indep'
            elif ww >= w9:
                it['kind'] = 'augment_no_saving'
            elif not sup:
                it['kind'] = 'not_superset'
            else:
                it['kind'] = 'prelim_witness'
            if it['kind'] == 'prelim_witness' and ser_mode in ('witness', 'all'):
                if base_full is None:
                    base_full = eval_point(V, MD, split, chain[n9], MD.uniform((fam, 9), B), su, power=True, ser=True)
                fl_full = eval_point(V, MD, split, chain[n9], MD.uniform((fam, w), B), su, power=True, ser=True)
                au_full = eval_point(V, MD, split, chain[nw], MD.uniform((fam, w), B), su, power=True, ser=True)
                arms = dict(base=base_full, fixed_low=fl_full, augment=au_full)
                it['arms'] = arms
                ok = (all(a['power_ok'] and a['ser']['ok'] for a in arms.values()) and base_full['attain_true'] and
                      au_full['attain_true'] and not fl_full['attain_true'] and
                      au_full['ser']['total']['wire'] < base_full['ser']['total']['wire'] and
                      au_full['ser']['total']['wire'] == ww and base_full['ser']['total']['wire'] == w9)
                it['verified'] = bool(ok)
        out['items'].append(it)
    return out


# ---------------------------------------------------------------- 运行阶段

def run_phase(a, run, layouts):
    import model_dfh as MD                                        # noqa: F401  （父进程：依赖快照）
    (run.dir / 'd05').mkdir(exist_ok=True)
    (run.dir / 'rows').mkdir(exist_ok=True)
    t0 = time.perf_counter()
    fails = []
    infos = {}
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(d05_job, (d, a.M, a.B)): d for d in layouts}
        for f in as_completed(futs):
            d = futs[f]
            try:
                infos[d] = f.result()
            except Exception as e:                               # noqa: BLE001
                fails.append(dict(item=['d05', d], error=repr(e), tb=traceback.format_exc()))
                run.log('D05 失败', d, repr(e))
                continue
            run.save_json(f'd05/{d}.json', infos[d])
            run.log('D05', d, f"{infos[d]['seconds']:.1f}s",
                    {k: (round(v['T'], 4), v['F_ref'], v['zf_reaches']) for k, v in infos[d]['noises'].items()})
        run.meta['d05_wall'] = time.perf_counter() - t0
        items = [(infos[d], n, s, f, a.ser) for s in a.splits for d in layouts if d in infos for n in a.noises
                 for f in a.fams]
        items.sort(key=lambda x: (x[2] != '7-1', x[1] != -90))      # 7-1、−90 dBm 先提交（耗时长）
        run.log('扫描作业数', len(items), 'workers', a.workers)
        futs = {ex.submit(sweep_job, it): it for it in items}
        for f in as_completed(futs):
            it = futs[f]
            key = f'{it[0]["d"]}_{it[1]}_{it[2]}_{it[3]}'
            try:
                r = f.result()
            except Exception as e:                               # noqa: BLE001
                fails.append(dict(item=key, error=repr(e), tb=traceback.format_exc()))
                run.log('作业失败', key, repr(e))
                continue
            run.save_json(f'rows/{key}.json', r)
            st = {k: (v['n_sel'], v['status'][:6]) for k, v in r['scan'].items()}
            wit = [(x['w'], x.get('kind'), x.get('verified')) for x in r['witness']['items'] if x.get('kind') == 'prelim_witness']
            run.log('完成', key, f"{r['seconds']:.1f}s", st, 'witness', wit)
    wall = time.perf_counter() - t0
    run.meta.update(wall_seconds=wall, n_jobs=len(items), n_failed=len(fails))
    run.save_json('failures.json', fails)
    run.log('墙钟', f'{wall:.1f}s', '失败', len(fails))
    return not fails


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--phase', required=True, choices=('pilot', 'formal'))
    p.add_argument('--layouts', type=int, nargs='*', default=None)
    p.add_argument('--noises', type=int, nargs='*', default=list(NOISES))
    p.add_argument('--splits', nargs='*', default=['7-1', '7-2x'])
    p.add_argument('--fams', nargs='*', default=list(FAMS))
    p.add_argument('--ser', default='witness', choices=('none', 'witness', 'all'))
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--M', type=int, default=M16)
    p.add_argument('--B', type=int, default=B50)
    p.add_argument('--name', default=None)
    p.add_argument('--tag', default=None)
    a = p.parse_args()
    assert a.workers <= 16, '任务书：最多 16 个单线程进程'
    layouts = a.layouts if a.layouts else LAY16[a.phase]
    allowed = set(LAY16['pilot']) | set(LAY16['formal'])
    assert all(d in allowed for d in layouts), '只用 plan.md 指定的 16 RU 先导/正式布局'
    cd.set_dims(a.M)
    run = cd.Run(a.name or f's16_{a.phase}', vars(a), a.tag)
    cd.main_guard(run, lambda r: run_phase(a, r, layouts))


if __name__ == '__main__':
    main()
