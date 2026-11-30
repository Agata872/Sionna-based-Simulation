"""M4-01 验收（任务书“判据、输出和资源”第 1 条；plan §7.2）：独立控制流与主实现逐项对照。

状态：先导布局 800–803 × 三档噪声（12 个），功率裕度取临时 k = 2，SE 裕度 δ ∈ {0, 0.01}（检验门限路径）。
小域：每个 PRG 取主实现候选库链的首（全开）、尾（最小 n）与中间节点（3 × 3 = 9 对），另从完整库积按种子 [4, d, |噪声|] 抽 20 对。
独立控制流（不经过 lib4/score4/bill4/arms4 的求解路径）：
  T：m2/d05_indep 的 pinv ZF 与显式循环 MRT（整 RU 掩码），按 D05 取最大；理想 SE：d05_indep.zf_single；
  候选库：链用 m2/methods2.greedy_back（M2 同一调用路径），交换与整 RU 掩码用显式循环与 zf_single 重建；
  每个激活对、每个配置：新建 cand3.State（自行生成符号样本）+ exp50.cs_init + exp3.Score.exact 整状态直算 (c, SE, 功率可行)；
    账单：ledger3.build_slot 完整序列化（真实 RU 编号、零净荷）+ parse3 逐帧反解析；
  各臂：显式 Python 循环与元组比较（同一并列规则），与主实现（向量化 lexsort）比较可行性、最优账单、n、所选组合；
  入选解：在新建状态上用 exp3.blind 复核（复核样本两侧 SE、独立功率流、完整账本），与主实现的盲测比较。
主实现另在完整库上检查：J_Δ 随 Δ 单调、包含关系（J0 ≤ S0tie ≤ S0、J_Δ ≤ S_Δ、J_∞ ≤ N）、原嵌套无同配置更少天线的可行解、
  在线求解（按账单升序按需打分）= 枚举。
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
import cand3 as C
import exp3 as E
import exp50 as X
import lib4 as Lb
import score4 as S

import d05_indep as DI
import env2
import methods2 as mt

TOL = 1e-9
KAPPA = 0.98
DELTAS_ACC = (0.0, 0.01)


def indep_T(D, groups, s2):
    N = Lb.N_RU
    ru_sets = [np.array([(s >> n) & 1 for n in range(N)], bool) for s in range(1, 2 ** N)]
    ref_zf, ref_mrt, legal = 0.0, 0.0, True
    for g in groups:
        zf = [DI.zf_single(D['Hh'][g], D['H'][g], np.repeat(r, Lb.K), [s2]) for r in ru_sets]
        mrt = [DI.mrt_single(D['Hh'][g], D['H'][g], r, [s2]) for r in ru_sets]
        ref_zf += max(float(x[0][0]) for x in zf)
        lg = [x for x in mrt if x[0]]
        legal &= bool(lg)
        if lg:
            ref_mrt += max(float(x[1][0]) for x in lg)
    F_ref = 'mrt' if (legal and ref_mrt > ref_zf) else 'zf'
    return KAPPA * (ref_mrt if F_ref == 'mrt' else ref_zf) / Lb.B, F_ref


def v_ind(D, g, mask, s2):
    return float(DI.zf_single(D['Hh'][g], D['H'][g], np.asarray(mask, bool), [s2])[0][0])


def ref_arms(dom, val, bill, nmap, rid, T, delta, hi, F):
    """显式循环的各臂（与 arms4 同一定义与并列规则）。dom：[(i, j)]；val[(i, j, f)] = (se, ok)；bill 同键。"""
    def q(p, f):
        se, ok = val[(p[0], p[1], f)]
        return ok and se >= T * (1 + delta) - TOL
    ideal = [p for p in dom if rid[p] >= T - TOL]
    out = {}
    if not ideal:
        return {a: None for a in A.ARMS}, None
    n0 = min(nmap[p] for p in ideal)
    a0 = min((p for p in ideal if nmap[p] == n0), key=lambda p: (-rid[p], p))

    def S_(p, f):
        return val[(p[0], p[1], f)][0]

    def pack(p, f):
        return None if p is None else (p[0], p[1], f, bill[(p[0], p[1], f)], nmap[p])
    c = [(bill[(*a0, f)], -S_(a0, f), f) for f in range(F) if q(a0, f)]
    out['S0'] = pack(a0, min(c)[2]) if c else None
    c = [(bill[(*p, f)], -S_(p, f), p[0], p[1], f) for p in ideal if nmap[p] == n0 for f in range(F) if q(p, f)]
    out['S0tie'] = pack((min(c)[2], min(c)[3]), min(c)[4]) if c else None
    for name, dl in [('J0', None)] + [(f'J{A.dname(x)}', x) for x in A.DELTAS]:
        nb = n0 if dl is None else (math.inf if math.isinf(dl) else n0 + math.floor(Lb.B * dl + 1e-12))
        c = [(bill[(*p, f)], nmap[p], -S_(p, f), p[0], p[1], f) for p in dom if nmap[p] <= nb for f in range(F) if q(p, f)]
        out[name] = pack((min(c)[3], min(c)[4]), min(c)[5]) if c else None
    for dl in A.DELTAS:
        nb = math.inf if math.isinf(dl) else n0 + math.floor(Lb.B * dl + 1e-12)
        c = [(bill[(*p, hi)], nmap[p], -S_(p, hi), p[0], p[1]) for p in dom if nmap[p] <= nb and q(p, hi)]
        if not c:
            out[f'S{A.dname(dl)}'] = None
            continue
        pa = (min(c)[3], min(c)[4])
        c2 = [(bill[(*pa, f)], -S_(pa, f), f) for f in range(F) if q(pa, f)]
        out[f'S{A.dname(dl)}'] = pack(pa, min(c2)[2])
    best = []
    for f in range(F):
        fe = [p for p in dom if q(p, f)]
        if not fe:
            continue
        nf = min(nmap[p] for p in fe)
        p = min((p for p in fe if nmap[p] == nf), key=lambda p: (bill[(*p, f)], -S_(p, f), p))
        best.append((bill[(*p, f)], nf, -S_(p, f), f, p))
    out['N'] = pack(min(best)[4], min(best)[3]) if best else None
    return out, dict(n0=n0, a0=a0)


def as_tuple(s):
    return None if s is None else (s['i'], s['j'], s['f'], s['bill'], s['n'])


def accept_job(args):
    d, noise, cfg = args
    cm.single_thread()
    cm.torch_single()
    t0 = time.perf_counter()
    res = dict(d=d, noise=noise, checks={}, worst={})
    su = Lb.setup(d, noise)
    D, groups, s2 = su['D'], su['groups'], su['s2']
    # 1) T 与理想 SE
    T_ind, F_ind = indep_T(D, groups, s2)
    res['worst']['T_abs'] = abs(T_ind - su['T'])
    res['checks']['F_ref'] = F_ind == su['ref']['F_ref']
    lib = su['lib']
    vdiff = 0.0
    for g in range(2):
        for m, v in zip(lib[g]['masks'], lib[g]['v']):
            vdiff = max(vdiff, abs(v_ind(D, groups[g], m, s2) - v))
    res['worst']['ideal_v_abs'] = vdiff
    # 2) 候选库的独立重建
    lib_ok = True
    for g in range(2):
        sc = mt.PRGScorer(D['Hh'][groups[g]], D['H'][groups[g]], env2.P_MAX, s2, 'zf', Lb.K)
        ch = [int(k) for k in Lb.keys_of(mt.greedy_back(sc, Lb.M, Lb.U))]
        chain_ok = ch == lib[g]['chain']
        swaps = []
        for key in ch[1:]:
            m = Lb.mask_of(key)
            best = None
            for out_ in np.flatnonzero(m):
                for in_ in np.flatnonzero(~m):
                    s_ = m.copy()
                    s_[out_], s_[in_] = False, True
                    v = v_ind(D, groups[g], s_, s2)
                    kk = int(Lb.keys_of(s_))
                    if np.isfinite(v) and (best is None or v > best[0] + 1e-12 or (abs(v - best[0]) <= 1e-12 and kk < best[1])):
                        best = (v, kk)
            if best is not None:
                swaps.append(best[1])
        ru = [int(Lb.keys_of(np.repeat(np.array([(s >> n) & 1 for n in range(Lb.N_RU)], bool), Lb.K)))
              for s in range(1, 2 ** Lb.N_RU)]
        keys = sorted(set(ch) | set(swaps) | set(ru))
        lib_ok &= chain_ok and swaps == lib[g]['swaps'] and keys == [int(k) for k in lib[g]['keys']]
        res['checks'][f'chain_g{g}'] = chain_ok
    res['checks']['library'] = lib_ok
    res['coverage'] = su['coverage']
    if su['coverage'] != 'ok':
        # 库内理想不可行：独立完整天线域枚举（d05_indep.zf_enum，pinv）复核“候选库/完整域不可行”的分类
        ub = 0.0
        for g in range(2):
            best, _, _ = DI.zf_enum(D['Hh'][groups[g]], [s2])
            ub += float(np.max(best[0][np.isfinite(best[0])]))
        cls = 'library_infeasible' if ub / Lb.B >= T_ind - TOL else 'full_infeasible'
        res['checks']['coverage_class'] = cls == su['coverage']
        res['worst'].update(ub_abs=abs(ub / Lb.B - su['ub_full_domain']), se=0.0, bill=0, parse=0.0, c_neq=0, ok_neq=0,
                            two_sides=0.0, chk_se=0.0, chk_bytes=0, chk_power=0.0)
        res.update(arms_equal={}, arms_detail={}, full_checks={}, power_violations_provisional_k=0, n_pairs=0,
                   seconds=time.perf_counter() - t0)
        return res
    res['checks']['coverage_class'] = True
    res['worst']['ub_abs'] = 0.0
    # 3) 小域
    idx = [{int(k): i for i, k in enumerate(lib[g]['keys'])} for g in range(2)]
    fixed = []
    for g in range(2):
        ch = lib[g]['chain']
        fixed.append([idx[g][ch[0]], idx[g][ch[len(ch) // 2]], idx[g][ch[-1]]])
    dom = [(i, j) for i in fixed[0] for j in fixed[1]]
    rng = np.random.default_rng([4, d, abs(noise)])
    rest = [(i, j) for i in range(len(lib[0]['keys'])) for j in range(len(lib[1]['keys'])) if (i, j) not in dom]
    dom += [rest[t] for t in sorted(rng.choice(len(rest), size=20, replace=False))]
    allowed = np.zeros(su['n'].shape, bool)
    for p in dom:
        allowed[p] = True
    su_s = Lb.setup(d, noise, allowed=allowed)
    base = S.Base(su_s)
    rows = [sorted({p[0] for p in dom}), sorted({p[1] for p in dom})]
    mg = S.power_margins(cfg['m_q'], cfg['k'])
    worst = dict(se=0.0, bill=0, parse=0.0, c_neq=0, ok_neq=0, two_sides=0.0, chk_se=0.0, chk_bytes=0, chk_power=0.0)
    arm_cmp, arm_detail, power_viol = {}, {}, 0
    full_checks = {}
    for split in S.SPLITS:
        F = len(S.FAM[split])
        hi = S.HIGH_IDX[split]
        tab = S.tables(base, split, mg[split], rows=rows)
        Kb = Bl.state_bills(lib, split, np.array(cfg['bill'][split]))
        # 独立：逐激活对、逐配置
        val, bill, sts = {}, {}, {}
        for p in dom:
            m0, m1 = lib[0]['masks'][p[0]], lib[1]['masks'][p[1]]
            st = C.State(d, noise, [m0, m1], T_ind)
            sc = E.Score(st, split, mg[split], {})
            sts[p] = sc
            for f in range(F):
                qmap, wmap = S.qw(split, S.FAM[split][f])
                cs, se, ok, _ = sc.exact(qmap, wmap, X.cs_init(sc, qmap, wmap))
                val[(p[0], p[1], f)] = (se, ok)
                b_, wpar = Bl.serialized_bytes(st, split, S.FAM[split][f], parse=True)
                bill[(p[0], p[1], f)] = b_
                se_loc = (tab['v'][0][p[0], f] + tab['v'][1][p[1], f]) / Lb.B
                ok_loc = bool(tab['ok'][0][p[0], f] and tab['ok'][1][p[1], f])
                worst['se'] = max(worst['se'], abs(se - se_loc))
                worst['bill'] = max(worst['bill'], abs(int(b_) - int(Kb[p[0], p[1], f])))
                worst['parse'] = max(worst['parse'], wpar)
                worst['c_neq'] += int([float(x) for x in cs] != [float(tab['c'][0][p[0], f]), float(tab['c'][1][p[1], f])])
                worst['ok_neq'] += int(ok != ok_loc)
        nmap = {p: 2 * (int(lib[0]['sizes'][p[0]]) + int(lib[1]['sizes'][p[1]])) for p in dom}
        rid = {p: (v_ind(D, groups[0], lib[0]['masks'][p[0]], s2) + v_ind(D, groups[1], lib[1]['masks'][p[1]], s2)) / Lb.B
               for p in dom}
        for dl in DELTAS_ACC:
            ref, info = ref_arms(dom, val, bill, nmap, rid, T_ind, dl, hi, F)
            main, fb, diag = A.arms_split(su_s, tab, Kb, dl, hi)
            same = {a: ref[a] == as_tuple(main[a]) for a in A.ARMS}
            arm_cmp[f'{split}|{dl}'] = same
            arm_detail[f'{split}|{dl}'] = dict(n0_ref=None if info is None else info['n0'], n0_main=su_s['n0'],
                                               a0_ref=None if info is None else list(info['a0']), a0_main=su_s['a0'],
                                               feasible={a: ref[a] is not None for a in A.ARMS},
                                               bills={a: None if ref[a] is None else ref[a][3] for a in A.ARMS})
            # 入选解的复核 SE、功率与完整账本：主实现（共享视图）与独立（新建状态）
            for a in A.ARMS:
                s = main[a]
                if s is None:
                    continue
                f = S.FAM[split][s['f']]
                qmap, wmap = S.qw(split, f)
                dr, scm = S.direct(base, split, mg[split], s['keys'][0], s['keys'][1], f)
                bm = E.blind(scm, dict(qmap=qmap, wmap=wmap, c=dr['c']), su_s['T'])
                sci = sts[(s['i'], s['j'])]
                cs, _, _, _ = sci.exact(qmap, wmap, X.cs_init(sci, qmap, wmap))
                bi = E.blind(sci, dict(qmap=qmap, wmap=wmap, c=cs), T_ind)
                worst['chk_se'] = max(worst['chk_se'], abs(bm['se_est'] - bi['se_est']), abs(bm['se_true'] - bi['se_true']))
                worst['two_sides'] = max(worst['two_sides'], abs(bm['se_est'] - bm['se_true']), abs(bi['se_est'] - bi['se_true']))
                worst['chk_bytes'] = max(worst['chk_bytes'], abs(bm['bytes_full'] - bi['bytes_full']),
                                         abs(bm['bytes_full'] - s['bill']), int(bm['parse_bit_diff']), int(bi['parse_bit_diff']))
                worst['chk_power'] = max(worst['chk_power'], abs(bm['power_max_ratio'] - bi['power_max_ratio']))
                power_viol += int(not bm['power_ok'])
        # 完整库上的关系检查（主实现）
        tabF = S.tables(base, split, mg[split])
        suF = su
        for dl in DELTAS_ACC:
            out, fb, diag = A.arms_split(suF, tabF, Kb, dl, hi)
            rel = A.check_relations(out, suF)
            se3, Q = A.q_matrix(suF, tabF, dl)
            nested_ok = True
            for f in range(F):
                qf = Q[:, :, f]
                if qf.any() and out['N'] is not None and out['N']['f'] == f:
                    nested_ok &= not (qf & (suF['n'] < out['N']['n'])).any()
            lz = S.LazyTable(base, split, mg[split])
            onl = {}
            for dd in (0.0,) + A.DELTAS:
                nb = suF['n0'] if dd == 0.0 else A.budget(suF['n0'], dd)
                name = 'J0' if dd == 0.0 else f'J{A.dname(dd)}'
                oj = A.online_J(suF, lz, Kb, dl, nb)
                onl[name] = (None if oj is None else (oj['i'], oj['j'], oj['f'], oj['bill'])) == \
                    (None if out[name] is None else (out[name]['i'], out[name]['j'], out[name]['f'], out[name]['bill']))
                if dd > 0:
                    os_ = A.online_S(suF, lz, Kb, dl, nb, hi)
                    nm = f'S{A.dname(dd)}'
                    onl[nm] = (None if os_ is None else (os_['i'], os_['j'], os_['f'], os_['bill'])) == \
                        (None if out[nm] is None else (out[nm]['i'], out[nm]['j'], out[nm]['f'], out[nm]['bill']))
            # 小域与完整库：J_∞(完整) ≤ J_∞(小域)
            small, _, _ = A.arms_split(su_s, tab, Kb, dl, hi)
            incl = (small['Jinf'] is None) or (out['Jinf'] is not None and out['Jinf']['bill'] <= small['Jinf']['bill'])
            full_checks[f'{split}|{dl}'] = dict(relations_bad=rel, nested_no_fewer=nested_ok, online_equal=onl,
                                                jinf_full_le_small=bool(incl),
                                                feasible={a: out[a] is not None for a in A.ARMS},
                                                n_q=int(Q.sum()), J0_below_n0=diag.get('J0_below_n0'))
    res['worst'].update(worst)
    res['arms_equal'] = arm_cmp
    res['arms_detail'] = arm_detail
    res['full_checks'] = full_checks
    res['power_violations_provisional_k'] = power_viol
    res['n_pairs'] = len(dom)
    res['seconds'] = time.perf_counter() - t0
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    run = cm.Run('m4_accept', vars(a), tag=a.tag)
    v1r = json.loads((cm.RESULTS_DIR / 'm3_val1r_20261129' / 'calibration.json').read_text())
    bill = {s: Bl.pattern_table(s).tolist() for s in S.SPLITS}
    cfg = dict(k=2.0, m_q=v1r['margins'], bill=bill)
    # 先导 800–803 中 803 的 −70/−50 dBm 在完整天线域也不可行（M4-P1），可比较的状态只有 10 个；
    # 另加未用于任何集合的布局 804 三档，使可比较状态 ≥ 12（偏离已在报告中披露）。
    items = [(d, n) for d in cm.LAYOUTS['pilot'] + [804] for n in cm.NOISES]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(accept_job, [(d, n, cfg) for d, n in items], chunksize=1))
    W = {k: max(r['worst'][k] for r in res) for k in res[0]['worst']}
    checks = dict(
        T_le_1e8=W['T_abs'] <= 1e-8, ideal_v_le_1e8=W['ideal_v_abs'] <= 1e-8,
        F_ref=all(r['checks']['F_ref'] for r in res), library=all(r['checks']['library'] for r in res),
        coverage_class=all(r['checks']['coverage_class'] for r in res), ub_le_1e8=W['ub_abs'] <= 1e-8,
        n_comparable_ge_12=sum(r['coverage'] == 'ok' for r in res) >= 12,
        local_vs_direct_se_le_1e8=W['se'] <= 1e-8, c_identical=W['c_neq'] == 0, ok_identical=W['ok_neq'] == 0,
        bill_diff_0=W['bill'] == 0, parse_diff_0=W['parse'] == 0,
        arms_equal=all(all(v.values()) for r in res for v in r['arms_equal'].values()),
        chk_se_le_1e8=W['chk_se'] <= 1e-8, two_sides_le_1e12=W['two_sides'] <= 1e-12, chk_bytes_0=W['chk_bytes'] == 0,
        relations=all(not v['relations_bad'] for r in res for v in r['full_checks'].values()),
        nested_no_fewer=all(v['nested_no_fewer'] for r in res for v in r['full_checks'].values()),
        online_equal=all(all(v['online_equal'].values()) for r in res for v in r['full_checks'].values()),
        jinf_full_le_small=all(v['jinf_full_le_small'] for r in res for v in r['full_checks'].values()))
    summ = dict(n_states=len(res), worst=W, checks=checks, all_pass=all(checks.values()),
                power_violations_provisional_k2=sum(r['power_violations_provisional_k'] for r in res),
                wall_s=time.perf_counter() - t0)
    run.save_json('accept_rows.json', res)
    run.save_json('accept_summary.json', summ)
    run.log('验收', json.dumps(summ, ensure_ascii=False, default=cm.jd))
    run.finish(bool(summ['all_pass']))


if __name__ == '__main__':
    main()
