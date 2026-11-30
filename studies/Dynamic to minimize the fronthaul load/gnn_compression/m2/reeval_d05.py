"""M2-02：按 D05 的共同参考重算 M2 主单元（任务书 tasks/brief_M2_02.md 最新版；plan §2.2、§5；decisions D05、D19）。

单元：K = 4、U = 4、B = 4、PRG = 2、ε = 0（M2-01 主单元），测试布局 500–699，噪声 −90/−80/−70/−60/−50 dBm；
  原始 CSI 由 env2.drop 按 M2-01 的种子重新生成（与 m2_exact 相同的调用）。
共同目标（plan §2.2：状态内 F 固定，不逐 PRG 混用 F）：
  SE_ref,ZF  = Σ_g max_{整 RU 掩码} v̂_g^ZF / B；
  SE_ref,MRT = Σ_g max_{整 RU 合法掩码} v̂_g^MRT / B；只有每个 PRG 都存在满足原稿映射与全 UE 覆盖的整 RU 掩码时才合法，
               否则该状态无合法 MRT 参考，不进入 max；
  T = 0.98 · max_{合法 F} SE_ref,F，所有 ZF 天线级策略共用。
ZF 精确可行：Σ_g max_{全部 |S| ≥ U 掩码} v̂_g^ZF ≥ B·T − 1e-9（与 DP 的达标容差相同）。
  不可行状态不进入 ZF 条件比较，但计入全测试集分母；不以 ZF 整 RU 参考值判可行。
状态类别：mrt_illegal（无合法 MRT 参考，T 不变）、mrt_le_zf（MRT 合法但不高于 ZF，T 不变）、
  t_up_ru_ok（T 上升，ZF 整 RU 参考仍达标）、t_up_ant_only（T 上升，只有天线级子集能达标）、zf_infeasible（ZF 全部掩码都低于 T）。
方法（M2-01 的同一实现与调用路径，只换目标）：
  run_exact2.job 的 exact、ru_level、all_on、ru_count、greedy_back、rank_power、rank_q、oracle_true（整表查表打分）；
  eval2.learned 的 GNN 与无 MP（3 个种子，冻结模型 m2_train_20261129，gnn2.decode_state）。
  每个状态同时按 D05 的 T 与 M2-01 的固定 ZF-T 求解；后者与 m2_exact/rows.json、m2_eval/small.json 逐项回归。
  回退：沿 M2-01 的冻结规则用 ZF 整 RU 参考激活；它在 t_up_ant_only 状态达不到 T，另记。
统计：summarize2.zf_cell / passline（同一布局聚类 bootstrap，2,000 次，种子 0）；比较集为 D05 下 ZF 精确可行的状态。
阶段：
  --phase pilot：10 个状态（按 m2_exact rows.json 与 labels_main.npz 的只读分类，每类取前 2 个）重算，
                 与 rows.json（main、mrt_k4）、labels_main.npz、small.json 核对，并测时、估计全量耗时；
  --phase full ：全部测试状态 + 回归核对 + 汇总 + 计时 + M3 候选冻结输入。
输出 results/m2_d05_reeval_20261129/<phase>/（metadata、源码快照、日志、状态、原始行）；子目录已存在且非空则拒绝。
"""

import argparse
import datetime as dt
import json
import os
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import common2 as cm
import env2
import methods2 as mt
import run_exact2 as RE
import summarize2 as SM
import zf2

NOISES = (-90, -80, -70, -60, -50)
KAPPA = RE.KAPPA
C = dict(M=16, K=4, U=4, B=4, P=2, eps=0.0)
SEEDS = (17, 37, 71)
LEARNED = tuple(f'{a}_s{s}' for a in ('gnn', 'nomp') for s in SEEDS)
METHODS = RE.METHODS
SCORED = ('all_on', 'ru_count', 'greedy_back', 'rank_power', 'rank_q')
CATS = ('mrt_illegal', 'mrt_le_zf', 't_up_ru_ok', 't_up_ant_only', 'zf_infeasible')
TOL = 1e-9
TEST = list(env2.SPLITS['test'])
OUT = cm.RESULTS_DIR / 'm2_d05_reeval_20261129'
EXACT_DIR = cm.RESULTS_DIR / 'm2_exact_20261129'
EVAL_DIR = cm.RESULTS_DIR / 'm2_eval_20261129'
MODEL_DIR = cm.RESULTS_DIR / 'm2_train_20261129'
SUMMARY_DIR = cm.RESULTS_DIR / 'm2_summary_20261129'
CODEX_INFEASIBLE = {'-90': 6, '-80': 13, '-70': 21, '-60': 28, '-50': 29}       # Codex 的只读中间核算（用户转述）


class PhaseRun(cm.Run):
    """与 common2.Run 相同的归档，只是目录为 OUT/<phase>（OUT 为任务书指定的唯一目录）。"""

    def __init__(self, phase, params):                     # noqa: super().__init__ 按日期命名，这里固定目录
        self.dir = OUT / phase
        if self.dir.exists() and any(self.dir.iterdir()):
            raise FileExistsError(f'{self.dir} 已存在且非空，拒绝覆盖')
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / 'src').mkdir()
        for f in cm.M2_DIR.glob('*.py'):
            shutil.copy2(f, self.dir / 'src' / f.name)
        import torch
        meta = dict(name=f'm2_d05_reeval/{phase}', started=dt.datetime.now().isoformat(timespec='seconds'),
                    command=' '.join(sys.argv), cwd=os.getcwd(), python=sys.version.split()[0], numpy=np.__version__,
                    torch=torch.__version__, git=cm.git_commit(), params=params,
                    inputs=dict(exact=str(EXACT_DIR), eval=str(EVAL_DIR), models=str(MODEL_DIR), summary=str(SUMMARY_DIR)))
        (self.dir / 'metadata.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str))
        (self.dir / 'status').write_text('running\n')
        self._log = open(self.dir / 'log.txt', 'a', encoding='utf-8')


# ---------------------------------------------------------------- 只读分类（M2-01 原始行 + 标签，Codex 的核算方式）

def load_m2():
    rows = json.loads((EXACT_DIR / 'rows.json').read_text())
    main = {r['d']: r for r in rows if r['cell'] == 'main' and r['d'] in set(TEST)}
    mrt = {r['d']: r for r in rows if r['cell'] == 'mrt_k4'}
    z = np.load(EXACT_DIR / 'labels_main.npz')
    idx = {int(d): i for i, d in enumerate(z['layouts'])}
    assert tuple(int(n) for n in z['noises']) == NOISES
    eb = {d: z['exact_best'][idx[d]] for d in TEST}                              # [PRG, 噪声, 尺寸]
    return main, mrt, eb


def readonly_class(main, mrt, eb):
    """{(d, n): dict(T, feasible, category, se_ref_zf, se_ref_mrt, zf_ant_max)}，n 为字符串；单位为每 PRB 平均。"""
    out = {}
    B = C['B']
    for d in TEST:
        for k, nd in enumerate(NOISES):
            n = str(nd)
            z = main[d]['res'][n]
            m = mrt[d]['res'][n]
            zr, mr = z['se_max_ru'], (m['se_max_ru'] if m.get('feasible_ref') else None)
            top = eb[d][:, k, :]
            zmax = float(sum(np.max(top[g][np.isfinite(top[g])]) for g in range(top.shape[0])))
            T = KAPPA * (mr if (mr is not None and mr > zr) else zr)
            feas = zmax >= B * T - TOL
            if mr is None:
                cat = 'mrt_illegal'
            elif mr <= zr:
                cat = 'mrt_le_zf'
            elif zr * B >= B * T - TOL:
                cat = 't_up_ru_ok'
            elif feas:
                cat = 't_up_ant_only'
            else:
                cat = 'zf_infeasible'
            out[(d, n)] = dict(T=T, feasible=bool(feas), category=cat, se_ref_zf=zr, se_ref_mrt=mr, zf_ant_max=zmax / B)
    return out


# ---------------------------------------------------------------- 一个布局（5 档噪声）

def _solve(opts, name, target, k, row, tabs, ref_tru, B):
    """与 run_exact2.job 的方法循环相同；返回 M2-01 rows.json 的方法项格式。"""
    cost, tags = mt.solve_state(opts[name], target)
    if cost is None:
        return dict(found=False)
    chosen = [opts[name][gi][t] for gi, t in enumerate(tags)]
    if name == 'oracle_true':
        return dict(found=True, ant_per_prb=cost / B, true=sum(o[1] for o in chosen) / B)
    est_tot = sum(o[1] for o in chosen)
    tru_tot = 0.0
    for gi, o in enumerate(chosen):
        r_ = row[int(zf2.masks_to_keys(o[2][None])[0])]
        tru_tot += tabs[gi][1][k][r_]
    return dict(found=True, ant_per_prb=cost / B, est=est_tot / B, true=tru_tot / B,
                attain_true=bool(tru_tot >= target - TOL), retention=tru_tot / ref_tru if ref_tru > 0 else np.nan,
                ratio=tru_tot / est_tot if est_tot > 0 else np.nan,
                masks=[int(zf2.masks_to_keys(o[2][None])[0]) for o in chosen])


def _dp_checks(opts, target, milp):
    """DP 与暴力组合、scipy MILP 的最少成本是否一致（每个方法的选项表）。"""
    bad_brute, bad_milp, n = [], [], 0
    for name, ol in opts.items():
        c1, _ = mt.solve_state(ol, target)
        c2 = zf2.brute_min_cost(ol, target)
        n += 1
        if c1 != c2:
            bad_brute.append(name)
        if milp:
            c3 = zf2.milp_min_cost(ol, target)
            if c1 != c3:
                bad_milp.append(dict(method=name, dp=c1, milp=c3))
    return dict(n=n, brute_mismatch=bad_brute, milp_mismatch=bad_milp)


def layout_job(args):
    d, with_learned, milp = args
    cm.single_thread()
    t0 = time.perf_counter()
    import torch
    torch.set_num_threads(1)
    import eval2 as E
    M, K, U, B, P, eps = (C[k] for k in ('M', 'K', 'U', 'B', 'P', 'eps'))
    D = env2.drop(d, M, K, U, B, eps)
    groups = env2.prgs(B, P)
    masks, keys, row = RE.mask_table(M, U)
    sizes = masks.sum(1)
    ru = zf2.is_ru_level(masks, K)
    ru_idx = np.flatnonzero(ru)
    sig = [env2.noise_mw(n) for n in NOISES]
    tabs, power_viol = [], 0
    for g in groups:                                           # 与 run_exact2.job 相同的整表
        est, tru, ok, pw = zf2.eval_masks(D['Hh'][g], D['H'][g], masks, env2.P_MAX, sig, 'zf', K)
        power_viol += int(np.sum(np.where(ok[:, None], pw, 0) > env2.P_MAX * (1 + 1e-9)))
        tabs.append((est, tru, ok))
    mrt, mrt_pow = [], dict(n_legal_masks=0, per_ant_over=0, ru_peak_err=0.0)
    for g in groups:                                           # MRT 只在整 RU 参考域
        e_m, t_m, ok_m, pw_m = zf2.eval_masks(D['Hh'][g], D['H'][g], masks[ru_idx], env2.P_MAX, sig, 'mrt', K)
        mrt.append((e_m, t_m, ok_m))
        for i in np.flatnonzero(ok_m):
            mrt_pow['n_legal_masks'] += 1
            mrt_pow['per_ant_over'] += int(np.sum(pw_m[i] > env2.P_MAX * (1 + 1e-9)))
            on = masks[ru_idx[i]].reshape(-1, K).any(1)
            peak = pw_m[i].reshape(-1, K).max(1)[on]
            mrt_pow['ru_peak_err'] = max(mrt_pow['ru_peak_err'], float(np.max(np.abs(peak / env2.P_MAX - 1))))
    mrt_legal_prg = [bool(np.any(m[2])) for m in mrt]
    mrt_legal = all(mrt_legal_prg)
    ms = E.models(str(MODEL_DIR)) if with_learned else None
    states = []
    for k, nd in enumerate(NOISES):
        opts = {m: [] for m in METHODS}
        evals = {name: 0 for name in SCORED}
        ref_masks, ref_est, ref_tru, zf_max = [], 0.0, 0.0, 0.0
        for gi, g in enumerate(groups):
            est, tru, ok = tabs[gi][0][k], tabs[gi][1][k], tabs[gi][2]
            n_g = len(g)
            e_ru = np.where(ru, est, -np.inf)
            assert np.any(np.isfinite(e_ru))                    # 主单元 ZF 整 RU 参考总是存在
            j_ref = int(np.argmax(e_ru))
            ref_masks.append(masks[j_ref])
            ref_est += est[j_ref]
            ref_tru += tru[j_ref]
            zf_max += float(np.max(est))
            best, arg = zf2.best_per_size(est[None], sizes, M)
            tbest, _ = zf2.best_per_size(tru[None], sizes, M)
            opts['exact'].append([(n_g * m, best[0, m], masks[arg[0, m]]) for m in range(M + 1) if arg[0, m] >= 0])
            rb, ra = zf2.best_per_size(e_ru[None], sizes, M)
            opts['ru_level'].append([(n_g * m, rb[0, m], masks[ra[0, m]]) for m in range(M + 1) if ra[0, m] >= 0])
            opts['oracle_true'].append([(n_g * m, tbest[0, m], None) for m in range(M + 1) if np.isfinite(tbest[0, m])])
            sc = {name: mt.PRGScorer(D['Hh'][g], D['H'][g], env2.P_MAX, sig[k], 'zf', K, table=(row, est, tru))
                  for name in SCORED}
            opts['all_on'].append(mt.options_from(sc['all_on'], mt.all_on(M), n_g))
            opts['ru_count'].append(mt.options_from(sc['ru_count'], mt.ru_count_full(D['Hh'][g], K, U), n_g))
            opts['greedy_back'].append(mt.options_from(sc['greedy_back'], mt.greedy_back(sc['greedy_back'], M, U), n_g))
            opts['rank_power'].append(mt.options_from(sc['rank_power'], mt.prefix_swap(mt.score_power(D['Hh'][g]), U, M), n_g))
            opts['rank_q'].append(mt.options_from(sc['rank_q'], mt.prefix_swap(mt.score_q(D['Hh'][g], env2.P_MAX), U, M), n_g))
            for name in sc:
                evals[name] += sc[name].evals
        evals['exact'] = len(masks) * len(groups)
        mref = None
        if mrt_legal:
            m_est, m_tru, m_masks = 0.0, 0.0, []
            for gi in range(len(groups)):
                e = mrt[gi][0][k]
                j = int(np.argmax(e))
                m_est += e[j]
                m_tru += mrt[gi][1][k][j]
                m_masks.append(int(zf2.masks_to_keys(masks[ru_idx[j]][None])[0]))
            mref = dict(est=m_est / B, true=m_tru / B, masks=m_masks)
        target_fix = KAPPA * ref_est                            # M2-01 的固定 ZF-T（Σ_b 尺度）
        F_ref = 'mrt' if (mrt_legal and m_est > ref_est) else 'zf'
        target = KAPPA * (m_est if F_ref == 'mrt' else ref_est)
        feasible = bool(zf_max >= target - TOL)
        ru_ok = bool(ref_est >= target - TOL)
        if not mrt_legal:
            cat = 'mrt_illegal'
        elif F_ref == 'zf':
            cat = 'mrt_le_zf'
        elif ru_ok:
            cat = 't_up_ru_ok'
        elif feasible:
            cat = 't_up_ant_only'
        else:
            cat = 'zf_infeasible'
        d05 = {name: _solve(opts, name, target, k, row, tabs, ref_tru, B) for name in METHODS}
        same = target == target_fix
        fix = None if same else {name: _solve(opts, name, target_fix, k, row, tabs, ref_tru, B) for name in METHODS}
        chk = dict(d05=_dp_checks(opts, target, milp), fix=None if same else _dp_checks(opts, target_fix, milp))
        if ms is not None:
            L = E.learned(ms, D, groups, C, sig[k], target)
            d05.update({kk: L[kk] for kk in LEARNED})
            if not same:
                Lf = E.learned(ms, D, groups, C, sig[k], target_fix)
                fix.update({kk: Lf[kk] for kk in LEARNED})
        states.append(dict(
            d=d, noise=nd, T=target / B, T_fix=target_fix / B, se_ref_zf=ref_est / B,
            se_ref_mrt=mref['est'] if mref else None, F_ref=F_ref, mrt_legal=mrt_legal, mrt_legal_prg=mrt_legal_prg,
            se_max_zf_ant=zf_max / B, zf_ru_reaches_T=ru_ok, exact_feasible=feasible, category=cat,
            ref_zf=dict(ant_per_prb=float(sum(len(g) * m.sum() for g, m in zip(groups, ref_masks)) / B),
                        est=ref_est / B, true=ref_tru / B, masks=[int(zf2.masks_to_keys(m[None])[0]) for m in ref_masks]),
            ref_mrt=mref, ref_d05_true=(mref['true'] if F_ref == 'mrt' else ref_tru / B),
            evals=evals, d05=d05, fix=fix, dp_check=chk))
    return dict(d=d, power_viol=power_viol, mrt_power=mrt_pow, H_equals_Hh=bool(np.array_equal(D['H'], D['Hh'])),
                states=states, seconds=time.perf_counter() - t0)


# ---------------------------------------------------------------- 回归与核对

def _same_sol(a, b):
    if bool(a.get('found')) != bool(b.get('found')):
        return False
    if not a.get('found'):
        return True
    for k in ('ant_per_prb', 'cost', 'est', 'true', 'evals'):
        if k in b and (k not in a or a[k] != b[k]):
            return False
    if 'masks' in b and [int(x) for x in a['masks']] != [int(x) for x in b['masks']]:
        return False
    return True


def check_against_m2(states, main, mrt, eb, small, ro):
    """固定 ZF-T 解与 M2-01 原始行逐项一致；T、MRT 参考、精确上限与只读分类一致。"""
    out = dict(n_states=len(states), T_fix_maxrel=0.0, se_ref_zf_maxrel=0.0, mrt_legal_mismatch=0, mrt_coverage_mismatch=0,
               se_ref_mrt_maxrel=0.0, zf_ant_max_maxrel=0.0, T_d05_vs_readonly_maxrel=0.0, feasible_mismatch=0,
               category_mismatch=0, fixed_T_method_mismatch=Counter(), fixed_T_learned_mismatch=Counter(),
               fixed_T_compared=0, examples=[])
    for s in states:
        n = str(s['noise'])
        v = main[s['d']]['res'][n]
        m = mrt[s['d']]
        out['T_fix_maxrel'] = max(out['T_fix_maxrel'], abs(s['T_fix'] - v['T']) / v['T'])
        out['se_ref_zf_maxrel'] = max(out['se_ref_zf_maxrel'], abs(s['se_ref_zf'] - v['se_max_ru']) / v['se_max_ru'])
        legal_old = bool(m['res'][n].get('feasible_ref'))
        out['mrt_legal_mismatch'] += int(legal_old != s['mrt_legal'])
        out['mrt_coverage_mismatch'] += int(list(m['coverage']) != list(s['mrt_legal_prg']))
        if legal_old and s['mrt_legal']:
            out['se_ref_mrt_maxrel'] = max(out['se_ref_mrt_maxrel'],
                                           abs(s['se_ref_mrt'] - m['res'][n]['se_max_ru']) / m['res'][n]['se_max_ru'])
        r = ro[(s['d'], n)]
        out['zf_ant_max_maxrel'] = max(out['zf_ant_max_maxrel'], abs(s['se_max_zf_ant'] - r['zf_ant_max']) / r['zf_ant_max'])
        out['T_d05_vs_readonly_maxrel'] = max(out['T_d05_vs_readonly_maxrel'], abs(s['T'] - r['T']) / r['T'])
        out['feasible_mismatch'] += int(r['feasible'] != s['exact_feasible'])
        out['category_mismatch'] += int(r['category'] != s['category'])
        sol = s['fix'] if s['fix'] is not None else s['d05']
        out['fixed_T_compared'] += 1
        for meth in METHODS:
            if not _same_sol(sol[meth], v[meth]):
                out['fixed_T_method_mismatch'][meth] += 1
                if len(out['examples']) < 10:
                    out['examples'].append(dict(d=s['d'], noise=n, method=meth, new=sol[meth], old=v[meth]))
        if small is not None and LEARNED[0] in sol:
            Lold = small[f"main|{s['d']}"][n]
            for lm in LEARNED:
                if not _same_sol(sol[lm], Lold[lm]):
                    out['fixed_T_learned_mismatch'][lm] += 1
                    if len(out['examples']) < 10:
                        out['examples'].append(dict(d=s['d'], noise=n, method=lm, new=sol[lm], old=Lold[lm]))
    out['fixed_T_method_mismatch'] = dict(out['fixed_T_method_mismatch'])
    out['fixed_T_learned_mismatch'] = dict(out['fixed_T_learned_mismatch'])
    return out


def internal_checks(states):
    """D05 解的内部一致性：精确找到 ⇔ 精确可行；T ≥ 固定 T；成本单调；DP 与暴力/MILP。"""
    out = dict(exact_found_vs_feasible_mismatch=0, T_below_fix=0, T_changed_without_mrt=0, monotone_violation=Counter(),
               found_d05_not_fix=Counter(), dp_brute_mismatch=0, dp_milp_mismatch=[], dp_checked=0)
    for s in states:
        out['exact_found_vs_feasible_mismatch'] += int(bool(s['d05']['exact']['found']) != s['exact_feasible'])
        out['T_below_fix'] += int(s['T'] < s['T_fix'])
        out['T_changed_without_mrt'] += int(s['T'] != s['T_fix'] and s['F_ref'] != 'mrt')
        if s['fix'] is not None:
            for meth, a in s['d05'].items():
                b = s['fix'][meth]
                if a.get('found') and not b.get('found'):
                    out['found_d05_not_fix'][meth] += 1
                ca = a.get('ant_per_prb', a['cost'] / C['B'] if a.get('found') and 'cost' in a else None)
                cb = b.get('ant_per_prb', b['cost'] / C['B'] if b.get('found') and 'cost' in b else None)
                if a.get('found') and b.get('found') and ca < cb - 1e-12:
                    out['monotone_violation'][meth] += 1
        for key in ('d05', 'fix'):
            c = s['dp_check'][key]
            if c is None:
                continue
            out['dp_checked'] += c['n']
            out['dp_brute_mismatch'] += len(c['brute_mismatch'])
            out['dp_milp_mismatch'] += [dict(d=s['d'], noise=s['noise'], target=key, **x) for x in c['milp_mismatch']]
    out['monotone_violation'] = dict(out['monotone_violation'])
    out['found_d05_not_fix'] = dict(out['found_d05_not_fix'])
    return out


# ---------------------------------------------------------------- 计时（同 eval2.timing_job 的函数路径，目标换为 D05 的 T）

def timing_job(args):
    items, = args
    cm.single_thread()
    import torch
    torch.set_num_threads(1)
    import eval2 as E
    import gnn2 as G
    ms = E.models(str(MODEL_DIR))
    M, K, U, B, P, eps = (C[k] for k in ('M', 'K', 'U', 'B', 'P', 'eps'))
    all_masks, _ = zf2.all_masks(M, U)
    out = []
    for d, nd, tgt, do_exact in items:
        Dd = env2.drop(d, M, K, U, B, eps)
        groups = env2.prgs(B, P)
        s2 = env2.noise_mw(nd)
        ru = mt.ru_level_masks(M, K, U)
        T = {}

        def tm(key, f):
            f()
            t = time.perf_counter()
            f()
            T[key] = (time.perf_counter() - t) * 1e3

        for arch in ('gnn', 'nomp'):
            tm(f'{arch}_state', lambda: G.decode_state(ms[(arch, 17)], Dd['Hh'], Dd['H'], groups, K, U, env2.P_MAX, s2, tgt))
            tm(f'{arch}_one_prg', lambda: G.decode_state(ms[(arch, 17)], Dd['Hh'], Dd['H'], groups[:1], K, U, env2.P_MAX, s2,
                                                         tgt / len(groups)))
        for name in ('rank_q', 'greedy_back', 'ru_level', 'ru_count', 'all_on'):
            def one(gs, name=name):
                opts = []
                for g in gs:
                    sc = mt.PRGScorer(Dd['Hh'][g], Dd['H'][g], env2.P_MAX, s2)
                    if name == 'rank_q':
                        mk = mt.prefix_swap(mt.score_q(Dd['Hh'][g], env2.P_MAX), U, M)
                    elif name == 'greedy_back':
                        mk = mt.greedy_back(sc, M, U)
                    elif name == 'ru_level':
                        mk = ru
                    elif name == 'all_on':
                        mk = mt.all_on(M)
                    else:
                        mk = mt.ru_count_full(Dd['Hh'][g], K, U)
                    opts.append(mt.options_from(sc, mk, len(g)))
                return mt.solve_state(opts, tgt * len(gs) / len(groups))
            tm(f'{name}_state', lambda: one(groups))
            tm(f'{name}_one_prg', lambda: one(groups[:1]))
        if do_exact:
            def ex(gs):
                opts = []
                for g in gs:
                    est, _, _, _ = zf2.eval_masks(Dd['Hh'][g], Dd['H'][g], all_masks, env2.P_MAX, [s2])
                    best, arg = zf2.best_per_size(est, all_masks.sum(1), M)
                    opts.append([(len(g) * m, best[0, m], all_masks[arg[0, m]]) for m in range(M + 1) if arg[0, m] >= 0])
                return mt.solve_state(opts, tgt * len(gs) / len(groups))
            tm('exact_state', lambda: ex(groups))
        out.append(dict(d=d, noise=nd, ms=T))
    return out


def run_timing(items, workers):
    chunks = [items[i::workers] for i in range(workers)]
    with ProcessPoolExecutor(workers) as ex:
        res = [x for part in ex.map(timing_job, [(c,) for c in chunks if c]) for x in part]
    return res


def timing_summary(tim, states_by_key):
    def pct(vals):
        return dict(p50_ms=float(np.percentile(vals, 50)), p95_ms=float(np.percentile(vals, 95)), n=len(vals))
    out = {}
    sets = {g: set(ns) for g, ns in SM.GROUPS.items() if g in ('train_noises', 'held_noises')}
    sets['all_feasible'] = set(str(n) for n in NOISES)
    for gname, ns in sets.items():
        keys = sorted({k for t in tim for k in t['ms']})
        out[gname] = {k: pct([t['ms'][k] for t in tim if str(t['noise']) in ns and k in t['ms']]) for k in keys
                      if any(str(t['noise']) in ns and k in t['ms'] for t in tim)}
    fz = [t for t in tim if t['noise'] == -70 and t['d'] < 600]
    out['frozen_subset_first100_m70'] = {k: pct([t['ms'][k] for t in fz if k in t['ms']])
                                         for k in sorted({k for t in fz for k in t['ms']})}
    return out


# ---------------------------------------------------------------- 汇总

def as_m2(states, which):
    """转成 M2-01 rows.json / small.json 的格式供 summarize2 复用；feasible_ref = 该目标下 ZF 精确可行。
    ref_* 字段描述 ZF 整 RU 参考激活（M2-01 的冻结回退），按当前目标判达标。"""
    by_d, L = {}, {}
    for s in states:
        sol = s['d05'] if (which == 'd05' or s['fix'] is None) else s['fix']
        T = s['T'] if which == 'd05' else s['T_fix']
        feas = s['exact_feasible'] if which == 'd05' else True
        rz = s['ref_zf']
        v = dict(feasible_ref=bool(feas), T=T, se_max_ru=s['se_ref_zf'], ref_true=rz['true'],
                 ref_true_attain=bool(rz['true'] >= T - TOL), ref_ant_per_prb=rz['ant_per_prb'])
        v.update({m: sol[m] for m in METHODS})
        v.update({f'evals_{m}': s['evals'][m] for m in s['evals']})
        by_d.setdefault(s['d'], dict(cell='main', d=s['d'], res={}))['res'][str(s['noise'])] = v
        L.setdefault(f"main|{s['d']}", {})[str(s['noise'])] = {lm: sol[lm] for lm in LEARNED if lm in sol}
    return [by_d[d] for d in sorted(by_d)], L


def _attain(x, T, B):
    if not x.get('found'):
        return 0.0
    if 'attain_true' in x:
        return float(x['attain_true'])
    return float(x['true'] / B >= T - TOL)


def _ant(x, B):
    return x['ant_per_prb'] if 'ant_per_prb' in x else x['cost'] / B


def census(states):
    out = {}
    for gname, ns in SM.GROUPS.items():
        S = [s for s in states if str(s['noise']) in ns]
        if not S:
            continue
        feas, ruok, legal = {}, {}, {}
        for s in S:
            feas.setdefault(s['d'], []).append(float(s['exact_feasible']))
            ruok.setdefault(s['d'], []).append(float(s['zf_ru_reaches_T']))
            legal.setdefault(s['d'], []).append(float(s['mrt_legal']))
        up = [s for s in S if s['T'] != s['T_fix']]
        inf = [s for s in S if not s['exact_feasible']]
        tu = [s for s in S if s['category'] in ('t_up_ant_only', 'zf_infeasible')]
        out[gname] = dict(
            n_states=len(S), n_layouts=len({s['d'] for s in S}),
            categories={c: sum(1 for s in S if s['category'] == c) for c in CATS},
            mrt_legal_states=sum(s['mrt_legal'] for s in S), mrt_legal_layouts=len({s['d'] for s in S if s['mrt_legal']}),
            mrt_above_zf_states=len(up), mrt_above_zf_layouts=len({s['d'] for s in up}),
            zf_exact_feasible=SM.bt(feas), zf_exact_infeasible_states=len(inf),
            zf_exact_infeasible_layouts=len({s['d'] for s in inf}),
            zf_ru_reaches_T=SM.bt(ruok), mrt_legal_rate=SM.bt(legal),
            T_over_Tfix_changed=dict(mean=float(np.mean([s['T'] / s['T_fix'] for s in up])) if up else None,
                                     max=float(np.max([s['T'] / s['T_fix'] for s in up])) if up else None),
            mrt_over_zf_ref_changed=dict(mean=float(np.mean([s['se_ref_mrt'] / s['se_ref_zf'] for s in up])) if up else None,
                                         min=float(np.min([s['se_ref_mrt'] / s['se_ref_zf'] for s in up])) if up else None,
                                         max=float(np.max([s['se_ref_mrt'] / s['se_ref_zf'] for s in up])) if up else None),
            zf_ant_max_over_T_t_up=dict(min=float(np.min([s['se_max_zf_ant'] / s['T'] for s in tu])) if tu else None,
                                        median=float(np.median([s['se_max_zf_ant'] / s['T'] for s in tu])) if tu else None,
                                        max=float(np.max([s['se_max_zf_ant'] / s['T'] for s in tu])) if tu else None),
            zf_ru_over_zf_ant=float(np.mean([s['se_ref_zf'] / s['se_max_zf_ant'] for s in S])),
        )
        if gname.startswith('n-') or gname.startswith('n'):
            pass
    per_noise_lists = {}
    for nd in NOISES:
        S = [s for s in states if s['noise'] == nd]
        per_noise_lists[str(nd)] = dict(
            mrt_legal_layouts=sorted({s['d'] for s in S if s['mrt_legal']}),
            mrt_above_zf_layouts=sorted({s['d'] for s in S if s['F_ref'] == 'mrt'}),
            t_up_ant_only_layouts=sorted({s['d'] for s in S if s['category'] == 't_up_ant_only'}),
            zf_infeasible_layouts=sorted({s['d'] for s in S if s['category'] == 'zf_infeasible'}))
    out['layout_lists'] = per_noise_lists
    out['codex_check'] = {n: dict(codex=CODEX_INFEASIBLE[n], ours=len(per_noise_lists[n]['zf_infeasible_layouts']),
                                  mrt_legal=len(per_noise_lists[n]['mrt_legal_layouts']))
                          for n in CODEX_INFEASIBLE}
    return out


def method_extra(states, which='d05'):
    """各方法在比较集上的真实达标、相对 ru_count / greedy_back 的配对达标率差、全测试集分母的达标率、未找到的类别分布、
    以及 GNN 与对照的配对天线差（3 个种子平均后，只在都找到的状态上配对）。"""
    B = C['B']
    out = {}
    for gname, ns in SM.GROUPS.items():
        S = [s for s in states if str(s['noise']) in ns]
        if not S:
            continue
        G = {}
        for m in ('exact', 'greedy_back', 'ru_count', 'gnn', 'nomp', 'all_on', 'ru_level', 'rank_power', 'rank_q'):
            att, att_all, d_rc, d_gb, found, nf_cat = {}, {}, {}, {}, {}, Counter()
            for s in S:
                sol = s['d05'] if (which == 'd05' or s['fix'] is None) else s['fix']
                T = s['T'] if which == 'd05' else s['T_fix']
                feas = s['exact_feasible'] if which == 'd05' else True
                xs = [sol[f'{m}_s{q}'] for q in SEEDS] if m in ('gnn', 'nomp') else [sol[m]]
                a = float(np.mean([_attain(x, T, B) for x in xs]))
                att_all.setdefault(s['d'], []).append(a if feas else 0.0)
                if not feas:
                    continue
                att.setdefault(s['d'], []).append(a)
                found.setdefault(s['d'], []).append(float(np.mean([bool(x.get('found')) for x in xs])))
                d_rc.setdefault(s['d'], []).append(a - _attain(sol['ru_count'], T, B))
                d_gb.setdefault(s['d'], []).append(a - _attain(sol['greedy_back'], T, B))
                for x in xs:
                    if not x.get('found'):
                        nf_cat[s['category']] += 1
            G[m] = dict(found=SM.bt(found), true_attain=SM.bt(att), true_attain_all_test_states=SM.bt(att_all),
                        diff_vs_ru_count=SM.bt(d_rc), diff_vs_greedy_back=SM.bt(d_gb),
                        not_found_by_category=dict(nf_cat), n_not_found=int(sum(nf_cat.values())))
        pairs = {}
        for other in ('nomp', 'greedy_back', 'ru_count', 'exact', 'rank_power'):
            per, skip = {}, 0
            for s in S:
                sol = s['d05'] if (which == 'd05' or s['fix'] is None) else s['fix']
                feas = s['exact_feasible'] if which == 'd05' else True
                if not feas:
                    continue
                gx = [sol[f'gnn_s{q}'] for q in SEEDS]
                ox = [sol[f'nomp_s{q}'] for q in SEEDS] if other == 'nomp' else [sol[other]]
                if not all(x.get('found') for x in gx + ox):
                    skip += 1
                    continue
                per.setdefault(s['d'], []).append(np.mean([_ant(x, B) for x in gx]) - np.mean([_ant(x, B) for x in ox]))
            pairs[f'gnn_minus_{other}'] = dict(SM.bt(per), n_states_skipped=skip)
        G['paired_antennas'] = pairs
        out[gname] = G
    return out


def compare_m2_summary(pl_fix, pl_fix_held):
    """固定 ZF-T 重算的通过线与 M2-01 summary.json 是否逐数一致。"""
    old = json.loads((SUMMARY_DIR / 'summary.json').read_text())
    res = {}
    for name, new, ref in (('train', pl_fix, old['passline_main']), ('held', pl_fix_held, old['passline_main_held_noises'])):
        diffs = []
        for k, v in ref.items():
            nv = new[k]
            for q in ('mean', 'lo', 'hi', 'n_layouts'):
                if v['value'][q] != nv['value'][q]:
                    diffs.append((k, q, v['value'][q], nv['value'][q]))
            if v['pass_'] != nv['pass_']:
                diffs.append((k, 'pass_', v['pass_'], nv['pass_']))
        res[name] = dict(identical=not diffs, diffs=diffs)
    return res


def frozen_inputs(states):
    B = C['B']
    items = []
    for s in states:
        it = dict(layout=s['d'], noise_dbm=s['noise'], T=s['T'], T_fixed_zf=s['T_fix'], F_ref=s['F_ref'],
                  se_ref_zf=s['se_ref_zf'], se_ref_mrt=s['se_ref_mrt'], se_max_zf_ant=s['se_max_zf_ant'],
                  category=s['category'], exact_feasible=s['exact_feasible'], ref_zf=s['ref_zf'])
        for m in ('exact', 'ru_count', 'greedy_back', 'ru_level'):
            x = s['d05'][m]
            it[m] = dict(found=bool(x.get('found')), masks=x.get('masks'), ant_per_prb=x.get('ant_per_prb'),
                         est=x.get('est'), true=x.get('true'))
        for q in SEEDS:
            x = s['d05'][f'gnn_s{q}']
            f = bool(x.get('found'))
            it[f'gnn_s{q}'] = dict(found=f, masks=x.get('masks'), ant_per_prb=x['cost'] / B if f else None,
                                   est=x['est'] / B if f else None, true=x['true'] / B if f else None)
        items.append(it)
    return dict(
        status='M2-02 按 D05 重算的候选冻结输入，待 Codex 审核后才可用于 M3',
        cell=dict(M=16, K=4, U=4, B=4, PRG=2, eps=0.0, F='zf', layouts='500–699', noises_dbm=list(NOISES)),
        target='T = 0.98·max_{合法 F}(SE_ref,F)，状态内 F 固定；exact_feasible = ZF 全部天线掩码的估计 SE 能否达到 T',
        mask_format='每 PRG 一个整数位掩码（PRG 0 = PRB {0, 1}，PRG 1 = PRB {2, 3}），bit j = 天线 j，RU = j // K',
        units='T、est、true、se_* 为每 PRB 平均 SE（bit/s/Hz）', states=items)


def summarize(run, states, main, mrt, eb, small, ro, tim):
    acc = dict(regression=check_against_m2(states, main, mrt, eb, small, ro), internal=internal_checks(states))
    R, L = as_m2(states, 'd05')
    cat = {(s['d'], str(s['noise'])): s['category'] for s in states}
    zf = SM.zf_cell(R, L, 'main')
    out = dict(census=census(states), d05=zf,
               passline_main=SM.passline(zf['train_noises']), passline_main_held_noises=SM.passline(zf['held_noises']),
               extra=method_extra(states, 'd05'))
    zs = SM.zf_cell(R, L, 'main', keep=lambda d, n: cat[(d, n)] in ('mrt_illegal', 'mrt_le_zf'))
    zu = SM.zf_cell(R, L, 'main', keep=lambda d, n: cat[(d, n)] in ('t_up_ru_ok', 't_up_ant_only'))
    out['subset_T_unchanged'] = dict(cell=zs, passline=SM.passline(zs['train_noises']),
                                     passline_held=SM.passline(zs['held_noises']))
    out['subset_T_up_feasible'] = dict(cell=zu, passline=SM.passline(zu['train_noises']) if 'methods' in zu['train_noises'] else None,
                                       passline_held=SM.passline(zu['held_noises']) if 'methods' in zu['held_noises'] else None)
    Rf, Lf = as_m2(states, 'fix')
    zfx = SM.zf_cell(Rf, Lf, 'main')
    out['fixed_zf_T'] = dict(cell=zfx, passline=SM.passline(zfx['train_noises']),
                             passline_held=SM.passline(zfx['held_noises']), extra=method_extra(states, 'fix'))
    acc['passline_fixed_T_vs_m2_summary'] = compare_m2_summary(out['fixed_zf_T']['passline'], out['fixed_zf_T']['passline_held'])
    out['timing'] = timing_summary(tim, None) if tim else None
    out['acceptance'] = acc
    return out


def acceptance_ok(acc, jobs):
    r, i = acc['regression'], acc['internal']
    return all([r['T_fix_maxrel'] == 0.0, r['se_ref_zf_maxrel'] == 0.0, r['mrt_legal_mismatch'] == 0,
                r['mrt_coverage_mismatch'] == 0, r['se_ref_mrt_maxrel'] <= 1e-12, r['zf_ant_max_maxrel'] <= 1e-12,
                r['T_d05_vs_readonly_maxrel'] <= 1e-12, r['feasible_mismatch'] == 0, r['category_mismatch'] == 0,
                not r['fixed_T_method_mismatch'], not r['fixed_T_learned_mismatch'],
                i['exact_found_vs_feasible_mismatch'] == 0, i['T_below_fix'] == 0, i['T_changed_without_mrt'] == 0,
                not i['monotone_violation'], not i['found_d05_not_fix'], i['dp_brute_mismatch'] == 0,
                all(j['power_viol'] == 0 and j['mrt_power']['per_ant_over'] == 0 and j['mrt_power']['ru_peak_err'] <= 1e-12
                    and j['H_equals_Hh'] for j in jobs)])


# ---------------------------------------------------------------- 阶段

def pilot(a):
    main, mrt, eb = load_m2()
    ro = readonly_class(main, mrt, eb)
    order = sorted(ro, key=lambda k: (k[0], int(k[1])))
    picked = []
    for c in CATS:
        picked += [k for k in order if ro[k]['category'] == c][:2]
    for c in CATS:                                              # 某类不足 2 个时按类别顺序补足 10 个
        for k in order:
            if len(picked) < 10 and ro[k]['category'] == c and k not in picked:
                picked.append(k)
    run = PhaseRun('pilot', dict(cell=C, noises=NOISES, kappa=KAPPA, picked=[list(p) for p in picked],
                                 selection='m2_exact 只读分类，每类取 (布局, 噪声) 序的前 2 个，不足时按类别顺序补足 10 个',
                                 milp=True))
    cnt = Counter(v['category'] for v in ro.values())
    run.log('只读分类（rows.json + labels_main.npz）', dict(cnt))
    run.log('只读：各噪声 ZF 精确不可行数', {str(n): sum(1 for (d, nn), v in ro.items() if nn == str(n) and not v['feasible'])
                                    for n in NOISES}, 'Codex', CODEX_INFEASIBLE)
    small = json.loads((EVAL_DIR / 'small.json').read_text())
    lays = sorted({d for d, _ in picked})
    t0 = time.perf_counter()
    jobs = [layout_job((d, True, True)) for d in lays]
    secs = [j['seconds'] for j in jobs]
    sel = [s for j in jobs for s in j['states'] if (s['d'], str(s['noise'])) in set(picked)]
    allst = [s for j in jobs for s in j['states']]
    acc = dict(selected=check_against_m2(sel, main, mrt, eb, small, ro), all_states_of_layouts=check_against_m2(allst, main, mrt, eb, small, ro),
               internal=internal_checks(allst))
    for s in sel:
        run.log('状态', s['d'], s['noise'], s['category'], 'T', round(s['T'], 6), 'T_fix', round(s['T_fix'], 6),
                'ZF天线上限/T', round(s['se_max_zf_ant'] / s['T'], 5), '精确', s['d05']['exact'].get('ant_per_prb'),
                'GNN找到', [bool(s['d05'][f'gnn_s{q}']['found']) for q in SEEDS])
    run.log('核对（选中 10 个状态）', json.dumps(acc['selected'], ensure_ascii=False, default=str))
    run.log('核对（所涉布局全部状态）', json.dumps(acc['all_states_of_layouts'], ensure_ascii=False, default=str))
    run.log('内部一致性', json.dumps(acc['internal'], ensure_ascii=False, default=str))
    tim = run_timing([(s['d'], s['noise'], s['T'] * C['B'], True) for s in sel], 1)
    tsum = {k: dict(p50_ms=float(np.percentile([t['ms'][k] for t in tim], 50)),
                    p95_ms=float(np.percentile([t['ms'][k] for t in tim], 95))) for k in tim[0]['ms']}
    run.log('计时（10 个状态，单进程）', {k: (round(v['p50_ms'], 2), round(v['p95_ms'], 2)) for k, v in tsum.items()})
    est_full = dict(layout_job_s=float(np.mean(secs)), layouts=len(TEST), workers=16,
                    est_main_min=float(np.mean(secs)) * len(TEST) / 16 / 60,
                    est_timing_min=(len(TEST) * 5 * 2 * sum(v['p50_ms'] for k, v in tsum.items() if k != 'exact_state') / 1e3
                                    + 100 * 2 * tsum['exact_state']['p50_ms'] / 1e3) / 4 / 60)
    run.log('全量耗时估计', est_full)
    ok = acceptance_ok(dict(regression=acc['all_states_of_layouts'], internal=acc['internal']), jobs)
    run.save_json('pilot.json', dict(picked=[list(p) for p in picked], readonly_counts=dict(cnt), acceptance=acc,
                                     timing=tim, timing_summary=tsum, estimate=est_full, states=sel,
                                     wall_s=time.perf_counter() - t0))
    run.log('pilot 验收', ok)
    run.finish(ok)


def full(a):
    main, mrt, eb = load_m2()
    ro = readonly_class(main, mrt, eb)
    run = PhaseRun('full', dict(cell=C, noises=NOISES, kappa=KAPPA, layouts=[TEST[0], TEST[-1]], seeds=SEEDS,
                                workers=a.workers, timing_workers=a.timing_workers, milp=True))
    t0 = time.perf_counter()
    jobs = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, j in enumerate(ex.map(layout_job, [(d, True, True) for d in TEST], chunksize=1)):
            jobs.append(j)
            if (i + 1) % 25 == 0:
                run.log(f'{i + 1}/{len(TEST)} 布局，{time.perf_counter() - t0:.0f} s')
    states = [s for j in jobs for s in j['states']]
    run.save_json('rows.json', states)
    run.save_json('layout_meta.json', [{k: v for k, v in j.items() if k != 'states'} for j in jobs])
    run.log('主计算完成', f'{time.perf_counter() - t0:.0f} s', '功率越界', sum(j['power_viol'] for j in jobs),
            'MRT 端口', max(j['mrt_power']['ru_peak_err'] for j in jobs))
    small = json.loads((EVAL_DIR / 'small.json').read_text())
    items = []
    for s in states:
        if s['exact_feasible']:
            items.append((s['d'], s['noise'], s['T'] * C['B'], bool(s['noise'] == -70 and s['d'] < 600)))
    t1 = time.perf_counter()
    tim = run_timing(items, a.timing_workers)
    run.save_json('timing_raw.json', tim)
    run.log('计时完成', f'{time.perf_counter() - t1:.0f} s', len(tim), '个状态')
    out = summarize(run, states, main, mrt, eb, small, ro, tim)
    run.save_json('summary.json', out)
    run.save_json('m3_frozen_inputs_d05.json', frozen_inputs(states))
    ok = acceptance_ok(out['acceptance'], jobs)
    run.log('census', json.dumps({k: v for k, v in out['census'].items() if k != 'layout_lists'}, ensure_ascii=False, default=float))
    run.log('passline_main', json.dumps(out['passline_main'], ensure_ascii=False, default=float))
    run.log('passline_main_held', json.dumps(out['passline_main_held_noises'], ensure_ascii=False, default=float))
    run.log('acceptance', json.dumps(out['acceptance'], ensure_ascii=False, default=str))
    run.log('全部验收', ok)
    run.finish(ok)


def main_():
    cm.single_thread()
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=('pilot', 'full'), required=True)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--timing-workers', type=int, default=4)
    a = ap.parse_args()
    pilot(a) if a.phase == 'pilot' else full(a)


if __name__ == '__main__':
    main_()
