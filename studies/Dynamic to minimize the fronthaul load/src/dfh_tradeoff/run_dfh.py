"""DFH-20261202-02 先导运行器（登记见主题根 experiments.md）。

  --phase pilot    作业 = (布局, 噪声, 切分, codec 族)，族为 bfp（含 fx16，Cat B 另含 mod）、bs、mu。每个作业：
                   D05 → BFP9 参考 S0（冻结）→ 本族固定掩码扫描 → 选码侧失败的每个格式做嵌套加 RU（同一统一 qmap）
                   与同预算换掩码诊断 → 族内统一臂 → 逐 PRB（固定臂在 S0；可增臂在其统一最佳的掩码上）→ 逐 PRB 的配对回放
                   → 盲评（复核样本 SE、128 slot 独立功率、完整序列化/反解析、整状态直算）→ 见证分类。逐作业写 rows/*.json。
  --phase summary  读取一个或多个先导目录的 rows/，按状态与切分合并各族，写 summary.json（不重新计算）。
"""

import os

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'

import argparse                                                   # noqa: E402
import json                                                       # noqa: E402
import time                                                       # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np                                                # noqa: E402

import common_dfh as cd                                           # noqa: E402

M_DEFAULT = 32
B_DEFAULT = 50


# ---------------------------------------------------------------- 盲评缓存

class Blinder:
    def __init__(self, V, split):
        self.V, self.split = V, split
        self.cache = {}
        self.seconds = 0.0

    def run(self, subs, qnames, full=True):
        import model_dfh as MD
        key = (tuple(int(s) for s in subs), tuple(qnames), bool(full))
        if key in self.cache:
            return self.cache[key]
        if not full and (key[0], key[1], True) in self.cache:
            return self.cache[(key[0], key[1], True)]
        t = time.perf_counter()
        V, su = self.V, self.V.su
        qmap = [MD.parse_name(x) for x in qnames]
        ev = V.evaluate(self.split, list(subs), qmap)
        sc = V.score_for(self.split, list(subs))
        sol = MD.make_sol(self.split, qmap, ev['c'], su['G'])
        out = MD.blind(sc, sol, su['T'], power=full, ser=full)
        out['se_est_over_T'] = out['se_est'] / su['T']
        out['sel_se'] = ev['se']
        if full:
            cs, se_x, ok_x, rs = sc.exact(sol['qmap'], sol['wmap'], sol['c'])
            out['direct'] = dict(se=float(se_x), se_rel_diff=abs(float(se_x) - ev['se']) / max(abs(ev['se']), 1e-12),
                                 c_equal=[float(x) for x in cs] == sol['c'], ok=bool(ok_x), ok_equal=bool(ok_x) == ev['ok'])
        out['seconds'] = time.perf_counter() - t
        self.seconds += out['seconds']
        self.cache[key] = out
        return out


def slim_blind(b):
    """行文件里保存的盲评摘要（逐 RU/平面字节、帧数与核对项保留；逐 PRB SE 保留）。"""
    if b is None:
        return None
    out = {k: v for k, v in b.items() if k != 'ser'}
    if 'ser' in b:
        s = b['ser']
        out['ser'] = dict(ok=s['ok'], bad=s['bad'], total=s['total'], checks=s['checks'],
                          per_ru=[None if x is None else dict(r=x['r'], n_eaxc=x['n_eaxc'], totals=x['totals'],
                                                              by_plane=x['by_plane'], stats=x['stats'],
                                                              fast_frame_bytes=x['fast_frame_bytes'],
                                                              fast_frames=x['fast_frames']) for x in s['per_ru']])
    return out


# ---------------------------------------------------------------- 见证分类

def classify(base_b, lo_b, aug, aug_b, base_wire):
    """统一或逐 PRB qmap 的补偿见证（plan：同一布局、切分、codec、qmap；高位宽固定基准盲评达标、低位宽固定臂盲评 < T、
    嵌套增激活盲评达标、新增天线-PRB > 0、独立功率不过限、完整低位宽线路字节严格低于高位宽固定基准）。"""
    if base_b is None or not base_b['attain_est'] or not base_b.get('power_ok', True):
        return 'baseline_fails_blind'
    if lo_b['attain_est']:
        return 'fixed_low_attains_blind'
    if not aug or not aug.get('found'):
        return 'aug_not_found'
    if aug_b is None or not aug_b['attain_est'] or not aug_b.get('power_ok', False):
        return 'aug_fails_blind'
    if aug.get('extra_ant_prb', 0) <= 0:
        return 'no_added_antennas'
    if aug['wire'] >= base_wire:
        return 'aug_attains_no_saving'
    return 'witness'


# ---------------------------------------------------------------- 一个作业

def job(args):
    d, noise, split, fam, M, B = args
    cd.single_thread()
    cd.set_dims(M)
    import model_dfh as MD
    import search_dfh as SR
    t0 = time.perf_counter()
    tm = {}
    mt = MD.margin_table()
    su = MD.setup(d, noise, M, B)
    row = dict(d=d, noise=noise, split=split, fam=fam, M=M, B=B, N=su['N'], T=su['T'], F_ref=su['F_ref'],
               se_ref_zf=su['se_ref_zf'], se_ref_mrt=su['se_ref_mrt'], mrt_legal=su['mrt_legal'], zf_ub=su['zf_ub'],
               zf_reaches=su['zf_reaches'], seeds=dict(channel_root=20261129, channel_rng=[20261129, d, 2, M],
                                                       ue=[20261129, d, 0, M], los=[20261129, d, 1, 4, M],
                                                       symbols={k: [c, d, abs(noise), 'i'] for k, c in
                                                                (('sel', 1), ('chk', 2), ('pow', 3), ('ind', 194))}),
               timing=tm)
    tm['setup'] = time.perf_counter() - t0
    fmts = MD.fam_formats(split, fam)
    # 先导裕度逐配置披露（历史工程启动值，正式阶段须 8 RU 重新校准）
    row['margins'] = {MD.name(q): dict(m_q=mt['m_q'][split][str(q)], power_limit=1 - mt['mg'][split][str(q)],
                                       delta=mt['delta'][split][MD.name(q)], src_m=mt['src_m'][split][MD.name(q)],
                                       src_delta=mt['src_delta'][split][MD.name(q)])
                      for q in list(fmts) + ([MD.BFP9] if MD.BFP9 not in fmts else [])}
    row['margin_files'] = mt['files']
    if not su['zf_reaches']:
        row.update(status='d05_zf_infeasible', seconds=time.perf_counter() - t0)
        return row
    V = MD.Views(su, mt)
    bl = Blinder(V, split)
    t = time.perf_counter()
    ref = SR.select_reference(V, split, MD.BFP9)
    tm['ref'] = time.perf_counter() - t
    row['ref'] = ref
    if not ref['found']:
        row.update(status='no_bfp9_ref', seconds=time.perf_counter() - t0)
        return row
    S0 = ref['subs']
    if fam == 'bfp':
        t = time.perf_counter()
        row['ref_fx16'] = SR.select_reference(V, split, MD.FX16)
        tm['ref_fx16'] = time.perf_counter() - t
    t = time.perf_counter()
    fixed = SR.fixed_scan(V, split, S0, fmts)
    tm['fixed'] = time.perf_counter() - t
    row['fixed'] = fixed
    row['reversals_sel'] = SR.reversals(fixed, fam)
    aug, same = {}, {}
    t = time.perf_counter()
    for q in fmts:
        nm = MD.name(q)
        if fixed[nm]['feasible']:
            continue
        aug[nm] = SR.augment(V, split, S0, MD.uniform(q, B))
        same[nm] = SR.same_budget(V, split, S0, MD.uniform(q, B))
    tm['augment'] = time.perf_counter() - t
    row['aug'], row['same_budget'] = aug, same
    # 族内统一臂（bfp 作业含 fx16 与 Cat B 的 mod）
    fix_c = [(v['wire'], -v['se'], k) for k, v in fixed.items() if v['feasible']]
    aug_c = list(fix_c) + [(a['wire'], -a['se'], k) for k, a in aug.items() if a.get('found')]
    row['arm_fixed_uniform'] = min(fix_c)[2] if fix_c else None
    row['arm_aug_uniform'] = min(aug_c)[2] if aug_c else None
    # 逐 PRB（只在族内 9→3 bit 中混合；起点为族内统一最佳）
    fam_names = [MD.name((fam, w)) for w in MD.WIDTHS]
    fix_f = [(fixed[k]['wire'], -fixed[k]['se'], k) for k in fam_names if fixed[k]['feasible']]
    aug_f = list(fix_f) + [(aug[k]['wire'], -aug[k]['se'], k) for k in fam_names if k in aug and aug[k].get('found')]
    dyn = {}
    t = time.perf_counter()
    if fix_f:
        k0 = min(fix_f)[2]
        dyn['fixed'] = SR.perprb(V, split, S0, MD.parse_name(k0))
        dyn['fixed']['start'] = k0
    if aug_f:
        k1 = min(aug_f)[2]
        S1 = S0 if k1 in fixed and fixed[k1]['feasible'] else aug[k1]['subs']
        if S1 == S0 and 'fixed' in dyn and dyn['fixed']['start'] == k1:
            dyn['aug'] = dict(dyn['fixed'], same_as_fixed=True)
        else:
            dyn['aug'] = SR.perprb(V, split, S1, MD.parse_name(k1))
            dyn['aug']['start'] = k1
        dyn['aug']['subs'] = S1
    tm['perprb'] = time.perf_counter() - t
    row['dyn'] = dyn
    # 盲评
    t = time.perf_counter()
    blinds = {}
    blinds['ref'] = slim_blind(bl.run(S0, ref['qmap'], True))
    row['arm_fixed_family'] = min(fix_f)[2] if fix_f else None      # 族内 9→3 bit 固定臂最佳（不含 fx16、mod）
    row['arm_aug_family'] = min(aug_f)[2] if aug_f else None
    full_fixed = {f'{fam}9', row['arm_fixed_uniform'], row['arm_fixed_family']}
    for k in fixed:
        blinds[f'fixed:{k}'] = slim_blind(bl.run(S0, fixed[k]['qmap'], full=(k in full_fixed)))
    for k, a in aug.items():
        if a.get('found'):
            blinds[f'aug:{k}'] = slim_blind(bl.run(a['subs'], a['qmap'], True))
    for arm in ('fixed', 'aug'):
        dd = dyn.get(arm)
        if dd and dd.get('found'):
            blinds[f'dyn:{arm}'] = slim_blind(bl.run(dd['best']['subs'], dd['best']['qmap'], True))
    if dyn.get('aug') and dyn['aug'].get('found') and dyn['aug']['best']['subs'] != S0:
        rp = SR.replay(V, split, S0, [MD.parse_name(x) for x in dyn['aug']['best']['qmap']])
        row['dyn_replay_fixed'] = rp
        blinds['dyn_replay_fixed'] = slim_blind(bl.run(S0, rp['qmap'], False))
    tm['blind'] = time.perf_counter() - t
    row['blind'] = blinds
    # 见证分类（统一：每个选码侧失败的族内位宽；逐 PRB：可增臂的逐 PRB 解）
    base_key = f'fixed:{fam}9'
    base_b = blinds.get(base_key)
    base_wire = fixed[f'{fam}9']['wire']
    wit = {}
    for k in fam_names:
        if fixed[k]['feasible']:
            wit[k] = 'fixed_low_feasible_sel'
            continue
        wit[k] = classify(base_b, blinds[f'fixed:{k}'], aug.get(k), blinds.get(f'aug:{k}'), base_wire)
    row['witness_uniform'] = wit
    if 'dyn_replay_fixed' in blinds:
        dd = dyn['aug']['best']
        a = dict(found=True, wire=dd['wire'], extra_ant_prb=2 * MD.K * (dd['ru_prg'] - SR.ru_prg(S0)))
        row['witness_perprb'] = classify(base_b, blinds['dyn_replay_fixed'], a, blinds.get('dyn:aug'), base_wire)
    row['base_wire'] = base_wire
    row['ref_wire'] = ref['wire']
    row.update(status='ok', n_local=V.n_local, blind_seconds=bl.seconds, seconds=time.perf_counter() - t0)
    row['deps_sha256'] = cd.dep_manifest()                        # 本工作进程实际载入的仓库内源文件
    return row


# ---------------------------------------------------------------- 阶段

def items(layouts, noises, splits, fams, M, B):
    out = []
    for split in splits:                                          # 7-1 在前（耗时长）
        for d in layouts:
            for n in noises:
                for f in fams:
                    out.append((d, n, split, f, M, B))
    return out


def phase_pilot(a, run):
    its = items(a.layouts, a.noises, a.splits, a.fams, a.M, a.B)
    run.log('作业数', len(its), 'workers', a.workers)
    (run.dir / 'rows').mkdir()
    t0 = time.perf_counter()
    fails = []
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(job, it): it for it in its}
        for f in as_completed(futs):
            it = futs[f]
            try:
                r = f.result()
            except Exception as e:                               # noqa: BLE001
                import traceback
                fails.append(dict(item=it, error=repr(e), tb=traceback.format_exc()))
                run.log('作业失败', it, repr(e))
                continue
            run.save_json(f'rows/{it[0]}_{it[1]}_{it[2]}_{it[3]}.json', r)
            run.log('完成', it[:4], r['status'], f"{r['seconds']:.1f}s", 'witness', r.get('witness_uniform'))
    wall = time.perf_counter() - t0
    cd.set_dims(a.M)                                              # 父进程载入工作进程所用模块，供 finish 的依赖快照
    import model_dfh                                              # noqa: F401
    import search_dfh                                             # noqa: F401
    run.meta['wall_seconds'] = wall
    run.meta['n_jobs'] = len(its)
    run.meta['n_failed'] = len(fails)
    run.save_json('failures.json', fails)
    run.log('墙钟', f'{wall:.1f}s', '失败', len(fails))
    return not fails


def phase_summary(a, run):
    import summary_dfh as SM
    dirs = [cd.RESULTS_DIR / x for x in a.src]
    rows = []
    for dd in dirs:
        for p in sorted((dd / 'rows').glob('*.json')):
            rows.append(json.loads(p.read_text()))
    res = SM.summarize(rows)
    res['sources'] = [str(x.relative_to(cd.TOPIC_DIR)) for x in dirs]
    run.save_json('summary.json', res)
    (run.dir / 'tables.md').write_text(SM.to_markdown(res), encoding='utf-8')
    run.log('行数', len(rows))
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--phase', required=True, choices=('pilot', 'summary'))
    p.add_argument('--layouts', type=int, nargs='*', default=cd.LAYOUTS['pilot'])
    p.add_argument('--noises', type=int, nargs='*', default=list(cd.NOISES))
    p.add_argument('--splits', nargs='*', default=['7-1', '7-2x'])
    p.add_argument('--fams', nargs='*', default=['bfp', 'bs', 'mu'])
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--M', type=int, default=M_DEFAULT)
    p.add_argument('--B', type=int, default=B_DEFAULT)
    p.add_argument('--src', nargs='*', default=[])
    p.add_argument('--name', default=None)
    p.add_argument('--tag', default=None)
    a = p.parse_args()
    assert a.workers <= 16, '任务书：最多 16 个单线程进程'
    for d in a.layouts:
        assert d not in cd.LAYOUTS['cal'] and d not in cd.LAYOUTS['test'], '先导不得使用校准或盲测布局'
    name = a.name or ('dfh_pilot' if a.phase == 'pilot' else 'dfh_summary')
    run = cd.Run(name, vars(a), a.tag)
    fn = phase_pilot if a.phase == 'pilot' else phase_summary
    cd.main_guard(run, lambda r: fn(a, r))


if __name__ == '__main__':
    main()
