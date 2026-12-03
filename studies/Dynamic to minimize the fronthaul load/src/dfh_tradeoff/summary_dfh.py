"""DFH-20261202-02 汇总（只读 rows，不重新计算）：分母、见证分类、统一/逐 PRB 两臂、账本与盲评核对的最大偏差、耗时。

分母（plan）：主分母为全部预登记状态（布局 × 噪声，按切分与族计）；其次 BFP9 基准盲评达标、结论可判定的状态。
节省的区间为按布局聚类的 bootstrap 95% 区间（先导只有 3 个布局，仅作格式演示，不作推断）。
"""

import numpy as np

RNG_SEED = 20261202


def cluster_ci(vals, clusters, n_boot=4000):
    vals = np.asarray(vals, float)
    if len(vals) == 0:
        return dict(n=0, mean=None, lo=None, hi=None, n_clusters=0)
    cl = np.asarray(clusters)
    uc = np.unique(cl)
    rng = np.random.default_rng(RNG_SEED)
    by = [vals[cl == c] for c in uc]
    bs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uc), len(uc))
        v = np.concatenate([by[i] for i in pick])
        bs.append(v.mean())
    return dict(n=int(len(vals)), mean=float(vals.mean()), lo=float(np.quantile(bs, 0.025)),
                hi=float(np.quantile(bs, 0.975)), n_clusters=int(len(uc)))


def _blind_ok(b):
    return bool(b and b['attain_est'] and b.get('power_ok', True))


def summarize(rows):
    out = dict(n_rows=len(rows))
    states = {}
    for r in rows:
        states.setdefault((r['d'], r['noise']), dict(d=r['d'], noise=r['noise'], T=r['T'], F_ref=r['F_ref'], zf_ub=r['zf_ub'],
                                                     zf_reaches=r['zf_reaches'], status={}))
        states[(r['d'], r['noise'])]['status'][f"{r['split']}|{r['fam']}"] = r['status']
    out['states'] = sorted(states.values(), key=lambda x: (x['d'], x['noise']))
    # 见证分类计数（统一 qmap，每个族内位宽）
    wit = {}
    for r in rows:
        key = f"{r['split']}|{r['fam']}"
        w = wit.setdefault(key, dict(n_rows=0, status={}, by_width={}, any_witness_states=0, perprb={}))
        w['n_rows'] += 1
        w['status'][r['status']] = w['status'].get(r['status'], 0) + 1
        if r['status'] != 'ok':
            continue
        anyw = False
        for k, c in r['witness_uniform'].items():
            bw = w['by_width'].setdefault(k, {})
            bw[c] = bw.get(c, 0) + 1
            anyw |= c == 'witness'
        w['any_witness_states'] += int(anyw)
        if 'witness_perprb' in r:
            w['perprb'][r['witness_perprb']] = w['perprb'].get(r['witness_perprb'], 0) + 1
    out['witness'] = wit
    # 切分 × 族 × 噪声：状态数、见证覆盖、条件节省（相对族内 q9 固定基准、通用 BFP9 参考、族内固定臂统一最佳）
    det = {}
    for r in rows:
        key = f"{r['split']}|{r['fam']}|{r['noise']}"
        x = det.setdefault(key, dict(n_states=0, status={}, any_witness=0, witnesses=[], best_per_state=[]))
        x['n_states'] += 1
        x['status'][r['status']] = x['status'].get(r['status'], 0) + 1
        if r['status'] != 'ok':
            continue
        famw = [k for k in r['witness_uniform']]
        fb = [r['fixed'][k]['wire'] for k in famw if r['fixed'][k]['feasible']]
        fam_fixed_best = min(fb) if fb else None
        ws = []
        for k, c in r['witness_uniform'].items():
            if c != 'witness':
                continue
            a = r['aug'][k]
            ws.append(dict(d=r['d'], q=k, extra_ru_prg=a['extra_ru_prg'], wire=a['wire'], base_wire=r['base_wire'],
                           s_base=1 - a['wire'] / r['base_wire'], s_ref=1 - a['wire'] / r['ref_wire'],
                           s_fixbest=None if fam_fixed_best is None else 1 - a['wire'] / fam_fixed_best,
                           blind_se_over_T=r['blind'][f'aug:{k}']['se_est_over_T']))
        x['witnesses'] += ws
        if ws:
            x['any_witness'] += 1
            b = max(ws, key=lambda w: w['s_base'])
            x['best_per_state'].append(dict(d=r['d'], q=b['q'], s_base=b['s_base'], s_ref=b['s_ref'], s_fixbest=b['s_fixbest']))
    for x in det.values():
        bp = x['best_per_state']
        x['ci_s_base'] = cluster_ci([b['s_base'] for b in bp], [b['d'] for b in bp])
        x['ci_s_fixbest'] = cluster_ci([b['s_fixbest'] for b in bp if b['s_fixbest'] is not None],
                                       [b['d'] for b in bp if b['s_fixbest'] is not None])
    out['by_split_fam_noise'] = det
    # 族内两臂（只在族内 9→3 bit 中比较，不含 fx16、mod）：每个作业一行
    fam_rows = []
    for r in rows:
        if r['status'] != 'ok':
            continue
        bl = r['blind']
        names = list(r['witness_uniform'].keys())
        fx = [(r['fixed'][k]['wire'], 'fixed', k) for k in names if r['fixed'][k]['feasible']]
        ag = list(fx) + [(r['aug'][k]['wire'], 'aug', k) for k in names if k in r['aug'] and r['aug'][k].get('found')]

        def info(t):
            if t is None:
                return None
            _, kind, k = t
            v = r[kind][k]
            b = bl.get(f'{kind}:{k}')
            tot = (b or {}).get('ser', {}).get('total') if b else None
            return dict(kind=kind, q=k, wire=v['wire'], ru_prg=v['ru_prg'], extra_ru_prg=v.get('extra_ru_prg', 0),
                        frames=v['frames'], peak_wire=v['peak_wire'], c_wire=tot['c_wire'] if tot else None,
                        u_wire=tot['u_wire'] if tot else None, blind_se_over_T=b['se_est_over_T'] if b else None,
                        power=b.get('power_max_ratio') if b else None, blind_ok=_blind_ok(b), full=bool(b and 'power_ok' in b))
        fb = info(min(fx)) if fx else None
        ab = info(min(ag)) if ag else None
        dy = {}
        for arm in ('fixed', 'aug'):
            dd = r['dyn'].get(arm)
            if dd and dd.get('found'):
                b = bl.get(f'dyn:{arm}')
                dy[arm] = dict(start=dd.get('start'), wire=dd['best']['wire'], uniform_wire=dd['uniform']['wire'] if dd.get('uniform') else None,
                               mixed=dd['mixed'], n_formats_used=dd.get('n_formats_used'), n_cands=dd.get('n_cands'),
                               n_feasible=dd.get('n_feasible'), blind_ok=_blind_ok(b),
                               blind_se_over_T=b['se_est_over_T'] if b else None)
        fam_rows.append(dict(d=r['d'], noise=r['noise'], split=r['split'], fam=r['fam'], ref_wire=r['ref_wire'],
                             base_wire=r['base_wire'], fixed=fb, aug=ab, dyn=dy,
                             save_aug_vs_fixed=None if not (fb and ab) else 1 - ab['wire'] / fb['wire'],
                             blind_both_ok=bool(fb and ab and fb['blind_ok'] and ab['blind_ok']),
                             same_budget_recovers={k: v.get('recovers') for k, v in r.get('same_budget', {}).items()},
                             witness_perprb=r.get('witness_perprb')))
    fam_rows.sort(key=lambda x: (x['split'], x['fam'], x['d'], x['noise']))
    out['family_arms'] = fam_rows
    # 参考（BFP9 冻结掩码与 fx16 不压缩参考，取自 bfp 作业）
    refs = []
    for r in rows:
        if r['status'] != 'ok' or r['fam'] != 'bfp':
            continue
        b = r['blind'].get('ref') or {}
        tot = b.get('ser', {}).get('total', {})
        f16 = r.get('ref_fx16') or {}
        refs.append(dict(d=r['d'], noise=r['noise'], split=r['split'], wire=r['ref_wire'], ru_prg=r['ref']['ru_prg'],
                         frames=r['ref']['frames'], c_wire=tot.get('c_wire'), u_wire=tot.get('u_wire'),
                         peak_wire=r['ref']['peak_wire'], se_over_T_blind=b.get('se_est_over_T'),
                         power=b.get('power_max_ratio'), fx16_wire=f16.get('wire'), fx16_ru_prg=f16.get('ru_prg'),
                         sources=r['ref'].get('sources'), ls_moves=r['ref'].get('ls_moves'),
                         pool_best_wire=r['ref'].get('pool_best_wire')))
    refs.sort(key=lambda x: (x['split'], x['d'], x['noise']))
    out['references'] = refs
    # 每个 (状态, 切分) 合并各族：统一与逐 PRB 两臂
    arms = {}
    for r in rows:
        if r['status'] != 'ok':
            continue
        a = arms.setdefault((r['d'], r['noise'], r['split']), dict(d=r['d'], noise=r['noise'], split=r['split'],
                                                                  ref_wire=r['ref_wire'], cands={}))
        bl = r['blind']
        for k, v in r['fixed'].items():
            if v['feasible']:
                b = bl.get(f'fixed:{k}')
                a['cands'][('fixed_uniform', k)] = dict(wire=v['wire'], ru_prg=v['ru_prg'], blind_ok=_blind_ok(b),
                                                        full_blind=bool(b and 'power_ok' in b))
        for k, v in r['aug'].items():
            if v.get('found'):
                b = bl.get(f'aug:{k}')
                a['cands'][('aug_uniform', k)] = dict(wire=v['wire'], ru_prg=v['ru_prg'], blind_ok=_blind_ok(b),
                                                      full_blind=True)
        for arm in ('fixed', 'aug'):
            dd = r['dyn'].get(arm)
            if dd and dd.get('found'):
                b = bl.get(f'dyn:{arm}')
                a['cands'][(f'{arm}_dyn', r['fam'])] = dict(wire=dd['best']['wire'], ru_prg=dd['best']['ru_prg'],
                                                           blind_ok=_blind_ok(b), mixed=dd['mixed'], full_blind=True)
        a['ref_blind_ok'] = _blind_ok(bl.get('ref'))
    arm_rows = []
    for a in arms.values():
        c = a.pop('cands')

        def best(kinds, need_blind=False):
            xs = [(v['wire'], k) for k, v in c.items() if k[0] in kinds and (v['blind_ok'] or not need_blind)]
            return min(xs) if xs else None
        fu = best(('fixed_uniform',))
        au = best(('fixed_uniform', 'aug_uniform'))
        fd = best(('fixed_uniform', 'fixed_dyn'))
        ad = best(('fixed_uniform', 'aug_uniform', 'fixed_dyn', 'aug_dyn'))
        fu_b = best(('fixed_uniform',), True)
        au_b = best(('fixed_uniform', 'aug_uniform'), True)
        a.update(fixed_uniform=fu, aug_uniform=au, fixed_dyn=fd, aug_dyn=ad, fixed_uniform_blind=fu_b, aug_uniform_blind=au_b,
                 save_aug_vs_fixed_uniform=None if not (fu and au) else 1 - au[0] / fu[0],
                 save_aug_vs_fixed_uniform_blind=None if not (fu_b and au_b) else 1 - au_b[0] / fu_b[0],
                 save_aug_vs_ref=None if not au else 1 - au[0] / a['ref_wire'],
                 save_fixed_vs_ref=None if not fu else 1 - fu[0] / a['ref_wire'],
                 save_dyn_vs_uniform_fixed=None if not (fu and fd) else 1 - fd[0] / fu[0],
                 save_dyn_vs_uniform_aug=None if not (au and ad) else 1 - ad[0] / au[0])
        arm_rows.append(a)
    arm_rows.sort(key=lambda x: (x['split'], x['d'], x['noise']))
    out['arms'] = arm_rows
    agg = {}
    for split in ('7-1', '7-2x'):
        xs = [a for a in arm_rows if a['split'] == split]
        for k in ('save_aug_vs_fixed_uniform', 'save_aug_vs_fixed_uniform_blind', 'save_aug_vs_ref', 'save_fixed_vs_ref',
                  'save_dyn_vs_uniform_fixed', 'save_dyn_vs_uniform_aug'):
            v = [(a[k], a['d']) for a in xs if a[k] is not None]
            agg[f'{split}|{k}'] = cluster_ci([x[0] for x in v], [x[1] for x in v])
    out['agg'] = agg
    # 核对项的最大偏差（全部完整盲评）
    chk = dict(n_full=0, ser_bad=0, fast_frame_diff_max=0, fast_frames_diff_max=0, bit_diff_max=0, direct_se_rel_max=0.0,
               direct_c_unequal=0, direct_ok_unequal=0, power_max_ratio_max=0.0, power_violations=0,
               c_msg_mixed_format=0, c_udcomphdr_nonzero=0, bfw_mismatch=0, bundle_cross_prg=0, bfw_undefined_ref=0)
    for r in rows:
        for b in (r.get('blind') or {}).values():
            if not b or 'ser' not in b:
                continue
            chk['n_full'] += 1
            s = b['ser']
            chk['ser_bad'] += int(not s['ok'])
            for k_, k2 in (('fast_frame_diff_max', 'fast_frame_diff'), ('fast_frames_diff_max', 'fast_frames_diff'),
                           ('bit_diff_max', 'bit_diff_max')):
                chk[k_] = max(chk[k_], s['checks'][k2])
            for k_ in ('c_msg_mixed_format', 'c_udcomphdr_nonzero', 'bfw_mismatch', 'bundle_cross_prg', 'bfw_undefined_ref'):
                chk[k_] += s['checks'][k_]
            dd = b.get('direct')
            if dd:
                chk['direct_se_rel_max'] = max(chk['direct_se_rel_max'], dd['se_rel_diff'])
                chk['direct_c_unequal'] += int(not dd['c_equal'])
                chk['direct_ok_unequal'] += int(not dd['ok_equal'])
            if 'power_max_ratio' in b:
                chk['power_max_ratio_max'] = max(chk['power_max_ratio_max'], b['power_max_ratio'])
                chk['power_violations'] += int(not b['power_ok'])
    out['checks'] = chk
    out['timing'] = dict(seconds=[dict(d=r['d'], noise=r['noise'], split=r['split'], fam=r['fam'], s=r['seconds'],
                                       n_local=r.get('n_local'), blind=r.get('blind_seconds'), parts=r.get('timing'))
                                  for r in rows],
                         total_cpu_seconds=float(sum(r['seconds'] for r in rows)))
    return out


def _f(x, nd=4):
    return '—' if x is None else (f'{x:.{nd}f}' if isinstance(x, float) else str(x))


def _pct(x):
    return '—' if x is None else f'{100 * x:.1f}%'


def to_markdown(S):
    """summary 的表格版（报告直接引用；数值全部来自 summary.json）。"""
    L = ['# DFH-20261202-02 先导汇总表', '', '## 状态（D05）', '',
         '| 布局 | 噪声 dBm | T | 主导参考 | 整 RU ZF 上限 | ZF 可达 | 各作业状态 |', '|---|---|---|---|---|---|---|']
    for x in S['states']:
        st = ', '.join(f'{k}: {v}' for k, v in sorted(x['status'].items()))
        L.append(f"| {x['d']} | {x['noise']} | {x['T']:.6f} | {x['F_ref']} | {x['zf_ub']:.6f} | {x['zf_reaches']} | {st} |")
    L += ['', '## BFP9 参考与 fx16 不压缩参考', '',
          '| 切分 | 布局 | 噪声 | BFP9 wire | RU-PRG | 帧 | C wire | U wire | 峰值 RU | 盲评 SE/T | 功率 | fx16 wire |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for x in S['references']:
        L.append(f"| {x['split']} | {x['d']} | {x['noise']} | {x['wire']} | {x['ru_prg']} | {x['frames']} | {_f(x['c_wire'])} | "
                 f"{_f(x['u_wire'])} | {x['peak_wire']} | {_f(x['se_over_T_blind'], 5)} | {_f(x['power'], 5)} | {_f(x['fx16_wire'])} |")
    L += ['', '## 族内两臂（9→3 bit，统一 qmap；节省 = 1 − 可增臂/固定臂）', '',
          '| 切分 | 族 | 布局 | 噪声 | 固定臂 | wire | 盲评 SE/T | 可增臂 | wire | +RU-PRG | 盲评 SE/T | 功率 | 节省 | 两臂盲评达标 | 逐 PRB 固定/可增 wire（混合） |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for x in S['family_arms']:
        fb, ab, dy = x['fixed'], x['aug'], x['dyn']
        dys = ' / '.join(f"{dy[a]['wire']}({'混' if dy[a]['mixed'] else '统'})" if a in dy else '—' for a in ('fixed', 'aug'))
        L.append(f"| {x['split']} | {x['fam']} | {x['d']} | {x['noise']} | {fb['q'] if fb else '—'} | {fb['wire'] if fb else '—'} | "
                 f"{_f(fb['blind_se_over_T'], 5) if fb else '—'} | {(ab['q'] + ('*' if ab['kind'] == 'aug' else '')) if ab else '—'} | "
                 f"{ab['wire'] if ab else '—'} | {ab['extra_ru_prg'] if ab else '—'} | {_f(ab['blind_se_over_T'], 5) if ab else '—'} | "
                 f"{_f(ab['power'], 5) if ab else '—'} | {_pct(x['save_aug_vs_fixed'])} | {x['blind_both_ok']} | {dys} |")
    L += ['', '（* = 嵌套加 RU 后的格式；无 * 表示族内固定掩码最佳即为可增臂最佳）', '',
          '## 全库两臂（各族合并，含 fx16 与 Cat B mod）', '',
          '| 切分 | 布局 | 噪声 | BFP9 wire | 固定臂 | 可增臂 | 节省（可增/固定） | 盲评确认的节省 | 逐 PRB（固定/可增） |', '|---|---|---|---|---|---|---|---|---|']
    for a in S['arms']:
        def t(v):
            return '—' if not v else f'{v[1][0]}:{v[1][1]} {v[0]}'
        L.append(f"| {a['split']} | {a['d']} | {a['noise']} | {a['ref_wire']} | {t(a['fixed_uniform'])} | {t(a['aug_uniform'])} | "
                 f"{_pct(a['save_aug_vs_fixed_uniform'])} | {_pct(a['save_aug_vs_fixed_uniform_blind'])} | "
                 f"{_pct(a['save_dyn_vs_uniform_fixed'])} / {_pct(a['save_dyn_vs_uniform_aug'])} |")
    L += ['', '## 见证分类（统一 qmap，按族内位宽计数）', '']
    for k, w in sorted(S['witness'].items()):
        L.append(f"- {k}：作业 {w['n_rows']}，状态 {w['status']}，有见证的状态 {w['any_witness_states']}，逐 PRB {w['perprb']}")
        for q, c in sorted(w['by_width'].items(), key=lambda z: -int(''.join(ch for ch in z[0] if ch.isdigit()) or 0)):
            L.append(f'  - {q}: {c}')
    L += ['', '## 核对项（全部完整盲评）', '', '| 项 | 值 |', '|---|---|']
    for k, v in S['checks'].items():
        L.append(f'| {k} | {v} |')
    tm = S['timing']
    secs = sorted(tm['seconds'], key=lambda z: -z['s'])
    L += ['', f"## 耗时：作业 CPU 合计 {tm['total_cpu_seconds']:.0f} s；最长 5 个作业", '']
    for z in secs[:5]:
        L.append(f"- {z['d']}/{z['noise']} {z['split']} {z['fam']}：{z['s']:.1f} s（盲评 {_f(z['blind'], 1)} s，局部评估 {z['n_local']}）")
    return '\n'.join(L) + '\n'
