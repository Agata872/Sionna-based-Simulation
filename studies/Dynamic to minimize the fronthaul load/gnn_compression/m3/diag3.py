"""M3-02 诊断（不改动已登记结果）：

--phase power（M3-D1，只用验证布局 300–499）：按测试时的部署规则重放静态 7-1 配置。
  限值取 1 − k·m_q（m_q 为 M3-V1r 的功率裕度，k ∈ {0, 1, 2, 4}），c 先按比值近似给初值，再在冻结功率样本上真实重编码复核（与 exp3.exact 同一循环），
  然后在独立功率流（128 slot，基种子 194）上取逐 PRB、逐天线最大比值，统计超过 1 + 1e-6 的比例，以及选码样本 SE 相对 k = 0 的变化。
  目的：区分“验证与测试分布不同”和“裕度的标定口径与部署规则不一致”两种解释（M3-E1 中 7-1 静态 BFP9 违规率 4.0%，而 q99 标定预期约 1%）。

--phase timing（M3-T1）：单线程、冷缓存的决策时延。每个策略各自新建 Score 与 Ledger，计时只含候选打分、搜索与精确复打分，不含盲测与 profile。
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import cand3 as C
import common3 as cm
import exp3 as E

K_LIST = (0.0, 1.0, 2.0, 4.0)
CFGS = (('bfp', 9), ('bfp', 12), ('bfp', 7))


def mk_state(item):
    return C.State(item['layout'], item['noise'], [np.array([(int(k) >> j) & 1 for j in range(C.M)], bool) for k in item['masks']],
                   item['T'])


def power_job(args):
    item, margins = args
    cm.single_thread()
    import torch
    torch.set_num_threads(1)
    st = mk_state(item)
    out = dict(layout=item['layout'], noise=item['noise'], res=[])
    for q in CFGS:
        m = margins[str(q)]
        for k in K_LIST:
            sc = E.Score(st, '7-1', {str(q): k * m})
            sol = E.fixed_eval(sc, E.Ledger(st, '7-1'), [q] * st.B, None)
            pmax, pse, _ = E.indep_power(sc, sol, 128)
            out['res'].append(dict(q=list(q), k=k, m=k * m, c=list(map(float, sol['c'])), ok=bool(sol['ok']), se=float(sol['se']),
                                   r_ind=float(pmax), r_ind_se=pse))
    return out


def prg_job(args):
    """任务书定义的口径：PRG 峰值比差。stage='fit'：k = 0 规则（限值 1）下各 PRG 的冻结样本峰值与独立流峰值；
    stage='replay'：限值 1 − m_PRG 的部署规则重放，返回状态级最大独立比值。"""
    item, stage, mp = args
    cm.single_thread()
    import torch
    torch.set_num_threads(1)
    st = mk_state(item)
    out = dict(layout=item['layout'], noise=item['noise'], res=[])
    for q in CFGS:
        m = 0.0 if stage == 'fit' else mp[str(q)]
        sc = E.Score(st, '7-1', {str(q): m})
        sol = E.fixed_eval(sc, E.Ledger(st, '7-1'), [q] * st.B, None)
        if stage == 'fit':
            Pf, _ = C.power71_full(st, q, list(sol['c']))
            Pi, _ = C.power71_full(st, q, list(sol['c']), 128, 'ind')
            for g in range(st.n_prg):
                act = st.act_ant(g)
                pf = max(float(Pf[b, j]) for b in st.groups[g] for j in act)
                pi = max(float(Pi[b, j]) for b in st.groups[g] for j in act)
                out['res'].append(dict(q=list(q), g=g, c=float(sol['c'][g]), peak_frozen=pf, peak_ind=pi))
        else:
            pmax, _, _ = E.indep_power(sc, sol, 128)
            out['res'].append(dict(q=list(q), m=m, r_ind=float(pmax), se=float(sol['se'])))
    return out


def final_frames(sc, sol, static):
    """最终帧计费：在复核样本上真实编码并序列化完整账本（不含验收用的反解析）。"""
    st = sc.st
    S = st.layer_grid('chk')[0]
    _, enc = E.recon_slot(sc, sol, S)
    led = E.Ledger(st, sc.split, E.P0, 'messages', static)
    total = 0
    for r in range(C.N_RU):
        sts = led.streams(r, sol['qmap'], sol['wmap'], payload=lambda k: None, bfw_enc=enc.get('bfw'))
        if not sts:
            continue
        for s_ in sts:
            key = s_.eaxc if sc.split == '7-1' else s_.eaxc % 100

            def f(sym, prbs, comp, key=key):
                pars, iqs = [], []
                for b in prbs:
                    par, iq = enc[(key, b)]
                    iqs.append(iq[sym])
                    pars.append(0 if par is None else int(par[sym]))
                par = np.array(pars) if comp.meth in (1, 2, 3, 5, 7) else None
                if comp.meth == 1:
                    par = par & 0x0F
                return par, np.array(iqs), None
            s_.payload = f
        stat = None
        if static:
            q0 = sol['qmap'][0] if isinstance(sol['qmap'], (list, tuple)) else None
            stat = E.comp_of(q0, 'data', st.qm) if q0 is not None and q0[0] != 'mod' else None
        res = E.L.build_slot(sts, st.B, st.prg, st.tmpl, E.P0, sc.split, static=stat, symbol_mode='messages')
        total += res.totals['frame_bytes']
    return total


def timing_job(item):
    cm.single_thread()
    import torch
    torch.set_num_threads(1)
    cal = json.loads((cm.RESULTS_DIR / 'm3_val1r_20261129' / 'calibration.json').read_text())
    margins = {s: dict(cal['margins'][s], __rho__=cal['rho'][s]) for s in cal['margins']}
    choice = json.loads((cm.RESULTS_DIR / 'm3_val2_20261129' / 'choice.json').read_text())['choice']
    st = mk_state(item)
    T = st.T
    st.layer_grid('sel')                       # 符号网格是输入，不计入决策时延
    for i in range(C.N_POW):
        st.layer_grid('pow', i)
    out = dict(layout=item['layout'], noise=item['noise'])
    for split in ('7-1', '7-2x'):
        tm = {}

        def fresh():
            return E.Score(st, split, margins[split], cal['se_margins'][split]), E.Ledger(st, split, E.P0)
        sc, led = fresh()
        t0 = time.perf_counter()
        uc = [E.prg_candidates(sc, g, uniform_only=True) for g in range(st.n_prg)]
        sol, _ = E.search(sc, led, uc, T, uniform=True)
        tm['uniform_opt'] = time.perf_counter() - t0
        if sol is not None:
            t1 = time.perf_counter()
            final_frames(sc, sol, False)
            tm['uniform_opt_e2e'] = tm['uniform_opt'] + time.perf_counter() - t1
        sc, led = fresh()
        t0 = time.perf_counter()
        ca = [E.prg_candidates(sc, g) for g in range(st.n_prg)]
        sol, _ = E.search(sc, led, ca, T)
        tm['per_prb'] = time.perf_counter() - t0
        if sol is not None:
            t1 = time.perf_counter()
            final_frames(sc, sol, False)
            tm['per_prb_e2e'] = tm['per_prb'] + time.perf_counter() - t1
        sc, led = fresh()
        t0 = time.perf_counter()
        E.closed_form(sc, led, T)
        tm['closed_form'] = time.perf_counter() - t0
        sc, _ = fresh()
        t0 = time.perf_counter()
        bfp9 = ('bfp', 9)
        sol = E.fixed_eval(sc, E.Ledger(st, split, E.P0, static=True), [bfp9] * st.B, None if split == '7-1' else [bfp9] * st.n_prg)
        tm['static_bfp9'] = time.perf_counter() - t0
        t1 = time.perf_counter()
        final_frames(sc, sol, True)
        tm['static_bfp9_e2e'] = tm['static_bfp9'] + time.perf_counter() - t1
        if split == '7-2x':
            sc, led = fresh()
            t0 = time.perf_counter()
            E.fixed_eval(sc, led, [('mod', 0)] * st.B, [bfp9] * st.n_prg)
            tm['mod_bfp9'] = time.perf_counter() - t0
        vq, vw = choice[split]
        vq = tuple(vq)
        vw = None if vw is None else tuple(vw)
        sc, _ = fresh()
        t0 = time.perf_counter()
        E.fixed_eval(sc, E.Ledger(st, split, E.P0, static=vq[0] != 'mod'), [vq] * st.B, None if split == '7-1' else [vw] * st.n_prg)
        tm['val_static'] = time.perf_counter() - t0
        out[split] = tm
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=('power', 'prg', 'timing'), required=True)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--n-timing', type=int, default=64)
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    act = json.loads((cm.RESULTS_DIR / 'm3_act_20261129' / 'act.json').read_text())
    if a.phase == 'power':
        run = cm.Run('m3_powdiag', vars(a), tag=a.tag)
        cal = json.loads((cm.RESULTS_DIR / 'm3_val1r_20261129' / 'calibration.json').read_text())
        margins = cal['margins']['7-1']
        items = [x for x in E.state_items(act, range(300, 500)) if x['feasible']]
        t0 = time.perf_counter()
        with ProcessPoolExecutor(a.workers) as ex:
            res = list(ex.map(power_job, [(x, margins) for x in items], chunksize=2))
        summ = {}
        for q in CFGS:
            for k in K_LIST:
                v = [y for r in res for y in r['res'] if tuple(y['q']) == q and y['k'] == k]
                base = {(r['layout'], r['noise']): [y for y in r['res'] if tuple(y['q']) == q and y['k'] == 0.0][0]['se'] for r in res}
                viol = np.array([y['r_ind'] > 1 + 1e-6 for y in v])
                dse = []
                for r in res:
                    y = [z for z in r['res'] if tuple(z['q']) == q and z['k'] == k][0]
                    dse.append((y['se'] - base[(r['layout'], r['noise'])]) / r_T(act, r))
                p = viol.mean()
                summ[f'{q}|k={k}'] = dict(n=len(v), margin=v[0]['m'], violation_rate=float(p),
                                         violation_se=float(np.sqrt(p * (1 - p) / len(v))), n_violation=int(viol.sum()),
                                         excess_max=float(max([y['r_ind'] - 1 for y in v])),
                                         se_change_over_T=dict(mean=float(np.mean(dse)), min=float(np.min(dse))))
        run.save_json('powdiag_rows.json', res)
        run.save_json('powdiag_summary.json', summ)
        run.log('完成', len(res), '个验证状态', f'{time.perf_counter() - t0:.0f} s')
        for k_, v_ in summ.items():
            run.log(k_, v_)
        run.finish(True)
    elif a.phase == 'prg':
        run = cm.Run('m3_prgcal', vars(a), tag=a.tag)
        items = [x for x in E.state_items(act, range(300, 500)) if x['feasible']]
        t0 = time.perf_counter()
        with ProcessPoolExecutor(a.workers) as ex:
            fit = list(ex.map(prg_job, [(x, 'fit', None) for x in items], chunksize=2))
        mp, fit_stats = {}, {}
        for q in CFGS:
            d = np.array([y['peak_ind'] - y['peak_frozen'] for r in fit for y in r['res'] if tuple(y['q']) == q])
            mp[str(q)] = float(max(0.0, np.quantile(d, 0.99)))
            fit_stats[str(q)] = dict(n_prg=int(len(d)), q50=float(np.quantile(d, 0.5)), q99=float(np.quantile(d, 0.99)),
                                     max=float(d.max()))
        run.log('PRG 峰值比差的 99% 分位', mp)
        with ProcessPoolExecutor(a.workers) as ex:
            rep = list(ex.map(prg_job, [(x, 'replay', mp) for x in items], chunksize=2))
        summ = {}
        for q in CFGS:
            v = np.array([y['r_ind'] > 1 + 1e-6 for r in rep for y in r['res'] if tuple(y['q']) == q])
            p = float(v.mean())
            summ[str(q)] = dict(m_prg=mp[str(q)], fit=fit_stats[str(q)], n_states=int(len(v)), n_violation=int(v.sum()),
                                violation_rate=p, violation_se=float(np.sqrt(p * (1 - p) / len(v))))
        run.save_json('prgcal_rows.json', dict(fit=fit, replay=rep))
        run.save_json('prgcal_summary.json', summ)
        run.log('完成', len(items), '个验证状态', f'{time.perf_counter() - t0:.0f} s', summ)
        run.finish(True)
    else:
        run = cm.Run('m3_timing', vars(a), tag=a.tag)
        fz = E.load_frozen()
        items = []
        for it in fz['states']:
            if it['exact_feasible'] and it['noise_dbm'] in (-90, -70, -50):
                src = it['greedy_back'] if it['greedy_back']['found'] else it['exact']
                items.append(dict(layout=it['layout'], noise=it['noise_dbm'], T=it['T'], masks=src['masks']))
        rng = np.random.default_rng(0)
        items = [items[i] for i in sorted(rng.choice(len(items), size=min(a.n_timing, len(items)), replace=False))]
        t0 = time.perf_counter()
        with ProcessPoolExecutor(a.workers) as ex:
            res = list(ex.map(timing_job, items, chunksize=1))
        summ = {}
        for sp in ('7-1', '7-2x'):
            keys = sorted({k for r in res for k in r[sp]})
            summ[sp] = {k: dict(p50_ms=float(np.percentile([r[sp][k] * 1e3 for r in res if k in r[sp]], 50)),
                                p95_ms=float(np.percentile([r[sp][k] * 1e3 for r in res if k in r[sp]], 95)),
                                n=sum(1 for r in res if k in r[sp]))
                        for k in keys}
        run.save_json('timing_rows.json', res)
        run.save_json('timing_summary.json', summ)
        run.log('完成', len(res), '个状态', f'{time.perf_counter() - t0:.0f} s', summ)
        run.finish(True)


def r_T(act, r):
    return act[str(r['layout'])][str(r['noise'])]['T']


if __name__ == '__main__':
    main()
