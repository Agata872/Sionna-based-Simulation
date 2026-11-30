"""M3-03 50 PRB 压缩对照：验证集校准（--phase cal）与测试（--phase test）。

激活来自 act50.py 的冻结结果（M3-A50 / M3-A50v）。策略（两个切分）：
  static_bfp9（7-2x 为 IQ 与权值都用 BFP9）、mod_bfp9（仅 7-2x）、uniform_opt（统一配置按完整帧字节升序逐个精算，取第一个可行者）、
  per_prb（逐 PRB：候选域上的拉格朗日净荷松弛下界 + 逐 δ 层、逐 λ 的 Viterbi 段头感知启发式；可行解按快路径字节升序精算）。
7-2x 另计 A.6 臂：uniform_opt 与 per_prb 的配置不变，只把 DMRS 符号改为方法 8（段头掩码的选择性发送），C-plane 用 SE 4、reMask 全 1。
SE 判据 SE ≥ T·(1 + δ)，δ 为 50 PRB 验证集的相对裕度；功率限值 1 − k·m_q（m_q 取 M3-V1r，k 由验证集重放选定）。
"""

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import cand3 as C
import common3 as cm
import exp3 as E
import ledger3 as L
import proto3 as P

TOL = 1e-9
BFP9 = ('bfp', 9)
MOD = ('mod', 0)
OCC = {g: np.array([(k % 2) == g for k in range(12)]) for g in (0, 1)}   # CDM 组 g 的子载波（偶 / 奇）


def mk_state(it):
    return C.State(it['d'], it['noise'], [np.array([(int(k) >> j) & 1 for j in range(C.M)], bool) for k in it['masks']], it['T'],
                   B=it['B'], prg=2)


def cand_payload(st, split, g, x):
    pay = 0
    n_e = len(st.act_ant(g)) if split == '7-1' else C.U * len(st.act_ru(g))
    for q in x['qs']:
        pay += n_e * (len(st.data_syms) * E.prb_bytes(q, 'data', st.qm) + len(st.tmpl.dmrs) * E.prb_bytes(q, 'dmrs', st.qm))
    if split == '7-2x':
        pay += C.U * len(st.act_ru(g)) * E.bundle_payload(x['w'])
    return pay


def cs_init(sc, qmap, wmap):
    st = sc.st
    out = []
    for g in range(st.n_prg):
        qs = [qmap[b] for b in st.groups[g]]
        out.append(sc.scale71(g, qs) if sc.split == '7-1' else sc.scale72(g, qs, wmap[g])[0])
    return out


def exact_check(sc, qmap, wmap, cs0, T):
    cs, se, ok, _ = sc.exact(qmap, wmap, cs0)
    d = sc.dse(qmap, wmap)
    return dict(qmap=qmap, wmap=wmap, c=cs, se=se, ok=ok, d=d, feasible=bool(ok and se >= T * (1 + d) - TOL))


def uniform_opt(sc, led, T, fam=None):
    st = sc.st
    if fam is None:
        fam = C.IQ71 if sc.split == '7-1' else [(q, w) for q in C.IQ72 for w in C.W72]
    lst = []
    for f in fam:
        qmap = [f] * st.B if sc.split == '7-1' else [f[0]] * st.B
        wmap = None if sc.split == '7-1' else [f[1]] * st.n_prg
        lst.append((int(led.bytes(qmap, wmap)), qmap, wmap))
    n_exact = 0
    for byt, qmap, wmap in sorted(lst, key=lambda x: x[0]):
        n_exact += 1
        r = exact_check(sc, qmap, wmap, cs_init(sc, qmap, wmap), T)
        if r['feasible']:
            return dict(r, bytes=byt), dict(n_space=len(lst), n_exact=n_exact)
    return None, dict(n_space=len(lst), n_exact=n_exact)


def viterbi(nodes, trans):
    cost = nodes[0].copy()
    back = []
    for g in range(1, len(nodes)):
        tot = cost[:, None] + trans[g]
        arg = np.argmin(tot, axis=0)
        cost = tot[arg, np.arange(tot.shape[1])] + nodes[g]
        back.append(arg)
    k = int(np.argmin(cost))
    if not np.isfinite(cost[k]):
        return None
    ch = [k]
    for g in range(len(nodes) - 1, 0, -1):
        k = int(back[g - 1][k])
        ch.append(k)
    return ch[::-1]


def per_prb(sc, led, T, uni, budget_s=120.0, fam=None):
    """返回 (最好的已验证解, 信息)。下界在候选打分域上成立（证书适用域见 M3-C1）。fam：配置族（缺省为 IQ71 / IQ72 × W72）。"""
    t0 = time.perf_counter()
    st, G, split = sc.st, sc.st.n_prg, sc.split
    cands = [E.prg_candidates(sc, g, fam=fam) for g in range(G)]
    t_cand = time.perf_counter() - t0
    A = []
    for g in range(G):
        cs = [x for x in cands[g] if x['ok']]
        lab = {}
        A.append(dict(c=cs, pay=np.array([cand_payload(st, split, g, x) for x in cs], float), se=np.array([x['se'] for x in cs]),
                      d=np.array([x['d'] for x in cs]),
                      first=np.array([lab.setdefault(x['qs'][0], len(lab)) for x in cs]),
                      last=np.array([lab.setdefault(x['qs'][-1], len(lab)) for x in cs]),
                      intra=np.array([x['qs'][0] != x['qs'][-1] for x in cs], float),
                      w=np.array([lab.setdefault(('w', x['w']), len(lab)) for x in cs]), lab=lab))
    n_sym = len(st.tmpl.pdsch)

    def n_e(g):
        return len(st.act_ant(g)) if split == '7-1' else C.U * len(st.act_ru(g))

    def n_common(g1, g2):
        if split == '7-1':
            return len(set(st.act_ant(g1)) & set(st.act_ant(g2)))
        return C.U * len(set(st.act_ru(g1)) & set(st.act_ru(g2)))
    h_sec, h_w = n_sym * 6 + 8, 100
    # 统一标签：跨 PRG 比较配置需用同一编码
    glob = {}
    for g in range(G):
        inv = {v: k for k, v in A[g]['lab'].items()}
        for key in ('first', 'last', 'w'):
            A[g][key + '_g'] = np.array([glob.setdefault(inv[v], len(glob)) for v in A[g][key]])
    trans = [None]
    for g in range(1, G):
        nc = n_common(g - 1, g)
        t_ = h_sec * nc * (A[g - 1]['last_g'][:, None] != A[g]['first_g'][None, :])
        if split == '7-2x':
            t_ = t_ + h_w * nc * (A[g - 1]['w_g'][:, None] != A[g]['w_g'][None, :])
        trans.append(t_.astype(float))
    intra = [h_sec * n_e(g) * A[g]['intra'] for g in range(G)]
    oh = led.oh_min()
    levels = sorted(set(float(x) for a in A for x in a['d']))
    lb_levels, pool, n_dp = [], {}, 0
    for dl in levels:
        thr = st.B * T * (1 + dl)
        allow = [a['d'] <= dl + 1e-15 for a in A]
        if any(not al.any() for al in allow):
            continue
        if sum(float(a['se'][al].max()) for a, al in zip(A, allow)) < thr - TOL:
            continue

        def Lf(lam):
            return sum(float(np.min(np.where(al, a['pay'] - lam * a['se'], np.inf))) for a, al in zip(A, allow)) + lam * thr
        lo, hi = 0.0, 1.0
        while Lf(hi) > Lf(hi / 2) and hi < 1e9:
            hi *= 2
        a_, b_ = lo, hi
        gr = (math.sqrt(5) - 1) / 2
        x1, x2 = b_ - gr * (b_ - a_), a_ + gr * (b_ - a_)
        f1, f2 = Lf(x1), Lf(x2)
        for _ in range(80):
            if f1 < f2:
                a_, x1, f1 = x1, x2, f2
                x2 = a_ + gr * (b_ - a_)
                f2 = Lf(x2)
            else:
                b_, x2, f2 = x2, x1, f1
                x1 = b_ - gr * (b_ - a_)
                f1 = Lf(x1)
        lam_star = (a_ + b_) / 2
        lb = max(f1, f2)
        lb_levels.append(dict(delta=dl, lb_payload=lb, lam=lam_star))
        for mult in (0.7, 0.85, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0, 5.0):
            if time.perf_counter() - t0 > budget_s:
                break
            lam = lam_star * mult
            nodes = [np.where(al, a['pay'] - lam * a['se'] + ic, np.inf) for a, al, ic in zip(A, allow, intra)]
            ch = viterbi(nodes, trans)
            n_dp += 1
            if ch is None:
                continue
            se_tot = sum(float(A[g]['se'][k]) for g, k in enumerate(ch))
            dmax = max(float(A[g]['d'][k]) for g, k in enumerate(ch))
            if se_tot < st.B * T * (1 + dmax) - TOL:
                continue
            key = tuple(ch)
            if key not in pool:
                qmap = [q for g, k in enumerate(ch) for q in A[g]['c'][k]['qs']]
                wmap = None if split == '7-1' else [A[g]['c'][k]['w'] for g, k in enumerate(ch)]
                pool[key] = dict(qmap=qmap, wmap=wmap, cs0=[A[g]['c'][k]['c'] for g, k in enumerate(ch)],
                                 bytes=int(led.bytes(qmap, wmap)))
    lb_payload = min([x['lb_payload'] for x in lb_levels], default=None)
    best = None if uni is None else dict(uni)
    n_exact = n_rej = 0
    timeout = False
    for x in sorted(pool.values(), key=lambda v: v['bytes']):
        if best is not None and x['bytes'] >= best['bytes']:
            break
        if time.perf_counter() - t0 > budget_s:
            timeout = True
            break
        n_exact += 1
        r = exact_check(sc, x['qmap'], x['wmap'], x['cs0'], T)
        if r['feasible']:
            best = dict(r, bytes=x['bytes'])
            break
        n_rej += 1
    lb = None if lb_payload is None else lb_payload + oh
    info = dict(n_cand=[len(a['c']) for a in A], n_levels=len(levels), n_levels_feasible=len(lb_levels), n_dp=n_dp,
                n_pool=len(pool), n_exact=n_exact, n_rejected=n_rej, lb=lb, oh_min=oh,
                ub=None if best is None else best['bytes'], gap=None if (best is None or lb is None) else (best['bytes'] - lb) / best['bytes'],
                from_uniform=bool(best is not None and uni is not None and best['bytes'] == uni['bytes'] and best['qmap'] == uni['qmap']),
                timeout=timeout or (time.perf_counter() - t0 > budget_s), t_cand=t_cand, t_total=time.perf_counter() - t0)
    return best, info


# ---------------------------------------------------------------- A.6 臂（7-2x：DMRS 改为方法 8）

def selective_streams(led, r, qmap, wmap):
    """与 Ledger.streams 相同，但调制压缩的 DMRS 符号用方法 8（段头掩码的选择性发送），dmrs_remask = None（C-plane SE 4、reMask 全 1）。"""
    out = []
    for s_ in led.streams(r, qmap, wmap):
        grp = (s_.eaxc % 100) // 2

        def cfg(b, cls, base=s_.cfg):
            c = base(b, cls)
            if c is not None and cls == 'dmrs' and c.meth == 4:
                return P.Comp(8, c.width)
            return c

        def pay(sym, prbs, comp, grp=grp):
            iq = np.zeros((len(prbs), 12, 2), np.int64)
            par = None
            if comp.meth in P.SELECTIVE:
                return par, iq, np.tile(OCC[grp], (len(prbs), 1))
            if comp.meth in (1, 2, 3, 5, 7):
                par = np.zeros(len(prbs), np.int64)
            return par, iq, None
        out.append(L.Stream(eaxc=s_.eaxc, cfg=cfg, payload=pay, bfw=s_.bfw, beam_base=s_.beam_base, dmrs_remask=None))
    return out


def plain_streams(led, r, qmap, wmap):
    out = []
    for s_ in led.streams(r, qmap, wmap):
        def pay(sym, prbs, comp):
            iq = np.zeros((len(prbs), 12, 2), np.int64)
            par = np.zeros(len(prbs), np.int64) if comp.meth in (1, 2, 3, 5, 7) else None
            return par, iq, None
        out.append(L.Stream(eaxc=s_.eaxc, cfg=s_.cfg, payload=pay, bfw=s_.bfw, beam_base=s_.beam_base, dmrs_remask=s_.dmrs_remask))
    return out


def arm_bytes(st, qmap, wmap, profile=E.P0, symbol_mode='messages', selective=False):
    """完整账本（ledger3，非快路径）的帧字节与分项；selective=True 为 A.6 臂。"""
    led = E.Ledger(st, '7-2x', profile, symbol_mode)
    tot, items, frames, n_frames = 0, {}, [], 0
    for r in range(C.N_RU):
        sts = (selective_streams if selective else plain_streams)(led, r, qmap, wmap)
        if not sts:
            continue
        res = L.build_slot(sts, st.B, st.prg, st.tmpl, profile, '7-2x', symbol_mode=symbol_mode)
        tot += res.totals['frame_bytes']
        n_frames += res.totals['frames']
        for k, v in res.by_item.items():
            items[k] = items.get(k, 0) + v
        frames += [f['record']['frame_bytes'] for f in res.frames]
    return dict(bytes=int(tot), items=items, n_frames=n_frames, n_short=sum(1 for f in frames if f <= profile.min_payload + profile.eth_overhead))


# ---------------------------------------------------------------- 作业

def load_cal(path):
    cal = json.loads((cm.RESULTS_DIR / path / 'cal50.json').read_text())
    return cal


def test_job(args):
    item, cal, flags = args
    cm.single_thread()
    import torch
    torch.set_num_threads(1)
    st = mk_state(item)
    T = st.T
    out = dict(layout=item['d'], noise=item['noise'], T=T, B=st.B)
    for split in ('7-1', '7-2x'):
        tim = {}
        mg = {k: v * cal['k'] for k, v in cal['m_q'][split].items()}
        sc = E.Score(st, split, mg, cal['se_margins'][split])
        led = E.Ledger(st, split, E.P0)
        led_s = E.Ledger(st, split, E.P0, static=True)
        S = {}
        t0 = time.perf_counter()
        fs = E.fixed_eval(sc, led_s, [BFP9] * st.B, None if split == '7-1' else [BFP9] * st.n_prg)
        S['static_bfp9'] = dict(fs, static=True)
        tim['static_bfp9'] = time.perf_counter() - t0
        if split == '7-2x':
            t0 = time.perf_counter()
            S['mod_bfp9'] = dict(E.fixed_eval(sc, led, [MOD] * st.B, [BFP9] * st.n_prg), static=False)
            tim['mod_bfp9'] = time.perf_counter() - t0
        t0 = time.perf_counter()
        uni, uinfo = uniform_opt(sc, led, T)
        tim['uniform_opt'] = time.perf_counter() - t0
        t0 = time.perf_counter()
        per, pinfo = per_prb(sc, led, T, uni, flags.get('budget', 120.0))
        tim['per_prb'] = time.perf_counter() - t0
        hq = E.HIGH[split]
        high = None
        for name, sol, info in (('uniform_opt', uni, uinfo), ('per_prb', per, pinfo)):
            fb = sol is None
            if fb:
                if high is None:
                    high = E.fixed_eval(sc, led, [hq if split == '7-1' else hq[0]] * st.B, None if split == '7-1' else [hq[1]] * st.n_prg)
                sol = high
            S[name] = dict(sol, static=False, fallback=fb, info=info)
        for name, s_ in S.items():
            s_['attain_score'] = bool(s_['se'] >= T - TOL)
            if flags.get('blind', True):
                t0 = time.perf_counter()
                s_['blind'] = E.blind(sc, s_, T, static=s_.get('static', False))
                tim[name + '_blind'] = time.perf_counter() - t0
        if split == '7-2x':
            for name in ('uniform_opt', 'per_prb'):
                s_ = S[name]
                if s_['qmap'][0][0] != 'mod' and not any(q[0] == 'mod' for q in s_['qmap']):
                    continue
                arms = {}
                for pname, prof, sm in (('P0', E.P0, 'messages'), ('SE6', E.P0, 'se6')):
                    a0 = arm_bytes(st, s_['qmap'], s_['wmap'], prof, sm, False)
                    a1 = arm_bytes(st, s_['qmap'], s_['wmap'], prof, sm, True)
                    arms[pname] = dict(plain=a0, selective=a1)
                s_['a6'] = arms
        n_eaxc = (int(sum(1 for j in range(C.M) if any(st.masks[g][j] for g in range(st.n_prg)))) if split == '7-1' else
                  int(C.U * sum(1 for r in range(C.N_RU) if any(st.masks[g][r * C.K:(r + 1) * C.K].any() for g in range(st.n_prg)))))
        out[split] = dict(strategies={k: E._clean(v) for k, v in S.items()}, timing=tim, n_eaxc=n_eaxc,
                          ideal_se=E.ideal_se(sc))
    return out


def cal_job(args):
    item, m_q, se4, ks = args
    cm.single_thread()
    import torch
    torch.set_num_threads(1)
    st = mk_state(item)
    T = st.T
    S_chk = st.layer_grid('chk')[0]

    def chk_se(sc, sol):
        xh_b, _ = E.recon_slot(sc, sol, S_chk)
        se = 0.0
        for b in range(st.B):
            Sd = C.data_cols(st, S_chk[:, :, 12 * b:12 * b + 12].transpose(1, 0, 2))
            se += C.se_prb(st, b, C.data_cols(st, xh_b[b]), Sd, 'est')
        return se / st.B
    out = dict(layout=item['d'], noise=item['noise'], T=T, se=[], power=[])
    for split in ('7-1', '7-2x'):
        sc = E.Score(st, split, {})
        if split == '7-1':
            fam = [(q, None) for q in C.IQ71]
        else:
            fam = [(q, w) for q in C.IQ72 for w in C.W72 if se4['7-2x'].get(str((q, w)), 0.0) > 1e-9]
        for q, w in fam:
            sol = E.fixed_eval(sc, E.Ledger(st, split), [q] * st.B, None if split == '7-1' else [w] * st.n_prg)
            out['se'].append(dict(split=split, q=list(q), w=None if w is None else list(w), se_sel=float(sol['se']),
                                  se_chk=float(chk_se(sc, sol))))
    for q in (('bfp', 9), ('bfp', 7)):
        for k in ks:
            sc = E.Score(st, '7-1', {str(q): k * m_q['7-1'][str(q)]})
            sol = E.fixed_eval(sc, E.Ledger(st, '7-1'), [q] * st.B, None)
            pmax, pse, _ = E.indep_power(sc, sol, 128)
            out['power'].append(dict(q=list(q), k=k, r_ind=float(pmax), ok=bool(sol['ok'])))
    return out


def items_from(act_dir):
    A = json.loads((cm.RESULTS_DIR / act_dir / 'act50.json').read_text())
    return [dict(d=s['d'], noise=s['noise'], T=s['T'], B=s['B'], masks=s['masks'], category=s['category'])
            for s in A['states'] if s['masks'] is not None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=('cal', 'test'), required=True)
    ap.add_argument('--act', default='m3_act50_20261129')
    ap.add_argument('--cal', default='m3_cal50_20261129')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--first', type=int, default=None)
    ap.add_argument('--last', type=int, default=None)
    ap.add_argument('--budget', type=float, default=120.0)
    ap.add_argument('--no-blind', action='store_true')
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    run = cm.Run('m3_cal50' if a.phase == 'cal' else 'm3_test50', vars(a), tag=a.tag)
    items = items_from(a.act)
    if a.first is not None:
        items = [x for x in items if a.first <= x['d'] <= (a.last if a.last is not None else 10 ** 9)]
    t0 = time.perf_counter()
    if a.phase == 'cal':
        v1r = json.loads((cm.RESULTS_DIR / 'm3_val1r_20261129' / 'calibration.json').read_text())
        m_q, se4 = v1r['margins'], v1r['se_margins']
        ks = (2.0, 3.0)
        with ProcessPoolExecutor(a.workers) as ex:
            res = list(ex.map(cal_job, [(x, m_q, se4, ks) for x in items], chunksize=1))
        se_m = {'7-1': {}, '7-2x': {}}
        for sp in ('7-1', '7-2x'):
            d_ = {}
            for r in res:
                for x in r['se']:
                    if x['split'] != sp:
                        continue
                    key = str(tuple(x['q'])) if sp == '7-1' else str((tuple(x['q']), tuple(x['w'])))
                    d_.setdefault(key, []).append((x['se_sel'] - x['se_chk']) / r['T'])
            se_m[sp] = {k: float(max(0.0, np.quantile(v, 0.99))) for k, v in d_.items()}
        # 7-2x 中 4 PRB 相对裕度为 0（确定性）的配置对不在 50 PRB 上重估，取 0
        for k, v in se4['7-2x'].items():
            se_m['7-2x'].setdefault(k, 0.0 if v <= 1e-9 else se_m['7-2x'].get(k, v))
        viol = {}
        for q in ('bfp', 9), ('bfp', 7):
            for k in ks:
                v = [x['r_ind'] > 1 + 1e-6 for r in res for x in r['power'] if tuple(x['q']) == q and x['k'] == k]
                viol[f'{q}|{k}'] = dict(n=len(v), n_violation=int(sum(v)))
        k_sel = None
        for k in ks:
            if all(viol[f'{q}|{k}']['n_violation'] == 0 for q in (('bfp', 9), ('bfp', 7))):
                k_sel = k
                break
        k_sel = k_sel if k_sel is not None else max(ks) * 2
        cal = dict(k=k_sel, m_q=m_q, se_margins=se_m, power_replay=viol, n_states=len(res),
                   rule='k = {2, 3} 中验证集 BFP9/BFP7 独立流违规均为 0 的最小值（都不满足时取 6）')
        run.save_json('cal50_rows.json', res)
        run.save_json('cal50.json', cal)
        run.log('完成', len(res), f'{time.perf_counter() - t0:.0f} s', dict(k=k_sel, viol=viol,
                se71={k: round(v, 5) for k, v in list(se_m['7-1'].items())[:8]}))
        run.finish(True)
        return
    cal = load_cal(a.cal)
    flags = dict(budget=a.budget, blind=not a.no_blind)
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(test_job, [(x, cal, flags) for x in items], chunksize=1)):
            rows.append(r)
            if (i + 1) % 25 == 0:
                run.log(f'{i + 1}/{len(items)}，{time.perf_counter() - t0:.0f} s')
    run.save_json('rows.json', dict(rows=rows, cal=a.cal, act=a.act, flags=flags))
    run.log('完成', len(rows), f'{time.perf_counter() - t0:.0f} s')
    run.finish(True)


if __name__ == '__main__':
    main()
