"""DFH-20261203-02 · 正式组抽查重放（登记见主题根 experiments.md 的 P64-V1）。

选点（确定性，只读已登记的扫描与汇总目录）：
  (a) 补偿实例：汇总 compensation.csv 中每个 (噪声, 切分, 族) 按 (布局, N9, w) 排序的第一个实例，取基准（9 bit, N9）与补偿点（w, N′）两端；
  (b) 异常：每个切分独立功率最大比的点；每个切分按 (布局, 噪声, 格式, N) 排序的第一个 `frozen_infeasible` 点与任何独立功率超限点（至多 3 个/切分）；
  (c) 关键点：首个正式布局在 −90 dBm 的 Cat B BFP7 与 μ-law 8（层星座近无损）、Cat A BFP3 与 Cat B BFP3（N = 64）、Cat B 调制压缩 N = 4。
独立功率超限点另做（只作诊断，不改变状态或功率口径）：对每个超限 PRB 用逐 slot、逐天线显式循环重算 128 slot 独立流（种子码 194）
  与 16 slot 冻结流（种子码 3）的比率估计，须与行文件一致；另用未登记过的诊断流（种子码 195，[195, d, |噪声|, i]，1024 slot）估计
  该 PRB 最大天线比及其标准误，判断超限是否落在 128 slot 估计的抽样误差内。
对每个点：从 chains/<布局>.json 新建上下文，model64.eval_point(ser=True) 重算；与行文件中同一点逐位比较全部逐 PRB 数组、布局级 SE、
  状态与线路字节；完整序列化 + parse3 逐帧反解析的错误项须为 0，且与 fast64 线路字节、帧字节、帧数一致。
"""

import os

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'

import argparse                                                   # noqa: E402
import csv                                                        # noqa: E402
import json                                                       # noqa: E402
import time                                                       # noqa: E402
import traceback                                                  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import common_dfh as cd                                           # noqa: E402


def fam_of(fmt):
    return 'mod' if fmt == 'mod' else fmt.rstrip('0123456789')


def q_of(fmt):
    if fmt == 'mod':
        return ('mod', 0)
    f = fam_of(fmt)
    return (f, int(fmt[len(f):]))


def select(src, summ):
    rows = {}
    for p in sorted((src / 'rows').glob('*.json')):
        r = json.loads(p.read_text())
        rows[(r['d'], r['noise'], r['split'], r['fam'])] = r
    layouts = sorted({k[0] for k in rows})
    pts = {}
    for (d, noise, split, fam), r in rows.items():
        for p in r['points']:
            pts[(d, noise, split, p['fmt'], p['N'])] = p
    sel = {}

    def add(key, why):
        if key in pts:
            sel.setdefault(key, []).append(why)
    with open(summ / 'compensation.csv', newline='', encoding='utf-8') as f:
        comp = [c for c in csv.DictReader(f) if c['N_comp'] not in ('', 'None')]
    first = {}
    for c in sorted(comp, key=lambda c: (int(c['d']), int(c['N9']), -int(c['w']))):
        k = (int(c['noise']), c['split'], c['codec'])
        if k not in first:
            first[k] = c
    for k, c in sorted(first.items()):
        d, noise, split, fam = int(c['d']), int(c['noise']), c['split'], c['codec']
        add((d, noise, split, f'{fam}9', int(c['N9'])), f'comp_base {k}')
        add((d, noise, split, f"{fam}{int(c['w'])}", int(c['N_comp'])), f'comp_low {k}')
    for split in ('7-1', '7-2x'):
        cand = [(p['indep_pmax'], k) for k, p in pts.items() if k[2] == split]
        add(max(cand)[1], f'max_indep_pmax {split}')
        fz = sorted(k for k, p in pts.items() if k[2] == split and not p['frozen_ok'])
        for k in fz[:1]:
            add(k, f'frozen_infeasible {split}')
        ex = sorted(k for k, p in pts.items() if k[2] == split and not p['indep_ok'])
        for k in ex[:3]:
            add(k, f'indep_exceed {split}')
    d0 = layouts[0]
    for k, why in (((d0, -90, '7-2x', 'bfp7', 64), 'key catB bfp7'), ((d0, -90, '7-2x', 'mu8', 64), 'key catB mu8'),
                   ((d0, -90, '7-1', 'bfp3', 64), 'key catA bfp3'), ((d0, -90, '7-2x', 'bfp3', 64), 'key catB bfp3'),
                   ((d0, -90, '7-2x', 'mod', 4), 'key catB mod')):
        add(k, why)
    return sel, pts


def _grid(st, kind, i, rng_code):
    """kind ∈ {'ind', 'pow'}：State 的登记流；rng_code 给定时为诊断流 [rng_code, d, |噪声|, i]（同 cand3.seed 的构造）。"""
    import numpy as np
    import cand3 as C
    import codec3 as C3
    if rng_code is None:
        return st.layer_grid(kind, i)[0]
    rng = np.random.default_rng([rng_code, st.d, abs(int(st.noise)), i])
    return C3.layer_grid(rng, C.U, st.B, st.tmpl, st.qm)[0]


def explicit71(st, q, b, c, kind, n, rng_code=None):
    """Cat A：逐 slot、逐天线显式比率估计（同 accept64 C6）。→ (最大天线比, 最坏天线逐 slot 比的标准误)。"""
    import math
    import numpy as np
    import cand3 as C
    import env2
    ds = st.data_syms
    act = np.flatnonzero(st.masks[b])
    cod = C.ucodec(q, env2.P_MAX)
    num, den = np.zeros(len(act)), np.zeros(len(act))
    per = np.zeros((n, len(act)))
    ideal = np.sum(np.abs(c * st.W[b][act]) ** 2, axis=1)
    for i in range(n):
        S_ = _grid(st, kind, i, rng_code)[:, :, 12 * b:12 * b + 12]
        for a, j in enumerate(act):
            xj = np.einsum('u,usk->sk', c * st.W[b][j], S_)
            xh = cod.roundtrip(xj.reshape(1, -1), 12)['x_hat'].reshape(xj.shape)
            nu, de = np.sum(np.abs(xh[ds]) ** 2), np.sum(np.abs(xj[ds]) ** 2)
            num[a] += nu
            den[a] += de
            per[i, a] = nu / de * ideal[a] / env2.P_MAX
    ratio = ideal * (num / den) / env2.P_MAX
    k = int(np.argmax(ratio))
    return float(ratio.max()), float(np.std(per[:, k], ddof=1) / math.sqrt(n))


def explicit72(sc, q, b, c, kind, n, rng_code=None):
    """Cat B：显式 Δ（层 IQ 压缩误差的二阶矩，逐 slot 累加）与 diag(Ŵ(I+Δ)Ŵᴴ)/P_max（同 accept64 C6）。
    → (最大天线比, 最坏天线逐 slot 比的标准误)。"""
    import math
    import numpy as np
    import cand3 as C
    import env2
    import model64 as M6
    st = sc.st
    if q[0] == 'mod':
        raise ValueError('调制压缩不做显式重算（无损映射，C10）')
    ds = st.data_syms
    cod = C.ucodec(q, 1.0)
    Wh, _ = sc.weights(b, M6.W72, c)
    U = C.U
    A1, A0, cnt = np.zeros((U, U), complex), np.zeros((U, U), complex), 0
    per = []
    for i in range(n):
        S_ = _grid(st, kind, i, rng_code)
        sh = cod.roundtrip(S_.reshape(U * S_.shape[1], -1), 12)['x_hat'].reshape(S_.shape)
        a_ = sh[:, ds, 12 * b:12 * b + 12].reshape(U, -1)
        a0 = S_[:, ds, 12 * b:12 * b + 12].reshape(U, -1)
        A1 += a_ @ a_.conj().T
        A0 += a0 @ a0.conj().T
        cnt += a_.shape[1]
        Di = (a_ @ a_.conj().T - a0 @ a0.conj().T) / a_.shape[1]
        per.append([np.real(Wh[j] @ (np.eye(U) + Di) @ Wh[j].conj()) / env2.P_MAX for j in range(Wh.shape[0])])
    Dl = (A1 - A0) / cnt
    P = np.array([np.real(Wh[j] @ (np.eye(U) + Dl) @ Wh[j].conj()) for j in range(Wh.shape[0])]) / env2.P_MAX
    k = int(np.argmax(P))
    per = np.array(per)
    return float(P.max()), float(np.std(per[:, k], ddof=1) / math.sqrt(n))


def power_diag(M6, ctx, split, fmt, N, ref, mt):
    """只对行文件中独立功率 > 1 + P_TOL 的 PRB：显式重算 128 slot 独立值与 16 slot 冻结值（须与行文件一致），
    另用诊断流（种子码 195，1024 slot）估计该 PRB 最大天线比及标准误。只作诊断，不改变状态。"""
    q = q_of(fmt)
    sc = ctx.score(split, N, mt['mg'][split])
    st = sc.st
    out = []
    for b, pv in enumerate(ref['prb']['p_ind']):
        if pv <= 1 + M6.P_TOL:
            continue
        c = ref['prb']['c'][b]
        f = (lambda kind, n, code=None: explicit71(st, q, b, c, kind, n, code)) if split == '7-1' else \
            (lambda kind, n, code=None: explicit72(sc, q, b, c, kind, n, code))
        r128, se128 = f('ind', 128)
        r16, se16 = f('pow', 16)
        r1k, se1k = f(None, 1024, 195)
        out.append(dict(b=b, c=c, p_ind_row=pv, p_ind_se_row=None if ref['prb']['p_ind_se'] is None else
                        ref['prb']['p_ind_se'][b], frozen_r_row=ref['prb']['frozen_r'][b],
                        p_ind_explicit=r128, p_ind_se_explicit=se128, rel_ind=abs(r128 - pv) / pv,
                        frozen_r_explicit=r16, frozen_se_explicit=se16,
                        rel_frozen=abs(r16 - ref['prb']['frozen_r'][b]) / ref['prb']['frozen_r'][b],
                        z128_vs_1=(r128 - 1) / se128, diag1024_max=r1k, diag1024_se=se1k, diag1024_z_vs_1=(r1k - 1) / se1k))
    return out


def job(args):
    src_dir, d, noise, split, items = args
    cd.single_thread()
    import model64 as M6
    M6.set_dims64()
    import model_dfh as MD
    from pathlib import Path
    mt = MD.margin_table()
    ch = json.loads((Path(src_dir) / 'chains' / f'{d}.json').read_text())
    ctx = M6.Ctx(d, noise, ch['noises'][str(noise)])
    out = []
    for (fmt, N), ref, why in items:
        t = time.perf_counter()
        p = M6.eval_point(ctx, split, q_of(fmt), N, mt, ser=True)
        eq = {k: p['prb'][k] == ref['prb'][k] for k in p['prb']}
        same = dict(prb=all(eq.values()), prb_fields=eq, se=p['se'] == ref['se'], se_sel=p['se_sel'] == ref['se_sel'],
                    status=p['status'] == ref['status'], wire=p['wire'] == ref['wire'], frame=p['frame'] == ref['frame'],
                    frames=p['frames'] == ref['frames'], ru_wire=p['ru_wire'] == ref['ru_wire'])
        ok = bool(all(v for k, v in same.items() if k != 'prb_fields') and p['ser']['ok'] and p['ser']['fast_equal'])
        pdiag = None
        if any(v > 1 + M6.P_TOL for v in ref['prb']['p_ind']):              # 任何入选点只要有超限 PRB 就做诊断
            pdiag = power_diag(M6, ctx, split, fmt, N, ref, mt)
            ok = bool(ok and pdiag and all(x['rel_ind'] <= 1e-12 and x['rel_frozen'] <= 1e-12 for x in pdiag))
        out.append(dict(d=d, noise=noise, split=split, fmt=fmt, N=N, why=why, ok=ok, same=same, se=p['se'], wire=p['wire'],
                        power_diag=pdiag, status=p['status'], indep_pmax=p['indep_pmax'], ser=p['ser'], seconds=time.perf_counter() - t))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', required=True)
    p.add_argument('--summary', required=True)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--tag', default=None)
    a = p.parse_args()
    assert a.workers <= 16
    import model64 as M6
    M6.set_dims64()
    run = cd.Run('p64_replay', vars(a), a.tag)

    def body(run):
        src, summ = cd.RESULTS_DIR / a.src, cd.RESULTS_DIR / a.summary
        sel, pts = select(src, summ)
        groups = {}
        for (d, noise, split, fmt, N), why in sorted(sel.items()):
            groups.setdefault((d, noise, split), []).append(((fmt, N), pts[(d, noise, split, fmt, N)], '; '.join(why)))
        run.log('抽查点', len(sel), '组', len(groups))
        res, fails = [], []
        with ProcessPoolExecutor(a.workers) as ex:
            futs = {ex.submit(job, (str(src), *k, v)): k for k, v in groups.items()}
            for f in as_completed(futs):
                try:
                    r = f.result()
                except Exception as e:                           # noqa: BLE001
                    fails.append(dict(group=futs[f], error=repr(e), tb=traceback.format_exc()))
                    run.log('失败', futs[f], repr(e))
                    continue
                res += r
                for x in r:
                    run.log(x['d'], x['noise'], x['split'], x['fmt'], x['N'], x['why'], 'ok', x['ok'],
                            'ser', x['ser']['ok'], x['ser']['fast_equal'], f"{x['seconds']:.1f}s")
        res.sort(key=lambda x: (x['d'], x['noise'], x['split'], x['fmt'], x['N']))
        all_ok = bool(not fails and res and all(x['ok'] for x in res))
        run.save_json('replay.json', dict(n=len(res), all_ok=all_ok, failures=fails, items=res))
        run.log('all_ok', all_ok, 'n', len(res))
        return all_ok
    cd.main_guard(run, body)


if __name__ == '__main__':
    main()
