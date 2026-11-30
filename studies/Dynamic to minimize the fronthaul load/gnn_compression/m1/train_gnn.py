"""M1-E3：GNN v0 训练。{GNN（两轮消息传递）, 无消息传递对照} × {MRT, ZF} × 学习种子 {17, 37, 71}。

数据：M1-E1 的 small.npz（8 AP、3 UE、1 PRB，P = 10 mW）。训练布局 0–1499、验证布局 1500–1999，噪声 −90/−70/−50 dBm。
标签：穷举近优集合的软标签（MRT：主域激活 + 开放域分配；ZF：激活）。
模型选择：每 5 epoch 在验证集上按前缀解码（预算 N 或 N−U+1）算平均相对穷举缺口，取最小者。
训练前先跑 GNN 专项验收：特征对相位旋转不变、对重编号等变、对 P 与 σ² 同比缩放不变，特征的复幅度与评分器一致，
模型输出对重编号等变。
用法：python train_gnn.py --small <results/m1_small_*/small.npz> --workers 12
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import algos10 as al
import common
import score10 as sc
import sim10

P = 10.0
NOISES_SMALL = (-90, -80, -70, -60, -50)          # small.npz 的噪声顺序
TRAIN_NOISES = (-90, -70, -50)
SEEDS = (17, 37, 71)
EPOCHS, LR, BATCH, EVAL_EVERY, D = 150, 2e-3, 256, 5, 64


def states_for(layouts, noises):
    out = []
    for d in layouts:
        D_ = sim10.drop(8, 3, 1, d)
        for nd in noises:
            out.append((d, nd, D_['h'][0], sim10.noise_mw(D_['z'], nd)))
    return out


def labels_for(small, layouts, noises, F):
    ks = [NOISES_SMALL.index(nd) for nd in noises]
    L = np.array(list(layouts))
    if F == 'mrt':
        y = small['p10_lab_main'][L][:, ks].reshape(-1, 8)
        yo = small['p10_lab_open'][L][:, ks].reshape(-1, 8, 4)
        ref = small['p10_mrt'][L][:, ks, 1].reshape(-1)            # 主域穷举
        return y, yo, ref
    return small['p10_lab_zf'][L][:, ks].reshape(-1, 8), None, small['p10_zf'][L][:, ks, 0].reshape(-1)


def val_gap(model, feats, states, ref, F):
    import torch
    import gnn10 as G
    with torch.no_grad():
        act, op = model(*feats)
    act, op = act.numpy(), op.numpy()
    se = np.zeros(len(states))
    for i, (_, _, h, nz) in enumerate(states):
        if F == 'mrt':
            a = G.decode_mrt(h, P, nz, act[i], op[i])['prefix']
            se[i] = al.mrt_se_batch(h, P, a[None], [nz])[0, 0]
        else:
            m = G.decode_zf(h, P, nz, act[i])['prefix']
            se[i] = al.zf_se_batch(h, P, m[None], [nz])[0, 0]
    return float(np.mean((ref - se) / ref))


def train_one(job):
    F, mix, seed, small_path, outdir = job
    common.single_thread()
    import torch
    import gnn10 as G
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    small = np.load(small_path)
    tr = states_for(sim10.SPLITS['train'], TRAIN_NOISES)
    va = states_for(sim10.SPLITS['val'], TRAIN_NOISES)
    ftr = G.batch_features([(h, nz) for _, _, h, nz in tr], P)
    fva = G.batch_features([(h, nz) for _, _, h, nz in va], P)
    y, yo, _ = labels_for(small, sim10.SPLITS['train'], TRAIN_NOISES, F)
    _, _, ref_va = labels_for(small, sim10.SPLITS['val'], TRAIN_NOISES, F)
    y = torch.tensor(y, dtype=torch.float32)
    yo = torch.tensor(yo, dtype=torch.float32) if yo is not None else None
    d = D if mix else G.matched_d(sum(p.numel() for p in G.BiGNN(D, 2, True).parameters()))
    model = G.BiGNN(d, 2, mix)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    gen = torch.Generator().manual_seed(seed)
    n = len(tr)
    log, best = [], (np.inf, -1, None)
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        tot = 0.0
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            act, op = model(ftr[0][idx], ftr[1][idx], ftr[2][idx])
            loss = G.loss_fn(act, op, y[idx], yo[idx] if yo is not None else None)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
        rec = dict(epoch=ep, loss=tot / n)
        if ep % EVAL_EVERY == 0:
            model.eval()
            rec['val_gap'] = val_gap(model, fva, va, ref_va, F)
            if rec['val_gap'] < best[0]:
                best = (rec['val_gap'], ep, {k: v.clone() for k, v in model.state_dict().items()})
        log.append(rec)
    name = f'{F}_{"gnn" if mix else "nomp"}_s{seed}'
    out = Path(outdir) / name
    out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=best[2], d=d, rounds=2, mix=mix, F=F, seed=seed), out / 'model.pt')
    info = dict(name=name, F=F, mix=mix, seed=seed, d=d, params_total=sum(p.numel() for p in model.parameters()),
                params_used=G.used_params(model), best_val_gap=best[0], best_epoch=best[1],
                train_seconds=time.time() - t0, n_train=n, n_val=len(va))
    (out / 'train_log.json').write_text(json.dumps(dict(info=info, log=log), indent=1))
    return info


def gnn_acceptance():
    """特征与模型的不变性/等变性验收。"""
    import torch
    import gnn10 as G
    torch.manual_seed(0)
    res = {}
    D_ = sim10.drop(8, 3, 1, 9600)
    h, nz = D_['h'][0], sim10.noise_mw(D_['z'], -70)
    f0 = G.features(h, P, nz)
    rng = np.random.default_rng(1)
    hph = np.exp(1j * rng.uniform(0, 6.3, 3))[:, None] * h * np.exp(1j * rng.uniform(0, 6.3, 8))[None]
    res['phase_invariance_maxdiff'] = float(max(np.max(np.abs(a - b)) for a, b in zip(f0, G.features(hph, P, nz))))
    res['p_noise_scaling_maxdiff'] = float(max(np.max(np.abs(a - b)) for a, b in zip(f0, G.features(h, P * 7.3, nz * 7.3))))
    pi, sg = np.array([2, 0, 1]), np.array([3, 7, 0, 5, 1, 6, 2, 4])
    fp = G.features(h[pi][:, sg], P, nz[pi])
    res['relabel_feature_maxdiff'] = float(max(np.max(np.abs(fp[0] - f0[0][sg][:, pi])), np.max(np.abs(fp[1] - f0[1][sg])),
                                               np.max(np.abs(fp[2] - f0[2][pi]))))
    # 特征里的 g 与评分器的幅度表一致（共轭约定）：e5/e6/e7 由 g 构成；直接比对 g
    v = al.strongest_map(h)
    Gt = sc.mrt_gain_table(h, 1.0)
    g = h * (np.conj(h[v, np.arange(8)]) / np.abs(h[v, np.arange(8)]))[None]
    res['feature_gain_vs_scorer_maxdiff'] = float(np.max(np.abs(Gt[np.arange(8), :, v].T - g)))
    for mix in (True, False):
        m = G.BiGNN(32, 2, mix).eval()
        t = lambda f: tuple(torch.from_numpy(x[None]) for x in f)    # noqa: E731
        with torch.no_grad():
            a0, o0 = m(*t(f0))
            a1, o1 = m(*t(fp))
        a0, o0, a1, o1 = a0[0].numpy(), o0[0].numpy(), a1[0].numpy(), o1[0].numpy()
        perm_open = np.concatenate([[0], 1 + pi])
        res[f'model_equivariance_mix{int(mix)}'] = float(max(np.max(np.abs(a1 - a0[sg])),
                                                             np.max(np.abs(o1 - o0[sg][:, perm_open]))))
    # 无消息传递：改动其他 AP 的信道，本 AP 的输出只经输入特征变化（检查 UE 状态不进输出）
    m = G.BiGNN(32, 2, False).eval()
    e, a, u = (torch.from_numpy(x[None]) for x in f0)
    with torch.no_grad():
        a0, _ = m(e, a, u)
        a1, _ = m(e, a, u * 0 + 5.0)
    res['nomp_ignores_ue_state_maxdiff'] = float((a1 - a0).abs().max())
    res['pass'] = (res['phase_invariance_maxdiff'] < 1e-5 and res['p_noise_scaling_maxdiff'] < 1e-5
                   and res['relabel_feature_maxdiff'] < 1e-6 and res['feature_gain_vs_scorer_maxdiff'] < 1e-12
                   and res['model_equivariance_mix1'] < 1e-5 and res['model_equivariance_mix0'] < 1e-5
                   and res['nomp_ignores_ue_state_maxdiff'] == 0.0)
    return res


def main():
    common.single_thread()
    ap = argparse.ArgumentParser()
    ap.add_argument('--small', required=True)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--tag', default=None, help='同一天再次运行时的新目录后缀（不覆盖旧结果）')
    args = ap.parse_args()
    params = dict(P_mw=P, train_noises=TRAIN_NOISES, seeds=SEEDS, epochs=EPOCHS, lr=LR, batch=BATCH,
                  eval_every=EVAL_EVERY, d=D, rounds=2, small=args.small, device='cpu')
    run = common.Run('m1_train', params, tag=args.tag)
    acc = gnn_acceptance()
    run.save_json('gnn_acceptance.json', acc)
    run.log('gnn acceptance', acc)
    if not acc['pass']:
        run.finish(False)
        raise SystemExit('GNN 专项验收未通过')
    jobs = [(F, mix, s, args.small, str(run.dir)) for F in ('mrt', 'zf') for mix in (True, False) for s in SEEDS]
    with ProcessPoolExecutor(args.workers) as ex:
        infos = list(ex.map(train_one, jobs))
    for i in infos:
        run.log(i)
    run.save_json('train_summary.json', infos)
    run.finish(True)


if __name__ == '__main__':
    main()
