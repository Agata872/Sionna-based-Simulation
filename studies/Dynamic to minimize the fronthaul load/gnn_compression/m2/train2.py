"""M2-E2：GNN 与无消息传递对照训练（主单元 K = 4、U = 4、B = 4、PRG = 2、ε = 0，ZF）。

数据：M2-E1 的 labels_main.npz；训练 = 布局 0–299 与追加流 10000–10699，噪声 −90/−70/−50 dBm，每状态 2 个 PRG。
标签：各尺寸 m 的估计最优掩码中含天线 j 的比例（软标签，BCE）。
选点：每 5 epoch 在验证布局 300–499（同 3 个噪声档）上解码（前缀加替换 + 共同打分 + 状态级 DP），
      以平均超额天线数（相对精确最少，根/PRB）最小者为准；并记录验证集的回退前达标率。
训练前先做 GNN 专项验收（相位旋转不变、P/σ² 同比缩放不变、UE 与 RU/天线重编号等变、无消息传递对照不读 UE 状态与 RU 汇聚）。
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import common2 as cm
import env2
import zf2

NOISES = (-90, -80, -70, -60, -50)
TRAIN_K = (0, 2, 4)
M, K, U, B, P = 16, 4, 4, 4, 2
SEEDS = (17, 37, 71)
EPOCHS, LR, BS, EVAL_EVERY, D = 60, 2e-3, 128, 5, 64


def state_ref(d):
    """验证状态的 T（整 RU 参考）与精确最少成本：由 labels_main.npz 的 exact_best 与 15 个整 RU 掩码给出。"""
    Dd = env2.drop(d, M, K, U, B, 0.0)
    groups = env2.prgs(B, P)
    ru = np.repeat(((np.arange(1, 16)[:, None] >> np.arange(4)) & 1).astype(bool), K, axis=1)
    sig = [env2.noise_mw(n) for n in NOISES]
    ref = np.zeros(len(NOISES))
    for g in groups:
        est, _, _, _ = zf2.eval_masks(Dd['Hh'][g], Dd['H'][g], ru, env2.P_MAX, sig)
        ref += est.max(1)
    return Dd, groups, 0.98 * ref


def build(layouts, labels_by_d):
    import gnn2 as G
    feats, ys = [], []
    for d in layouts:
        Dd = env2.drop(d, M, K, U, B, 0.0)
        for k in TRAIN_K:
            s2 = env2.noise_mw(NOISES[k])
            for gi, g in enumerate(env2.prgs(B, P)):
                feats.append(G.features(Dd['Hh'][g], K, env2.P_MAX, s2))
                ys.append(labels_by_d[d][gi, k])
    return feats, np.array(ys, np.float32)


def validate(model, vstates, exact_cost):
    import gnn2 as G
    ex, found = [], []
    for (d, k), (Dd, groups, tgt) in vstates.items():
        r = G.decode_state(model, Dd['Hh'], Dd['H'], groups, K, U, env2.P_MAX, env2.noise_mw(NOISES[k]), tgt[k])
        found.append(r['found'])
        if r['found']:
            ex.append((r['cost'] - exact_cost[(d, k)]) / B)
    return float(np.mean(ex)) if ex else np.inf, float(np.mean(found))


def train_job(job):
    arch, seed, labels_path, outdir = job
    cm.single_thread()
    import torch
    import gnn2 as G
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    z = np.load(labels_path)
    lab = {int(d): z['labels'][i] for i, d in enumerate(z['layouts'])}
    exb = {int(d): z['exact_best'][i] for i, d in enumerate(z['layouts'])}
    train = [d for d in list(env2.SPLITS['train']) + list(env2.SPLITS['train_extra']) if d in lab]
    feats, y = build(train, lab)
    e, a, u = G.batch(feats)
    y = torch.from_numpy(y)
    vstates, exact_cost = {}, {}
    for d in env2.SPLITS['val']:
        Dd, groups, tgt = state_ref(d)
        for k in TRAIN_K:
            vstates[(d, k)] = (Dd, groups, tgt)
            opts = [[(len(g) * m, exb[d][gi, k, m], m) for m in range(M + 1) if np.isfinite(exb[d][gi, k, m])]
                    for gi, g in enumerate(groups)]
            exact_cost[(d, k)] = zf2.dp_min_cost(opts, tgt[k])[0]
    mix = arch == 'gnn'
    d_ = D if mix else G.matched_d(sum(p.numel() for p in G.BiGNN2(D, 2, True).parameters()))
    model = G.BiGNN2(d_, 2, mix)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    gen = torch.Generator().manual_seed(seed)
    n = len(y)
    log, best = [], (np.inf, -1, None, None)
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        tot = 0.0
        for i in range(0, n, BS):
            idx = perm[i:i + BS]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(e[idx], a[idx], u[idx], K), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        rec = dict(epoch=ep, loss=tot / n)
        if ep % EVAL_EVERY == 0:
            model.eval()
            rec['val_excess'], rec['val_found'] = validate(model, vstates, exact_cost)
            if rec['val_excess'] < best[0]:
                best = (rec['val_excess'], ep, {k_: v.clone() for k_, v in model.state_dict().items()}, rec['val_found'])
        log.append(rec)
    name = f'{arch}_s{seed}'
    out = Path(outdir) / name
    out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=best[2], d=d_, rounds=2, mix=mix, seed=seed), out / 'model.pt')
    info = dict(name=name, d=d_, params_total=sum(p.numel() for p in model.parameters()), params_used=G.used_params(model),
                best_val_excess=best[0], best_val_found=best[3], best_epoch=best[1], seconds=time.time() - t0, n_train=n)
    (out / 'train_log.json').write_text(json.dumps(dict(info=info, log=log), indent=1))
    return info


def gnn_acceptance():
    import torch
    import gnn2 as G
    torch.manual_seed(0)
    Dd = env2.drop(9900, M, K, U, B, 0.0)
    Hg = Dd['Hh'][[0, 1]]
    s2 = env2.noise_mw(-70)
    f0 = G.features(Hg, K, env2.P_MAX, s2)
    rng = np.random.default_rng(3)
    ph = np.exp(1j * rng.uniform(0, 6.3, U))[None, :, None] * Hg * np.exp(1j * rng.uniform(0, 6.3, M))[None, None]
    r = {'phase': float(max(np.abs(x - y).max() for x, y in zip(f0, G.features(ph, K, env2.P_MAX, s2))))}
    r['scaling'] = float(max(np.abs(x - y).max() for x, y in zip(f0, G.features(Hg, K, env2.P_MAX * 3.7, s2 * 3.7))))
    pu = np.array([2, 0, 3, 1])
    ru_perm = np.array([1, 3, 0, 2])
    within = np.array([2, 0, 3, 1])
    pa = (ru_perm[:, None] * K + within[None]).ravel()
    fp = G.features(Hg[:, pu][:, :, pa], K, env2.P_MAX, s2)
    r['relabel_features'] = float(max(np.abs(fp[0] - f0[0][pa][:, pu]).max(), np.abs(fp[1] - f0[1][pa]).max(),
                                      np.abs(fp[2] - f0[2][pu]).max()))
    for mix in (True, False):
        m = G.BiGNN2(32, 2, mix).eval()
        with torch.no_grad():
            l0 = m(*G.batch([f0]), K)[0].numpy()
            l1 = m(*G.batch([fp]), K)[0].numpy()
        r[f'model_equivariance_mix{int(mix)}'] = float(np.abs(l1 - l0[pa]).max())
    m = G.BiGNN2(32, 2, False).eval()
    e_, a_, u_ = G.batch([f0])
    with torch.no_grad():
        r['nomp_ignores_ue'] = float((m(e_, a_, u_ + 9.0, K) - m(e_, a_, u_, K)).abs().max())
    r['pass'] = (r['phase'] < 1e-5 and r['scaling'] < 1e-5 and r['relabel_features'] < 1e-5
                 and r['model_equivariance_mix1'] < 1e-4 and r['model_equivariance_mix0'] < 1e-4
                 and r['nomp_ignores_ue'] == 0.0)
    return r


def main():
    cm.single_thread()
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', required=True)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    run = cm.Run('m2_train', dict(labels=a.labels, seeds=SEEDS, epochs=EPOCHS, lr=LR, batch=BS, d=D, train_noises=TRAIN_K,
                                  cell=dict(M=M, K=K, U=U, B=B, PRG=P, eps=0.0), device='cpu'), tag=a.tag)
    acc = gnn_acceptance()
    run.save_json('gnn_acceptance.json', acc)
    run.log('gnn acceptance', acc)
    if not acc['pass']:
        run.finish(False)
        raise SystemExit('GNN 专项验收未通过')
    jobs = [(arch, s, a.labels, str(run.dir)) for arch in ('gnn', 'nomp') for s in SEEDS]
    with ProcessPoolExecutor(a.workers) as ex:
        infos = list(ex.map(train_job, jobs))
    for i in infos:
        run.log(i)
    run.save_json('train_summary.json', infos)
    run.finish(True)


if __name__ == '__main__':
    main()
