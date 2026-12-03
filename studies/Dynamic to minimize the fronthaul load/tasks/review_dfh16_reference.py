"""Independent 16-RU D05 reference using direct SVD and explicit MRT."""

import argparse
import itertools
import json
import os
import sys
from pathlib import Path

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'gnn_compression' / 'm2'))
import env2

NOISE_DBM = (-90, -70, -50)
NOISE_MW = 10 ** (np.array(NOISE_DBM) / 10)
N_RU, K, U, B = 16, 4, 4, 50


def values(effective):
    power = abs(effective) ** 2
    signal = np.diagonal(power, axis1=-2, axis2=-1)
    other = np.maximum(0, power.sum(axis=-1) - signal)
    return np.log2(1 + signal[..., None] / (other[..., None] + NOISE_MW)).sum(axis=(0, 2))


def zf_prg(ch, subsets):
    best = np.full(3, -np.inf)
    for group in subsets:
        for start in range(0, len(group), 1024):
            sites = group[start:start + 1024]
            indices = (sites[:, :, None] * K + np.arange(K)).reshape(len(sites), -1)
            active_ch = np.take(ch, indices, axis=-1).transpose(0, 2, 1, 3)
            u, s, vh = np.linalg.svd(active_ch[0], full_matrices=False)
            valid = s[:, -1] > 1e-6 * s[:, 0]  # Match the model's 1e-12 Gram eigenvalue ratio.
            if not np.any(valid):
                continue
            weights = ((vh[valid].conj().transpose(0, 2, 1) / s[valid, None, :])
                       @ u[valid].conj().transpose(0, 2, 1))
            peak = (abs(weights) ** 2).sum(axis=-1).max(axis=-1)
            weights *= np.sqrt(env2.P_MAX / peak)[:, None, None]
            best = np.maximum(best, values(active_ch[:, valid] @ weights).max(axis=0))
    return best


def mrt_prg(ch, active_ru):
    h0 = ch[0].reshape(U, N_RU, K)
    users = (abs(h0) ** 2).sum(axis=-1).argmax(axis=0)
    if len(set(users)) != U:
        return None
    effective = np.zeros((2, U, N_RU, U), complex)
    for ru, user in enumerate(users):
        h = h0[user, ru]
        w = np.sqrt(env2.P_MAX) * h.conj() / abs(h).max()
        effective[:, :, ru, user] = ch[:, :, ru * K:(ru + 1) * K] @ w
    legal = np.column_stack([active_ru[:, users == u].any(axis=1) for u in range(U)]).all(axis=1)
    per_subset = np.einsum('cr,burv->bcuv', active_ru[legal].astype(float), effective)
    return values(per_subset).max(axis=0)


def reference(layout):
    channel = env2.drop(layout, N_RU * K, K, U, B, 0.0)['H']
    subsets = [np.array(list(itertools.combinations(range(N_RU), size))) for size in range(1, N_RU + 1)]
    active_ru = ((np.arange(1, 1 << N_RU)[:, None] >> np.arange(N_RU)) & 1).astype(bool)
    zf, mrt = np.zeros(3), np.zeros(3)
    mrt_legal = True
    for start in range(0, B, 2):
        group = channel[start:start + 2]
        zf += zf_prg(group, subsets)
        mr = mrt_prg(group, active_ru) if mrt_legal else None
        mrt_legal = mr is not None
        if mrt_legal:
            mrt += mr
    zf /= B
    mrt /= B
    return dict(layout=layout, noise_dbm=NOISE_DBM, zf=zf.tolist(), mrt=mrt.tolist() if mrt_legal else None,
                target=(0.98 * (np.maximum(zf, mrt) if mrt_legal else zf)).tolist())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('layout', type=int)
    print(json.dumps(reference(parser.parse_args().layout)), flush=True)
