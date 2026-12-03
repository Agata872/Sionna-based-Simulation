"""Independent, deterministic audit of selected single-RU sweep points."""

import argparse
import json
import os
import sys
from pathlib import Path

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src' / 'dfh_tradeoff'))
import common_dfh  # Sets the existing channel and codec import paths.
import cand3
import codec3
import env2
import ledger3


def ideal_precoder(channel):
    """Use singular vectors of the channel directly, avoiding Gram inversion."""
    left, singular, right_h = np.linalg.svd(channel, full_matrices=False)
    valid = singular[..., -1] > 1e-6 * singular[..., 0]
    denominator = np.where(valid[..., None], singular, 1.0)
    right = right_h.conj().swapaxes(-2, -1)
    raw = (right / denominator[..., None, :]) @ left.conj().swapaxes(-2, -1)
    peak = np.square(np.abs(raw)).sum(axis=-1).max(axis=-1)
    return raw * np.sqrt(env2.P_MAX / peak)[..., None, None], valid


def ideal_se(channel, precoder, noise_mw):
    gain = np.square(np.abs(channel @ precoder))
    signal = np.diagonal(gain, axis1=-2, axis2=-1).copy()
    indices = np.arange(gain.shape[-1])
    gain[..., indices, indices] = 0.0
    return np.log2(1 + signal / (gain.sum(axis=-1) + noise_mw)).sum(axis=-1)


def nested_svd(channel, noise_mw):
    active = np.arange(channel.shape[1])
    n_ues = channel.shape[0]
    chain = {len(active): active}
    for count in range(len(active), n_ues, -1):
        # Removing the highest index first enumerates retained masks in ascending order.
        candidates = np.stack([np.delete(active, i) for i in range(count - 1, -1, -1)])
        subchannels = channel[:, candidates].transpose(1, 0, 2)
        precoders, valid = ideal_precoder(subchannels)
        assert valid.any()
        values = np.where(valid, ideal_se(subchannels, precoders, noise_mw), -np.inf)
        active = candidates[np.argmax(values)]
        chain[count - 1] = active
    return chain


def sample(d, noise, prb, kind, i=0):
    template = ledger3.SlotTemplate()
    codes = {'chk': 2, 'ind': 194}
    rng = np.random.default_rng([codes[kind], d, abs(noise), i])
    symbols, width, unit, *_ = codec3.layer_grid(rng, 4, 50, template, 6)
    allocation = slice(12 * prb, 12 * (prb + 1))
    return symbols[:, :, allocation], width[:, :, allocation], unit[:, :, allocation]


def layer_replay(q, grid):
    symbols, width, unit = grid
    code = cand3.ucodec(q, 1.0)
    if q[0] == 'mod':
        return np.stack([code.roundtrip(x, bits, power, bits.max(axis=-1, keepdims=True).clip(min=1))['x_hat']
                         for x, bits, power in zip(symbols, width, unit)])
    return code.roundtrip(symbols.reshape(-1, 12), 12)['x_hat'].reshape(symbols.shape)


def reconstruct(split, q, precoder, grid):
    symbols = grid[0]
    ideal = np.einsum('mu,usr->msr', precoder, symbols)
    if split == '7-1':
        code = cand3.ucodec(q, env2.P_MAX)
        reconstructed = code.roundtrip(ideal.reshape(-1, 12), 12)['x_hat'].reshape(ideal.shape)
        return reconstructed, ideal, None, None
    layers = layer_replay(q, grid)
    unit = np.sqrt(env2.P_MAX)
    weights = cand3.wcodec(('fx', 16)).roundtrip((precoder / unit).reshape(-1, 1), 1)
    w_hat = unit * weights['x_hat'].reshape(precoder.shape)
    return np.einsum('mu,usr->msr', w_hat, layers), ideal, w_hat, layers


def waveform_se(channel, transmitted, symbols, noise_mw):
    received = channel @ transmitted
    gain = np.linalg.lstsq(symbols.T, received.T, rcond=None)[0].T
    residual = received - gain @ symbols
    distortion = np.square(np.abs(residual)).sum(axis=1) / (symbols.shape[1] - symbols.shape[0])
    signal = np.square(np.abs(gain.diagonal()))
    interference = np.square(np.abs(gain - np.diag(gain.diagonal()))).sum(axis=1)
    return float(np.log2(1 + signal / (interference + distortion + noise_mw)).sum())


def audit_point(a, channel, precoder):
    noise_mw = env2.noise_mw(a.noise)
    q = a.codec, a.width
    template = ledger3.SlotTemplate()
    data = [j for j in template.pdsch if j not in template.dmrs]
    precoder = a.scale * precoder
    grid = sample(a.layout, a.noise, a.prb, 'chk')
    x_hat, *_ = reconstruct(a.split, q, precoder, grid)
    tx = x_hat[:, data, :].reshape(x_hat.shape[0], -1)
    symbols = grid[0][:, data, :].reshape(channel.shape[0], -1)
    result = {'se': waveform_se(channel, tx, symbols, noise_mw)}
    if not a.power:
        return result
    num = np.zeros(precoder.shape[0])
    den = np.zeros_like(num)
    delta = np.zeros((channel.shape[0], channel.shape[0]), complex)
    for i in range(128):
        grid = sample(a.layout, a.noise, a.prb, 'ind', i)
        x_hat, ideal, w_hat, layers = reconstruct(a.split, q, precoder, grid)
        if a.split == '7-1':
            num += np.square(np.abs(x_hat[:, data])).sum(axis=(1, 2))
            den += np.square(np.abs(ideal[:, data])).sum(axis=(1, 2))
        else:
            sh = layers[:, data].reshape(channel.shape[0], -1)
            s = grid[0][:, data].reshape(sh.shape)
            delta += (sh @ sh.conj().T - s @ s.conj().T) / sh.shape[1]
    if a.split == '7-1':
        ratio = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        power = ratio * np.square(np.abs(precoder)).sum(axis=1)
    else:
        power = (w_hat @ (np.eye(channel.shape[0]) + delta / 128) @ w_hat.conj().T).diagonal().real
    result['independent_power_max'] = float(power.max() / env2.P_MAX)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('layout', type=int)
    parser.add_argument('noise', type=int)
    parser.add_argument('prb', type=int)
    parser.add_argument('--n', type=int, default=64)
    parser.add_argument('--split', choices=('7-1', '7-2x'), default='7-1')
    parser.add_argument('--codec', choices=('bfp', 'bs', 'mu', 'mod'), default='bfp')
    parser.add_argument('--width', type=int, default=9)
    parser.add_argument('--scale', type=float)
    parser.add_argument('--power', action='store_true')
    a = parser.parse_args()
    matrix = env2.drop(a.layout, 64, 1, 4, 50, 0)['H'][a.prb]
    noise_mw = env2.noise_mw(a.noise)
    chain = nested_svd(matrix, noise_mw)
    out = {'layout': a.layout, 'noise': a.noise, 'prb': a.prb, 'chain': {}}
    for n in (4, 8, 16, 24, 32, 48, 64):
        subset = chain[n]
        subchannel = matrix[:, subset]
        weights, valid = ideal_precoder(subchannel)
        assert valid
        out['chain'][n] = {'mask': f'{sum(1 << int(j) for j in subset):016x}',
                           'ideal_se': float(ideal_se(subchannel, weights, noise_mw))}
    if a.scale is not None:
        subchannel = matrix[:, chain[a.n]]
        precoder, valid = ideal_precoder(subchannel)
        assert valid
        out['point'] = dict(n=a.n, split=a.split, codec=a.codec, width=a.width, scale=a.scale,
                            **audit_point(a, subchannel, precoder))
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
