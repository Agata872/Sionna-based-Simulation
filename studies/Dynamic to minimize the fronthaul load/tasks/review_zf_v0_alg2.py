"""Independent Algorithm 2 ordering and SVD check for the frozen ZF GNN v0."""

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

from review_dfh_single_ru import env2, ideal_precoder, ideal_se

import numpy as np
import torch

TOPIC = Path(__file__).resolve().parents[1]
M1 = TOPIC / 'gnn_compression' / 'm1'
CHECKPOINTS = M1.parent / 'results' / 'm1_train_20261128'
sys.path.insert(0, str(M1))
import gnn10

SEEDS = (17, 37, 71)
NOISES = (-90, -70, -50)


def paper_order(channel):
    """Use each UE's next-strongest AP in every round, breaking ties by UE index."""
    received = np.abs(channel) ** 2
    per_ue = [sorted(range(channel.shape[1]), key=lambda ap: (-row[ap], ap)) for row in received]
    seen = set()
    order = []
    for level in zip(*per_ue, strict=True):
        ranking = sorted(enumerate(level), key=lambda candidate: (-received[candidate], candidate[0]))
        for _, ap in ranking:
            if ap not in seen:
                seen.add(ap)
                order.append(ap)
    return order


def load_models():
    torch.set_num_threads(1)
    models = {}
    for seed in SEEDS:
        checkpoint = torch.load(CHECKPOINTS / f'zf_gnn_s{seed}' / 'model.pt', map_location='cpu', weights_only=True)
        model = gnn10.BiGNN(checkpoint['d'], checkpoint['rounds'], checkpoint['mix']).eval()
        model.load_state_dict(checkpoint['state'], strict=True)
        models[f'gnn{seed}'] = model
    return models


def gnn_orders(model, channel, noise_mw):
    features = gnn10.features(channel, env2.P_MAX, np.full(channel.shape[0], noise_mw))
    tensors = [torch.from_numpy(value).unsqueeze(0) for value in features]
    with torch.inference_mode():
        logits = model(*tensors)[0].squeeze(0).numpy()
    probabilities = 1 / (1 + np.exp(-logits))
    keys = range(channel.shape[1])
    return (sorted(keys, key=lambda ap: (-probabilities[ap], ap)),
            sorted(keys, key=lambda ap: (-logits[ap], ap)))


def score_prefixes(channel, noise_mw, order):
    results = []
    for n in range(channel.shape[0], channel.shape[1] + 1):
        subchannel = channel[:, order[:n]]
        w, full_rank = ideal_precoder(subchannel)
        if not full_rank:
            results.append(None)
            continue
        peak = np.square(np.abs(w)).sum(axis=-1).max()
        assert peak <= env2.P_MAX + 1e-8
        results.append(float(ideal_se(subchannel, w, noise_mw)))
    return results


def audit(layouts, prbs):
    models = load_models()
    rows = []
    for layout in layouts:
        drop = env2.drop(layout, 64, 1, 4, 50, 0.0)
        for prb in prbs:
            h = drop['H'][prb]
            alg2_order = paper_order(h)
            assert sorted(alg2_order) == list(range(64))
            for noise in NOISES:
                noise_mw = env2.noise_mw(noise)
                orders = {'alg2': alg2_order}
                for key, model in models.items():
                    orders[key], orders[key + '_logits'] = gnn_orders(model, h, noise_mw)
                for method, order in orders.items():
                    sequence = score_prefixes(h, noise_mw, order)
                    valid = [i for i, value in enumerate(sequence) if value is not None]
                    best = max(valid, key=sequence.__getitem__)
                    rows.append(dict(layout=layout, prb=prb, noise=noise, method=method, order=order,
                                     se=sequence, best_N=best + 4, best_SE=sequence[best]))
    return rows


def renumbering_example():
    model = load_models()['gnn17']
    h = env2.drop(4400, 64, 1, 4, 50, 0.0)['H'][0]
    noise = env2.noise_mw(-90)
    reversal = np.arange(63, -1, -1)
    before = gnn_orders(model, h, noise)
    after = gnn_orders(model, h[:, reversal], noise)
    values = {}
    for label, corresponding, reversed_order in zip(('sigmoid', 'logit'), before, after, strict=True):
        recovered = reversal[reversed_order].tolist()
        values[label] = [dict(n=n, same_physical_set=set(corresponding[:n]) == set(recovered[:n]),
                              original=score_prefixes(h, noise, corresponding)[n - 4],
                              relabeled=score_prefixes(h, noise, recovered)[n - 4]) for n in (8, 35)]
    return dict(seed=17, layout=4400, prb=0, noise=-90, values=values)


def load_run(src):
    raw = {}
    for path in sorted((src / 'rows').glob('*.json.gz')):
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            state = json.load(stream)
        assert (state['M'], state['K'], state['U'], state['B']) == (64, 1, 4, 50)
        assert state['NS'] == list(range(4, 65))
        for noise in NOISES:
            prbs = state['noises'][str(noise)]['prbs']
            assert [p['b'] for p in prbs] == list(range(50))
            for record in prbs:
                assert all(sorted(order) == list(range(64)) for order in record['orders'].values())
                for method, series in record['se'].items():
                    assert len(series) == 61
                    peak = record['peak'][method]
                    assert all(p is None or abs(p - 1.0) < 1e-8 for p in peak)
                    assert sum(x is None for x in series) == record['n_rank_fail'][method]
                    order = record['orders'][method]
                    assert int(record['hex35'][method], 16) == sum(1 << x for x in order[:35])
                    ref_se = record['se']['alg2'][-1]
                    assert abs(series[-1] - ref_se) < 1e-8
                raw[state['d'], noise, record['b']] = record
    return raw


def compare_to_run(raw, samples):
    max_error = 0.0
    points = 0
    tested_orders = 0
    for row in samples:
        key = row['layout'], row['noise'], row['prb']
        if key not in raw:
            continue
        record = raw[key]
        method = row['method']
        if method.endswith('_logits'):
            method = 'gnnL' + method.removeprefix('gnn').removesuffix('_logits')
        assert record['orders'][method] == row['order'], (key, method)
        tested_orders += 1
        for value, expected in zip(record['se'][method], row['se'], strict=True):
            if expected is None:
                assert value is None
            else:
                error = abs(value - expected)
                assert error <= 1e-8 * max(1.0, abs(expected)), (key, method, value, expected)
                max_error = max(max_error, error)
            points += 1
        assert record['best'][method]['N'] == row['best_N'], (key, method)
    assert tested_orders > 0
    return dict(order_checks=tested_orders, point_checks=points, maximum_SE_absolute_error=max_error)


def summaries(raw):
    layouts = sorted({d for d, _, _ in raw})
    assert layouts == list(range(4410, 4422))
    assert len(raw) == len(layouts) * len(NOISES) * 50
    draws = np.random.default_rng(20261203).integers(len(layouts), size=(5000, len(layouts)))
    methods = ('alg2', *[f'gnn{seed}' for seed in SEEDS], *[f'gnnL{seed}' for seed in SEEDS])
    out = []
    for noise in NOISES:
        records = [[raw[d, noise, b] for b in range(50)] for d in layouts]
        fixed_SE = {m: np.asarray([[p['se'][m] for p in row] for row in records], dtype=float) for m in methods}
        best_SE = {m: np.asarray([[p['best'][m]['se'] for p in row] for row in records]) for m in methods}
        best_N = {m: np.asarray([[p['best'][m]['N'] for p in row] for row in records]) for m in methods}
        for n in ('best_prefix', *range(4, 65)):
            values = best_SE if n == 'best_prefix' else {m: v[:, :, n - 4] for m, v in fixed_SE.items()}
            rank_fail = {m: int(np.isnan(v).sum()) for m, v in values.items()}
            values = {m: np.nan_to_num(v, nan=0.0) for m, v in values.items()}
            seed_avg = np.stack([values[f'gnn{s}'] for s in SEEDS]).mean(axis=0)
            logit_avg = np.stack([values[f'gnnL{s}'] for s in SEEDS]).mean(axis=0)
            delta = (seed_avg - values['alg2']).mean(axis=1)
            ci = np.percentile(delta[draws].mean(axis=-1), [2.5, 97.5]).tolist()
            item = dict(noise=noise, n=n, mean_alg2=float(values['alg2'].mean()), mean_gnn=float(seed_avg.mean()),
                        mean_logit=float(logit_avg.mean()), delta=float(delta.mean()), ci=ci,
                        delta_by_seed={s: float((values[f'gnn{s}'] - values['alg2']).mean()) for s in SEEDS},
                        rank_fail=rank_fail)
            if n == 'best_prefix':
                item['alg2_selected_mean_N'] = float(best_N['alg2'].mean())
                item['gnn_selected_mean_N'] = float(np.mean([best_N[f'gnn{s}'].mean() for s in SEEDS]))
            out.append(item)
    return out


def compare_summary(src, paired):
    expected = {(r['noise'], r['n']): r for r in paired}
    lines = {'alg2': 'mean_alg2', 'gnn': 'mean_gnn', 'gnnL': 'mean_logit', 'gnn-alg2': 'delta'}
    with (src / 'pairs.csv').open(newline='') as stream:
        published = [r for r in csv.DictReader(stream) if (r['a'], r['b']) == ('gnn', 'alg2')]
    assert len(published) == 3 * 61
    error = 0.0
    for row in published:
        x = expected[int(row['noise']), int(row['N'])]
        err = np.abs(np.asarray([float(row[k]) for k in ('diff', 'lo', 'hi')]) - np.asarray([x['delta'], *x['ci']]))
        error = max(error, float(err.max()))
    fig = json.loads((src / 'figcheck.json').read_text())
    assert fig['n_bad'] == 0
    points = 0
    for entry in fig['series']:
        if entry['line'] not in lines:
            continue
        values = [expected[entry['noise'], n][lines[entry['line']]] for n in range(4, 65)]
        error = max(error, float(np.max(np.abs(np.asarray(entry['ys']) - values))))
        points += len(values)
    assert error <= 1e-8
    return dict(paired_ci_checks=len(published), figure_point_checks=points, maximum_absolute_error=error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layouts', type=int, nargs='+', default=(4400, 4410, 4421))
    parser.add_argument('--prbs', type=int, nargs='+', default=(0, 1, 7, 24, 49))
    parser.add_argument('--results', type=Path)
    parser.add_argument('--summary', type=Path)
    args = parser.parse_args()
    samples = audit(args.layouts, args.prbs)
    output = {'N': list(range(4, 65)), 'renumbering_example': renumbering_example()}
    if args.results is None:
        output['rows'] = samples
    else:
        raw = load_run(args.results)
        output.update(sample_checks=compare_to_run(raw, samples), paired=summaries(raw))
        if args.summary:
            output['summary_checks'] = compare_summary(args.summary, output['paired'])
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
