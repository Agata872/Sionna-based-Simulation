"""Rebuild the P64 reported means and audit antenna-count and width differences."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from itertools import pairwise, product
from pathlib import Path

import numpy as np

NS = (4, 8, 16, 24, 32, 48, 64)
NOISES = (-90, -70, -50)
SPLITS = ('7-1', '7-2x')
FORMATS = tuple(f'{codec}{w}' for codec in ('bfp', 'bs', 'mu') for w in range(9, 2, -1))
TOL = 1e-8


def load_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open(newline='') as stream:
        yield from csv.DictReader(stream)


def close(x, y):
    assert math.isclose(x, y, rel_tol=0.0, abs_tol=TOL), (x, y)


def read_raw(raw_dir):
    raw = {}
    ideal = {}
    deltas = []
    for path in sorted((raw_dir / 'chains').glob('*.json')):
        chain = load_json(path)
        d = chain['d']
        assert (chain['M'], chain['K'], chain['U'], chain['B']) == (64, 1, 4, 50)
        for noise in NOISES:
            state = chain['noises'][str(noise)]
            prbs = state['prbs']
            assert [r['b'] for r in prbs] == list(range(50))
            matrices = {}
            for n in NS:
                values = np.asarray([prb['vals'][str(n)] for prb in prbs])
                close(state['ideal_se'][str(n)], float(values.mean()))
                ideal[d, noise, n] = values
                masks = [int(p['masks'][str(n)], 16) for p in prbs]
                assert masks == [int(x, 16) for x in state['masks'][str(n)]]
                assert all(x.bit_count() == n for x in masks)
                matrices[n] = masks
            assert all(x == (1 << 64) - 1 for x in matrices[64])
            for small, big in pairwise(NS):
                assert all((a & b) == a for a, b in zip(matrices[small], matrices[big]))
            deltas.extend((ideal[d, noise, 64] - ideal[d, noise, 48]).tolist())
    for path in sorted((raw_dir / 'rows').glob('*.json')):
        row = load_json(path)
        d, noise, split = (row[k] for k in ('d', 'noise', 'split'))
        assert (row['dims']['M'], row['dims']['K'], row['dims']['U'], row['B']) == (64, 1, 4, 50)
        for point in row['points']:
            n = point['N']
            key = d, noise, split, point['fmt'], n
            assert key not in raw and point['split'] == split
            assert len(point['prb']['se']) == len(point['prb']['p_ind']) == 50
            assert np.isfinite(point['prb']['se']).all()
            assert point['ant_prb'] == 50 * n and point['wire'] == sum(point['ru_wire'])
            close(point['se'], math.fsum(point['prb']['se']) / 50)
            close(point['indep_pmax'], max(point['prb']['p_ind']))
            assert point['frozen_ok'] == all(point['prb']['frozen_ok'])
            assert point['indep_ok'] == (point['indep_pmax'] <= 1 + 1e-6)
            assert (point['status'] == 'ok') == (point['frozen_ok'] and point['indep_ok'])
            close(row['ideal_se'][str(n)], float(ideal[d, noise, n].mean()))
            if 'ser' in point:
                assert point['ser']['ok'] and point['ser']['fast_equal']
            raw[key] = point
    return raw, ideal, np.asarray(deltas)


def bootstrap(values, draws):
    return [float(x) for x in np.percentile(values[draws].mean(axis=-1), [2.5, 97.5])]


def audit_curves(raw, ideal, summary, layouts, draws):
    points = {}
    for row in read_csv(summary / 'points.csv'):
        noise, split, fmt, n = int(row['noise']), row['split'], row['fmt'], int(row['N'])
        key = noise, split, fmt, n
        assert key not in points
        group = [raw[d, *key] for d in layouts]
        values = np.asarray([p['se'] for p in group])
        close(float(row['mean']), float(values.mean()))
        for field, interval in zip(('lo', 'hi'), bootstrap(values, draws)):
            close(float(row[field]), interval)
        assert int(row['n_not_ok']) == sum(p['status'] != 'ok' for p in group)
        assert row['complete'] == 'True' and int(row['n_layouts']) == len(layouts)
        close(float(row['ideal_mean']), float(np.mean([ideal[d, noise, n].mean() for d in layouts])))
        points[key] = values
    assert len(points) == len(raw) / len(layouts)
    changes = Counter()
    status_ok_changes = Counter()
    for (noise, split, fmt, n), x in points.items():
        if n == NS[-1]:
            continue
        n_next = NS[NS.index(n) + 1]
        key = noise, split, fmt, n_next
        delta = float((points[key] - x).mean())
        if delta < -TOL:
            changes[n, n_next] += 1
            if all(raw[d, noise, split, fmt, k]['status'] == 'ok' for d, k in product(layouts, (n, n_next))):
                status_ok_changes[n, n_next] += 1
    fig = load_json(summary / 'figcheck.json')
    for line in fig['lines']:
        fam, cat = line['fig'].split('_')
        split = {'catA': '7-1', 'catB': '7-2x'}[cat]
        noise = line['noise']
        assert line['xs'] == list(NS)
        for n, y in zip(line['xs'], line['ys'], strict=True):
            if line['line'] == 'ideal':
                expected = np.mean([ideal[d, noise, n].mean() for d in layouts])
            else:
                fmt = 'mod' if fam == 'mod' else fam + line['line'].split()[0]
                expected = points[noise, split, fmt, n].mean()
            close(y, float(expected))
    return points, changes, status_ok_changes, fig['n_points']


def audit_compensation(raw, points, summary, layouts, draws):
    replay = load_json(summary.parent / 'p64_replay_20261203' / 'replay.json')
    assert replay['all_ok']
    checked = {(r['d'], r['noise'], r['split'], r['fmt'], r['N']) for r in replay['items']
               if r['ser']['ok'] and r['ser']['fast_equal'] and r['ok']}
    checked |= {key for key, point in raw.items() if 'ser' in point}
    totals = Counter()
    by_noise = Counter()
    example = None
    for row in read_csv(summary / 'compensation.csv'):
        base = int(row['d']), int(row['noise']), row['split']
        fam, width, n9 = row['codec'], int(row['w']), int(row['N9'])
        b = raw[*base, fam + '9', n9]
        same = raw[*base, fam + str(width), n9]
        found = next((n for n in NS if n > n9 and b['status'] == 'ok'
                      and (a := raw[*base, fam + str(width), n])['status'] == 'ok'
                      and a['se'] >= b['se'] and a['wire'] < b['wire']), None)
        assert found == (int(row['N_comp']) if row['N_comp'] else None)
        if found is None:
            continue
        totals['matches'] += 1
        by_noise[base[1]] += 1
        both = (*base, fam + '9', n9) in checked and (*base, fam + str(width), found) in checked
        totals['serialized_matches'] += int(both)
        strict = same['se'] < b['se'] - TOL and same['status'] == 'ok'
        totals['strict_matches'] += int(strict)
        totals['serialized_strict_matches'] += int(strict and both)
        if strict and both:
            a = raw[*base, fam + str(width), found]
            gain = (b['wire'] - a['wire']) / b['wire']
            if example is None or gain > example['saving']:
                example = dict(layout=base[0], noise=base[1], split=base[2], codec=fam, width=width,
                               base_N=n9, augmented_N=found, base_SE=b['se'], fixed_SE=same['se'],
                               augmented_SE=a['se'], base_wire=b['wire'], augmented_wire=a['wire'], saving=gain)
    pairs = []
    for noise, split, codec, width in product(NOISES, SPLITS, ('bfp', 'bs', 'mu'), range(3, 9)):
        keys = [(noise, split, codec + str(w), n) for w, n in [(9, 16), (width, 16), (width, 32)]]
        fixed, augmented = (points[k] - points[keys[0]] for k in keys[1:])
        interval_fixed = bootstrap(fixed, draws)
        interval_augmented = bootstrap(augmented, draws)
        passed = all(raw[d, *key]['status'] == 'ok' for d, key in product(layouts, keys))
        pairs.append(dict(noise=noise, split=split, codec=codec, width=width, status_ok=passed,
                          fixed_delta=float(fixed.mean()), fixed_ci=interval_fixed,
                          augmented_delta=float(augmented.mean()), augmented_ci=interval_augmented,
                          compensation=passed and interval_fixed[1] < 0 <= interval_augmented[0]))
    return dict(totals=dict(totals), matches_by_noise=dict(by_noise), example=example, paired_comparisons=pairs)


def plot_delta(path, stats):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.4, 3.5), layout='constrained')
    ax.axvline(0, color='#7E8890', lw=1, ls='--')
    for j, row in enumerate(stats):
        values = row['by_layout']
        mean = row['mean']
        lo, hi = row['ci']
        ax.scatter(values, j + np.linspace(-0.15, 0.15, len(values)), color='#A8BBC8', s=17)
        ax.errorbar(mean, j, xerr=[[mean - lo], [hi - mean]], fmt='D', ms=6, lw=2, capsize=4,
                    color='#155485', zorder=3)
    ax.set_title('Do 64 active O-RUs outperform 48?', loc='left', fontsize=15, pad=12)
    ax.set_yticks(range(3), [f"{r['noise']} dBm" for r in stats])
    ax.set_ylim(2.6, -0.6)
    ax.set_xlabel('Paired change in sum SE, 64 minus 48 (bit/s/Hz)')
    ax.grid(axis='x', color='#E7EAED', zorder=0)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(axis='y', length=0)
    fig.supxlabel('Cat B, 64QAM modulation compression. Dots: layouts. Diamonds: mean and 95% paired bootstrap CI.',
                  fontsize=8, color='#455663')
    for suffix in ('.png', '.pdf'):
        fig.savefig(path.with_suffix(suffix), dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('summary', type=Path)
    parser.add_argument('output', type=Path)
    a = parser.parse_args()
    raw, ideal, ideal_prb_delta = read_raw(a.raw)
    layouts = tuple(range(4410, 4422))
    assert set(raw) == {(d, noise, split, fmt, n)
                        for d, noise in product(layouts, NOISES) for split in SPLITS
                        for fmt in FORMATS + (('mod',) if split == '7-2x' else ()) for n in NS}
    draws = np.random.default_rng(20261203).integers(len(layouts), size=(5000, len(layouts)))
    points, declines, feasible_declines, nfig = audit_curves(raw, ideal, a.summary, layouts, draws)
    stats = []
    for noise in NOISES:
        delta = points[noise, '7-2x', 'mod', 64] - points[noise, '7-2x', 'mod', 48]
        assert all(raw[d, noise, '7-2x', 'mod', n]['status'] == 'ok' for d, n in product(layouts, (48, 64)))
        stats.append(dict(noise=noise, mean=float(delta.mean()), ci=bootstrap(delta, draws), by_layout=delta.tolist(),
                          se48=float(points[noise, '7-2x', 'mod', 48].mean()),
                          se64=float(points[noise, '7-2x', 'mod', 64].mean())))
    output = dict(layout_points=len(raw), raw_prbs=50 * len(raw), plots_points=nfig, estimates=len(points),
                  statuses=dict(Counter(p['status'] for p in raw.values())),
                  mean_declines={f'{a}-{b}': n for (a, b), n in declines.items()},
                  feasible_mean_declines={f'{a}-{b}': n for (a, b), n in feasible_declines.items()},
                  mod_64_minus_48=stats,
                  ideal_layout_64_minus_48=[dict(layout=d, noise=noise,
                                                 change=float((ideal[d, noise, 64] - ideal[d, noise, 48]).mean()))
                                            for d, noise in product(layouts, NOISES)],
                  ideal_prb_64_minus_48=dict(n=len(ideal_prb_delta), lower=int((ideal_prb_delta < -TOL).sum()),
                                            higher=int((ideal_prb_delta > TOL).sum())),
                  compensation=audit_compensation(raw, points, a.summary, layouts, draws))
    a.output.parent.mkdir(exist_ok=True, parents=True)
    a.output.write_text(json.dumps(output, indent=2) + '\n')
    plot_delta(a.output.parent / 'p64_64_vs_48', stats)


if __name__ == '__main__':
    main()
