"""Audit the complete RU grid, independent checks, and plotted means from raw rows."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

NOISES = (-90, -70, -50)
SPLITS = ('7-1', '7-2x')
FAMILIES = ('bfp', 'bs', 'mu')
TOL = 1e-9


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify_chain(chain, groups):
    assert len(chain) == 17
    assert chain[0] == [0] * groups
    for n, masks in enumerate(chain[1:], 1):
        assert len(masks) == groups
        for before, after in zip(chain[n - 1], masks):
            assert 0 < after < (1 << 16)
            assert after.bit_count() == n and before & after == before


def audit_row(row, reference):
    assert (row['M'], row['N'], row['B'], row['G']) == (64, 16, 50, 25)
    assert row['T'] == reference['T'] and row['chain'] == reference['chain']
    verify_chain(row['chain'], row['G'])
    expected_formats = {f"{row['fam']}{w}" for w in range(3, 10)}
    if row['fam'] == 'bfp' and row['split'] == '7-2x':
        expected_formats.add('mod')
    assert set(row['scan']) == expected_formats
    for fmt, scan in row['scan'].items():
        pts = scan['pts']
        assert scan['fmt'] == fmt and [p['n'] for p in pts] == list(range(1, 17))
        for p in pts:
            assert p['wire'] == p['frame'] + 20 * p['frames'] and p['ru_prg'] == p['n'] * row['G']
            assert math.isclose(sum(p['v']) / row['B'], p['se'], rel_tol=1e-12)
            assert p['feasible'] == (p['ok_power'] and p['se'] >= scan['target'] - TOL)
        feasible = [p['n'] for p in pts if p['feasible']]
        assert feasible == scan['feasible_ns']
        if not feasible:
            assert scan['n_sel'] is None and scan['status'] == 'no_candidate'
            continue
        n = feasible[0]
        chk = scan['check']
        assert n == scan['n_sel'] and chk['power_n'] == 128
        assert chk['attain_true'] == (chk['se_true'] >= row['T'] - TOL)
        assert chk['power_ok'] == (chk['power_max_ratio'] <= 1 + 1e-6)
        assert chk['ser']['total']['wire'] == pts[n - 1]['wire'] == scan['wire_sel']
        passed = chk['attain_true'] and chk['power_ok'] and chk['ser']['ok']
        assert scan['status'] == ('pass_verified' if passed else 'recheck_fail')

    for w in row['witness']['items']:
        if not w.get('verified'):
            continue
        base, low, aug = [w['arms'][a] for a in ('base', 'fixed_low', 'augment')]
        assert base['attain_true'] and not low['attain_true'] and aug['attain_true']
        assert w['n_w'] > w['n9'] and w['wire_w'] < w['wire9']
        assert all(x['power_ok'] and x['power_n'] == 128 and x['ser']['ok'] for x in (base, low, aug))
        assert aug['ser']['total']['wire'] == w['wire_w'] and base['ser']['total']['wire'] == w['wire9']


def audit_pairs(path, scans, layouts):
    n_cells = 0
    keys = set()
    with path.open(newline='', encoding='utf-8') as file:
        for row in csv.DictReader(file):
            noise, fmt = int(row['noise']), row['fmt']
            key = (noise, fmt)
            assert key not in keys
            keys.add(key)
            a, b = [
                {d: scans[(d, noise, s, fmt)]['n_sel'] for d in layouts
                 if (d, noise, s, fmt) in scans and scans[(d, noise, s, fmt)]['status'] == 'pass_verified'}
                for s in SPLITS
            ]
            pair = sorted(a.keys() & b.keys())
            assert int(row['N']) == len(layouts) and int(row['common']) == len(pair)
            assert [int(row['pass_A']), int(row['pass_B'])] == [len(a), len(b)]
            assert json.loads(row['common_layouts']) == pair
            for cut, values in [('A', a), ('B', b)]:
                paired_mean = row[f'mean_n_{cut}']
                own_mean = row[f'mean_n_{cut}_own']
                assert (float(paired_mean) if paired_mean else None) == (mean(values[d] for d in pair) if pair else None)
                assert (float(own_mean) if own_mean else None) == (mean(values.values()) if values else None)
            if pair:
                assert float(row['diff_AminusB']) == mean(a[d] - b[d] for d in pair)
            n_cells += 1
    assert n_cells == 66
    return n_cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('pairs', type=Path)
    parser.add_argument('start', type=int)
    parser.add_argument('stop', type=int, help='Last layout ID, inclusive')
    args = parser.parse_args()
    layouts = list(range(args.start, args.stop + 1))
    expected_rows = {(d, n, s, f) for d in layouts for n in NOISES for s in SPLITS for f in FAMILIES}
    d05 = {d: load_json(args.raw / 'd05' / f'{d}.json') for d in layouts}
    assert all(r['n_subsets'] == 65535 for r in d05.values())
    scans, seen = {}, set()
    n_witnesses, statuses = Counter(), Counter()
    for path in sorted((args.raw / 'rows').glob('*.json')):
        r = load_json(path)
        prefix = (r['d'], r['noise'], r['split'])
        key = (*prefix, r['fam'])
        assert key in expected_rows and key not in seen
        seen.add(key)
        audit_row(r, d05[r['d']]['noises'][str(r['noise'])])
        for fmt, scan in r['scan'].items():
            scans[(*prefix, fmt)] = scan
            statuses[scan['status']] += 1
        n_witnesses[f"{r['split']}|{r['fam']}"] += sum(bool(w.get('verified')) for w in r['witness']['items'])
    assert seen == expected_rows, sorted(expected_rows - seen)
    paired_cells = audit_pairs(args.pairs, scans, layouts)
    print(json.dumps(dict(rows=len(seen), format_states=len(scans), scan_points=16 * len(scans), statuses=statuses,
                          paired_cells=paired_cells, witnesses=n_witnesses), indent=2))


if __name__ == '__main__':
    main()
