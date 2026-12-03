"""Read-only nested-activation audit of the completed four-RU WS-E tables."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

STUDY = Path(__file__).resolve().parents[1] / 'gnn_compression'
sys.path.insert(0, str(STUDY / 'ws'))
import core_ws as ws
import zf2


@lru_cache(maxsize=16384)
def ru_wire_bytes(split, pattern, width):
    masks = [ws.ant_mask(1) if active else np.zeros(ws.M, bool) for active in pattern]
    state = ws.W.PatState50(masks, ws.B)
    cfg = ('bfp', width)
    if split == '7-2x':
        cfg = (cfg, ws.W72)
    qmap, wmap = ws.qw(split, cfg)
    size, frames = ws.E.Ledger(state, split, ws.E.P0).ru_bytes(0, qmap, wmap)
    return size + 20 * len(frames)


def wire_bytes(split, masks, width):
    return sum(ru_wire_bytes(split, pattern, width) for pattern in ws.ru_pats(masks))


def compare_width(table, split, low, high, target, delta):
    prefix = f'{split}|bfp{low}|'
    se = table[prefix + 'v']
    feasible = table[prefix + 'ok']
    fixed_se = float(se[np.arange(ws.NG), high - 1].sum() / ws.B)
    if not feasible[np.arange(ws.NG), high - 1].all() or fixed_se >= target - ws.TOL:
        return None

    options = []
    for g, base in enumerate(high):
        options.append([
            (int(candidate ^ base).bit_count(), float(se[g, candidate - 1]), int(candidate))
            for candidate in ws.SUBSETS
            if candidate & base == base and feasible[g, candidate - 1]
        ])
    added, low_masks = zf2.dp_min_cost(options, ws.B * (target * (1 + delta) - ws.TOL))
    if low_masks is None:
        return ('no_recovery', None)

    low_bytes = wire_bytes(split, low_masks, low)
    high_bytes = wire_bytes(split, high, 9)
    assert added > 0 and all((a & b) == a for a, b in zip(high, low_masks))
    return (
        'net_saving' if low_bytes < high_bytes else 'recovery_only',
        dict(added_ru_prg=added, fixed_se=fixed_se,
             recovered_se=float(se[np.arange(ws.NG), np.array(low_masks) - 1].sum() / ws.B),
             high_wire_bytes=high_bytes, low_wire_bytes=low_bytes,
             high_masks=high.tolist(), recovered_masks=low_masks),
    )


def replay(results, data, split, example):
    layout, noise = example['layout'], example['noise_dbm']
    width = example['low_width']
    views = ws.Views(ws.setup(layout, noise), data['mg'])
    cfg = ('bfp', width)
    if split == '7-2x':
        cfg = (cfg, ws.W72)
    with np.load(results / 'tables' / f'{layout}_{noise}.npz') as table:
        scales = table[f'{split}|bfp{width}|c']
    output = {}
    for arm, masks in [('fixed', example['high_masks']), ('nested', example['recovered_masks'])]:
        score = views.score_for(split, [ws.ant_mask(mask) for mask in masks])
        c = scales[np.arange(ws.NG), np.array(masks) - 1]
        output[arm] = ws.blind(score, split, cfg, c, example['target'])
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true', help='Verify the first historical candidate per split')
    args = parser.parse_args()
    results = STUDY / 'results' / 'ws_test_20261201'
    data = json.loads((results / 'rows.json').read_text())
    summary = defaultdict(Counter)
    examples = {}
    for row in data['rows']:
        if not row['ideal_feasible']:
            continue
        layout, noise, target = row['d'], row['noise'], row['T']
        with np.load(results / 'tables' / f'{layout}_{noise}.npz') as table:
            for split in ws.SPLITS:
                counts = summary[(split, noise)]
                counts['ideal_feasible'] += 1
                high = row['res'][split]['bfp9']
                if not high.get('blind', {}).get('attain_true') or not high['blind']['power_ok']:
                    continue
                counts['baseline_pass'] += 1
                events = set()
                for low in range(8, 2, -1):
                    comparison = compare_width(
                        table, split, low, np.array(high['sol']), target, data['delta'][split][f'bfp{low}'],
                    )
                    if comparison is None:
                        continue
                    outcome, example = comparison
                    counts[f'width_trials_{outcome}'] += 1
                    events.add(outcome)
                    if outcome == 'net_saving' and split not in examples:
                        examples[split] = dict(layout=layout, noise_dbm=noise, target=target, low_width=low, **example)
                for event in events:
                    counts[f'states_{event}'] += 1
    print(json.dumps({
        'summary': {f'{split}/{noise}': dict(count) for (split, noise), count in summary.items()},
        'first_candidate_examples': examples,
        'independent_replay': {s: replay(results, data, s, ex) for s, ex in examples.items()} if args.replay else {},
    }, indent=2))


if __name__ == '__main__':
    main()
