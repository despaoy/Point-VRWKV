"""Score new predictions on the released paired or complete native PointDA roster."""
import argparse
import json
from pathlib import Path

import numpy as np

from verify import fingerprint


def score(predictions, data_root, point_fallback=False):
    manifest = json.loads(Path(__file__).with_name('full_split_reference.json').read_text())
    rates = []
    for domain, n in [('modelnet', 856), ('scannet', 1769), ('shapenet', 2492)]:
        labels = np.load(data_root / domain / 'test_label.npy').reshape(-1)
        if (labels.shape != (n,) or labels.dtype.kind not in 'iuf' or
                not np.isin(labels, np.arange(10)).all()):
            raise ValueError(f'{domain}: expected {n} native labels in [0, 9]')
        with np.load(predictions / f'{domain}.npz') as f:
            ids, pred = f['ids'], f['prediction']
            fingerprint(ids, pred)
            if (ids >= n).any():
                raise ValueError(f'{domain}: object ID outside native split')
            missing = np.ones(n, dtype=bool)
            missing[ids] = False
            if point_fallback:
                fallback = f['used_point_fallback']
                if missing.any() or fallback.dtype != np.bool_ or fallback.shape != ids.shape:
                    raise ValueError(f'{domain}: invalid full-split predictions')
                missing[ids] = fallback
            elif 'used_point_fallback' in f:
                raise ValueError('Use --point-fallback to score complete native outputs')
        if fingerprint(np.arange(n), missing.astype(int)) != manifest[domain]['used_point_fallback']:
            raise ValueError(f'{domain}: roster differs from the released split')
        correct = int((pred == labels[ids]).sum())
        rates.append(100 * correct / len(ids))
        print(f'{domain}: {correct}/{len(ids)}  OA {rates[-1]:.2f}%')
    print(f'Equal-domain mean OA {np.mean(rates):.2f}%')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions', type=Path)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--point-fallback', action='store_true')
    args = parser.parse_args()
    score(args.predictions, args.data_root, args.point_fallback)
