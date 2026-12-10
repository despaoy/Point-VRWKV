"""Export one fixed PointDA epoch from the release trainer for fusion inference."""
import argparse
import json
from pathlib import Path

import numpy as np


def export(run, point_root, epoch):
    import yaml
    cfg = yaml.safe_load((run / 'cfg.yaml').read_text())
    domain = cfg['target']
    sizes = {'modelnet': 856, 'scannet': 1769, 'shapenet': 2492}
    if cfg['benchmark'] != 'pointda' or domain not in sizes or epoch < 1:
        raise ValueError('Expected a PointDA run and a positive integer epoch')
    records = [json.loads(s) for s in (run / 'target.jsonl').read_text().splitlines() if s.strip()]
    steps = {r['step'] for r in records if r['epoch'] == epoch}
    if len(steps) != 1:
        raise ValueError(f'Expected one evaluation step at epoch {epoch}, found {steps}')
    step, = steps
    with np.load(run / f'predictions_{step}.npz') as archive:
        logits, ids = archive['logits'], archive['indices']
    n = sizes[domain]
    if (ids.dtype.kind not in 'iu' or ids.shape != (n,) or
            not np.array_equal(np.sort(ids), np.arange(n)) or
            logits.shape != (n, 10) or not np.isfinite(logits).all()):
        raise ValueError(f'Invalid native object IDs or logits for {domain}')
    dest = point_root / domain / 'target' / f'e{epoch:02d}.npz'
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('xb') as stream:
        np.savez_compressed(stream, indices=ids, logits=logits)
    print(f'{domain}: epoch {epoch}, step {step}, {n} objects -> {dest}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--point-root', type=Path, required=True)
    parser.add_argument('--epoch', type=int, default=26)
    args = parser.parse_args()
    export(args.run, args.point_root, args.epoch)
