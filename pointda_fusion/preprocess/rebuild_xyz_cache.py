"""Rebuild the 496-D geometry cache from native points and an ordered RGB roster."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

SPLITS = [f"{d}_{s}" for d in ("modelnet", "scannet", "shapenet") for s in ("train", "test")]


def hist(a, bins, scale):
    indices = (a.reshape(len(a), -1) * bins / scale).long().clamp(0, bins - 1)
    counts = a.new_zeros(len(a), bins)
    counts.scatter_add_(1, indices, torch.ones_like(indices, dtype=a.dtype))
    return (counts / counts.sum(1, keepdim=True)).sqrt()


def describe(x):
    """Global distance, radial, PCA-axis and local neighborhood histograms."""
    x = x - x.mean(1, keepdim=True)
    covariance = x.transpose(1, 2) @ x / x.shape[1]
    _, axes = torch.linalg.eigh(covariance)
    x = x @ axes.flip(2)
    x = x / torch.linalg.norm(x, dim=2).square().mean(1).sqrt()[:, None, None].clamp_min(1e-7)
    dist = torch.cdist(x[:, :128], x)
    parts = [hist(dist, 40, 3.5), hist(x.norm(dim=2), 24, 2.5)]
    for axis in range(3):
        others = [j for j in range(3) if j != axis]
        parts.append(hist(x[:, :, axis].abs(), 24, 2.2))
        parts.append(hist(x[:, :, others].norm(dim=2), 24, 2.2))
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        cells = (x[:, :, [i, j]].abs() * 5).long().clamp(0, 7)
        parts.append(hist((cells[:, :, 0] * 8 + cells[:, :, 1]).float(), 64, 64))
    vals, idx = dist.topk(64, dim=-1, largest=False)
    neighbors = x[torch.arange(len(x), device=x.device)[:, None, None], idx]
    for k in (16, 64):
        u = neighbors[:, :, :k, :]
        u = u - u.mean(2, keepdim=True)
        ev = torch.linalg.eigvalsh(u.transpose(-1, -2) @ u).clamp_min(0)
        ev = ev / ev.sum(2, keepdim=True).clamp_min(1e-8)
        parts.extend([hist(ev[:, :, 0], 16, .34), hist(ev[:, :, 1], 16, .5),
                      hist(vals[:, :, k-1], 16, .9)])
    return torch.cat(parts, 1).cpu().numpy()


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def validate(raw, ids):
    if raw.ndim != 3 or raw.shape[1] < 1024 or raw.shape[2] < 3:
        raise ValueError("Expected [objects, >=1024 points, >=3 coordinates]")
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not len(ids)
            or len(np.unique(ids)) != len(ids) or ids.min() < 0 or ids.max() >= len(raw)):
        raise ValueError("The ordered roster must contain unique, in-range integer rows")


@torch.no_grad()
def extract(raw, ids, device):
    validate(raw, ids)
    rng = np.random.default_rng(1601)
    batches = []
    for start in range(0, len(ids), 64):
        q = raw[ids[start:start+64], :, :3]
        indices = rng.random(q.shape[:2]).argsort(1)[:, :1024]
        sampled = np.asarray(q[np.arange(len(q))[:, None], indices], dtype='f')
        if not np.isfinite(sampled).all():
            raise ValueError(f"Non-finite points at batch offset {start}")
        batches.append(describe(torch.from_numpy(sampled).to(device)))
    x = np.concatenate(batches)
    if x.shape != (len(ids), 496) or not np.isfinite(x).all():
        raise ValueError("Invalid geometry features")
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--points', required=True, type=Path)
    parser.add_argument('--roster', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--reference', type=Path, help='Optional JSON of expected array digests')
    args = parser.parse_args()
    roster = json.loads(args.roster.read_text(encoding='utf-8-sig'))
    if set(roster) != set(SPLITS):
        raise ValueError('Expected the six domain/split keys')
    ref = json.loads(args.reference.read_text(encoding='utf-8')) if args.reference else None
    torch.set_num_threads(2)
    if args.device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.18)
    args.output.mkdir(parents=True, exist_ok=False)
    records = {}
    for key in SPLITS:
        domain, split = key.split('_')
        raw = np.load(args.points / domain / f'{split}_pts.npy', mmap_mode='r')
        ids = np.asarray(roster[key])
        validate(raw, ids)
        ids = ids.astype(np.int64)
        x = extract(raw, ids, args.device)
        record = dict(n=len(ids), ids=digest(ids), x=digest(x))
        np.savez_compressed(args.output / f'{key}.npz', ids=ids, x=x)
        records[key] = record
        print(key, len(ids), record['x'], flush=True)
    (args.output / 'hashes.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    if ref is not None and ref != records:
        raise SystemExit('Array digests differ. Compare hashes.json to the reference.')


if __name__ == '__main__':
    main()
