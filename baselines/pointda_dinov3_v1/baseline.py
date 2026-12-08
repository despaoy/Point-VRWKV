"""PointDA-10 DINOv3 RGB v1. Run with Python 3.10+ and NumPy."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

DOMAINS = ("modelnet", "scannet", "shapenet")
VERSION = "pointda-dinov3-rgb12-v1"


def v1_rows(domain, split, rows):
    """Reproduce historical cache membership before extraction, independent of labels."""
    if (domain, split) == ("shapenet", "test"):
        return [row for row in rows if int(row["point_row"]) != 667]
    return rows


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def standard(x):
    return (x - x.mean(1, keepdims=True)) / np.maximum(x.std(1, keepdims=True), 1e-7)


def digest(x):
    return hashlib.sha256(np.asarray(x, dtype="<i8").tobytes()).hexdigest()


def read(cache, data, domain, split):
    ids, features, areas = [], [], []
    for path in sorted(cache.glob(f"{domain}_{split}_*.npz")):
        with np.load(path, allow_pickle=False) as f:
            r = f["rows"].reshape(-1)
            x = f["cls"] if "cls" in f else f["features"][:, :, 2]
            w = f["area"]
            if x.shape != (len(r), 12, 1024) or w.shape != x.shape[:2]:
                raise ValueError(f"Bad view dimensions in {path.name}")
            if not (np.isfinite(x).all() and np.isfinite(w).all() and (w > 0).all()):
                raise ValueError(f"Invalid features or foreground areas in {path.name}")
            if r.dtype.kind not in "iu":
                raise ValueError("Object IDs must be integers")
            ids.append(r)
            features.append(unit(x.astype("f")))
            areas.append(w.astype("f"))
    if not ids:
        raise FileNotFoundError(f"No {domain} {split} cache")
    r = np.concatenate(ids)
    if len(np.unique(r)) != len(r) or r.min() < 0:
        raise ValueError("Duplicate or negative row ID")
    x, w = np.concatenate(features), np.concatenate(areas)
    pooled = unit((x * w[:, :, None]).sum(1))
    if split == "test":
        return pooled, r, x
    y = np.load(data / domain / "train_label.npy").reshape(-1)[r].astype(int)
    if not np.array_equal(np.unique(y), np.arange(10)):
        raise ValueError("Require all ten classes per training source")
    return pooled, r, y


def fit(sources):
    x = np.concatenate([s[0] for s in sources]).astype(float)
    y = np.concatenate([s[2] for s in sources])
    domain = np.repeat(np.arange(len(sources)), [len(s[1]) for s in sources])
    t = np.eye(10)[y]
    heads = []
    for group, penalty in [(np.zeros(len(y), int), 1.), (domain * 10 + y, 10.)]:
        w = 1 / np.bincount(group)[group]
        w /= w.mean()
        mu, prior = w @ x / len(x), w @ t / len(x)
        a = x - mu
        cov = a.T @ (a * w[:, None])
        rhs = a.T @ ((t - prior) * w[:, None])
        W = np.linalg.solve(cov + penalty * np.eye(x.shape[1]), rhs)
        heads.append((W, prior - mu @ W))
    return heads


def scores(heads, x, views):
    (W, b), (B, c) = heads
    pool = x @ W + b
    view = views @ W + b
    a = np.exp((view - view.max(1, keepdims=True)) / .15)
    att = .5 * (pool + (view * (a / a.sum(1, keepdims=True))).sum(1))
    return (standard(pool) + standard(att) + standard(x @ B + c)) / 3


def run(cache, data, output=None):
    report = {"version": VERSION, "tasks": {}}
    if output is not None:
        output.mkdir(parents=True, exist_ok=False)
    for d in DOMAINS:
        src = [k for k in DOMAINS if k != d]
        train = [read(cache, data, k, "train") for k in src]
        heads = fit(train)
        x, ids, views = read(cache, data, d, "test")
        idx = ids.argsort()
        ids = ids[idx]
        pred = scores(heads, x, views).argmax(1)[idx]
        # Only access held-out labels after all predictions for this task are fixed.
        labels = np.load(data / d / "test_label.npy").reshape(-1)
        y = labels[ids]
        hit = pred == y
        task = {"train_counts": {k: len(t[1]) for k, t in zip(src, train)},
                "source_ids_sha256": {k: digest(t[1]) for k, t in zip(src, train)},
                "total": len(labels), "covered": len(y), "missing": len(labels) - len(y),
                "correct": int(hit.sum()), "oa": round(float(100 * hit.mean()), 6),
                "macc": round(float(100 * np.mean([hit[y == c].mean() for c in range(10)])), 6),
                "ids_sha256": digest(ids), "predictions_sha256": digest(pred)}
        report["tasks"][d] = task
        if output is not None:
            with open(output / (d + ".csv"), "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["row", "prediction", "label"])
                writer.writerows(zip(ids, pred, y))
        del x, views, train
    report["mean_oa"] = round(float(np.mean([t["oa"] for t in report["tasks"].values()])), 6)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ["cache", "data", "out"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    result = run(args.cache, args.data, args.out)
    payload = json.dumps(result, indent=2, sort_keys=True)
    (args.out / "report.json").write_text(payload + "\n", encoding="utf-8")
    print(payload)
    if args.verify and result != json.loads(args.verify.read_text(encoding="utf-8")):
        raise SystemExit("Reference mismatch. Inspect coverage, IDs, metrics and predictions.")
