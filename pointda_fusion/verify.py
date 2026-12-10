"""Verify object order and every predicted label against the frozen run."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def fingerprint(ids, labels):
    if ids.dtype.kind not in "iu" or labels.dtype.kind not in "iu":
        raise ValueError("IDs and predictions must be integer arrays")
    if ids.ndim != 1 or labels.shape != ids.shape or not ids.size:
        raise ValueError("Expected equally sized, nonempty vectors of IDs and predictions")
    if np.unique(ids).size != ids.size or (ids < 0).any():
        raise ValueError("IDs must be unique and nonnegative")
    if (labels < 0).any() or (labels >= 10).any():
        raise ValueError("Predictions must be PointDA-10 class indices")
    records = np.column_stack([ids.reshape(-1), labels.reshape(-1)]).astype("<i8")
    return hashlib.sha256(records.tobytes()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--method", choices=("fusion", "visual"), default="fusion")
    parser.add_argument("--point-fallback", action="store_true")
    args = parser.parse_args()
    name = "reference.json" if args.method == "fusion" else "visual_reference.json"
    if args.point_fallback:
        name = "full_split_reference.json"
    manifest = json.loads(Path(__file__).with_name(name).read_text())
    for domain, expected in manifest.items():
        with np.load(args.predictions / f"{domain}.npz") as output:
            digest = fingerprint(output["ids"], output["prediction"])
            if args.point_fallback:
                fallback = output["used_point_fallback"]
                if (fallback.dtype != np.bool_ or
                        fingerprint(output["ids"], fallback.astype(int)) != expected["used_point_fallback"]):
                    raise SystemExit(f"{domain}: fallback routing mismatch")
                expected = expected[args.method]
        if digest != expected:
            raise SystemExit(f"{domain}: prediction or ID mismatch")
        print(f"{domain}: matched")
