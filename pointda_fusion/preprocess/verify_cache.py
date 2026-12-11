"""Check all arrays of the paired PointDA input cache, including row order."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def verify(data, reference):
    expected = json.loads(reference.read_text(encoding="utf-8"))
    checked, mismatches = 0, []
    for filename, arrays in expected.items():
        with np.load(data / filename, allow_pickle=False) as f:
            for key, meta in arrays.items():
                x = f[key]
                digest = hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
                if list(x.shape) != meta["shape"] or x.dtype.str != meta["dtype"] or digest != meta["sha256"]:
                    mismatches.append(f"{filename}: {key}")
                checked += 1
    if mismatches:
        raise ValueError("Cache mismatch in " + ", ".join(mismatches))
    print(f"Verified {checked} arrays in {len(expected)} files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    verify(parser.parse_args().data, Path(__file__).with_name("cache_reference.json"))
