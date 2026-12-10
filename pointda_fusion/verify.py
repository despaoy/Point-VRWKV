"""Verify object order and every predicted label against the frozen run."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def fingerprint(ids, labels):
    records = np.column_stack([ids.reshape(-1), labels.reshape(-1)]).astype("<i8")
    return hashlib.sha256(records.tobytes()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    manifest = json.loads(Path(__file__).with_name("reference.json").read_text())
    for domain, expected in manifest.items():
        with np.load(args.predictions / f"{domain}.npz") as output:
            digest = fingerprint(output["ids"], output["prediction"])
        if digest != expected:
            raise SystemExit(f"{domain}: prediction or ID mismatch")
        print(f"{domain}: matched")
