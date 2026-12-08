"""Optional conversion from the project HDF5 renders to frozen CLS caches."""
import argparse
import csv
from pathlib import Path

import h5py
import numpy as np
import torch
from transformers import AutoModel

from baseline import DOMAINS, v1_rows


def load_object(row, base):
    path = base / row["h5_file"]
    with h5py.File(path, "r") as f:
        group = f[row["rgb_key"]].parent
        rgb = group["rgb"][:]
        mask = group["depth"][:] > 0
        if rgb.shape != (12, 224, 224, 3) or rgb.dtype != np.uint8 or mask.shape != rgb.shape[:3]:
            raise ValueError(f"Invalid render at row {row['point_row']}")
        return rgb, mask


@torch.inference_mode()
def extract(args):
    model = AutoModel.from_pretrained(args.model, local_files_only=True).eval().cuda().bfloat16()
    mean = torch.tensor([.485, .456, .406], device="cuda")[:, None, None]
    std = torch.tensor([.229, .224, .225], device="cuda")[:, None, None]
    args.out.mkdir(parents=True, exist_ok=False)
    for d in DOMAINS:
        for split in ("train", "test"):
            tag = f"{d}_{split}"
            with (args.manifests / (tag + "_pairs.csv")).open(encoding="utf-8-sig", newline="") as f:
                rows = sorted(csv.DictReader(f), key=lambda row: int(row["point_row"]))
            if not rows or len({int(r["point_row"]) for r in rows}) != len(rows):
                raise ValueError(f"Empty or duplicated manifest for {tag}")
            rows = v1_rows(d, split, rows)
            for start in range(0, len(rows), 240):
                batch = rows[start:start + 240]
                features, areas = [], []
                for j in range(0, len(batch), 6):
                    rgb, mask = zip(*(load_object(r, args.base) for r in batch[j:j + 6]))
                    x = torch.from_numpy(np.concatenate(rgb)).cuda().permute(0, 3, 1, 2).float() / 255
                    hidden = model(pixel_values=((x - mean) / std).bfloat16()).last_hidden_state
                    features.append(hidden[:, 0].float().reshape(-1, 12, 1024).half().cpu().numpy())
                    areas.append(np.stack(mask).mean((2, 3), dtype=np.float32))
                np.savez(args.out / f"{tag}_{start:05}.npz", cls=np.concatenate(features),
                         area=np.concatenate(areas), rows=np.array([int(r["point_row"]) for r in batch]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("model", "manifests", "base", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    extract(parser.parse_args())
