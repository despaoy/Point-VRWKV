# Reconstruct the paired RGB12 and XYZ inputs

Run from the repository root. The scripts produce the 18 feature files used by
[the fusion classifier](../README.md). They start with already rendered RGB and
depth views and raw native point arrays. Rendering, downloading the DINO weights
and training the Bi-WKV branch are separate steps.

## Required assets

- Set `POINTDA` to the PointDA_data directory. Each of `modelnet`, `scannet` and
  `shapenet` contains `train_pts.npy`, `test_pts.npy` and `train_label.npy`. Rows
  must follow the original order. Only the first three coordinates are read.
- Set `MANIFESTS` to a directory containing six `DOMAIN_SPLIT_pairs.csv` files
  with columns `point_row,h5_file,rgb_key`. Use paths resolvable on this machine.
  Each key points to the RGB dataset, next to a depth dataset. RGB uses uint8
  with shape (12,224,224,3). Depth uses shape (12,224,224), with positive values
  inside the object. Camera order, foreground masks and render assets matter.
- Set `MODEL` to a local Hugging Face DINOv3 ViT-L/16 model directory. Use the
  same checkpoint as the reference run for byte comparisons.
- The included roster contains zero-based row numbers only. It preserves
  27,571 training and 5,099 test objects. Eighteen native ShapeNet test objects
  fall outside this paired roster. Use the separate point fallback option for
  native coverage. Changing row order also changes the geometry sampling stream.

## Build and verify

Use a separate preprocessing environment with PyTorch 2.8.0+cu128, NumPy 2.2.6,
Transformers 4.57.6 and h5py. The reference device was an RTX 4090 D. The DINO
step uses BF16 CUDA and batches of six objects. If h5py is in another environment,
pass `--reader-python /path/to/python --reader-packages /path/to/site-packages`
to the first command. Use new output directories.

```bash
set -e
PRE=pointda_fusion/preprocess
python "$PRE/check_dino_shards.py" --model "$MODEL" --manifests "$MANIFESTS" \
  --roster "$PRE/rgb_roster.json" --output rgb_shards
python "$PRE/rebuild_rgb_cache.py" --shards rgb_shards --labels "$POINTDA" --output paired_data
python "$PRE/rebuild_xyz_cache.py" --points "$POINTDA" --roster "$PRE/rgb_roster.json" \
  --output paired_data/xyz --reference "$PRE/geometry_reference.json"
python "$PRE/verify_cache.py" --data paired_data
```

Existing DINO shards with `rows`, `features` and `area` arrays can enter at the
second command. Pass `--data paired_data` to `pointda_fusion/predict.py` and
provide the Bi-WKV outputs separately. The reference check covers array
shape, dtype, ordered IDs and SHA-256 of uncompressed C-order bytes for 48 arrays.
It requires the training labels only. Test labels are used for scoring separately.

## What was checked

- Re-extraction of 61,188 test views matched the archived feature channels and
  areas. Training views were spot-checked. All 36 downstream visual arrays were
  rebuilt from the archived DINO shards and matched.
- Geometry uses a fresh NumPy generator seeded with 1601 per split. Each row
  contributes 1,024 sampled points. The 496 dimensions comprise 40 distance,
  24 radial, 144 PCA axis and orthogonal-plane, 192 projected occupancy and
  96 neighborhood histogram bins. No RGB values enter this descriptor.
- All six geometry ID and feature arrays matched under the reference software
  stack. Another stack with PyTorch 2.0.1+cu118 differed in 9,346 of 16,204,320
  entries. Both produced the same 5,099 paired decisions for each of the two
  archived point checkpoints when refitting the classifier. Numerical
  equivalence is not guaranteed on other platforms. CPU geometry is for diagnosis.
- These checks concern frozen features and downstream refitting. They do not
  establish equivalence of a new point training run through epoch 26.
