# PointDA-10 · point-guided multi-view classification

This directory releases the three-stage classifier used in the frozen DINOv3 RGB12 + Bi-WKV e26 experiment. It starts from cached encoder features and point logits, fits the heads on two source domains, and predicts the third. The original DINO baseline is available in [commit b827b52](https://github.com/despaoy/Point-VRWKV/commit/b827b5211d2f957053050eea614ec204968b0961).

## Run

Use Python 3 and NumPy (verified with NumPy 2.3.5). From this directory:

```sh
python predict.py --data /path/to/da_study --point-root /path/to/point_results --output predictions
python verify.py predictions
python predict.py --method visual --data /path/to/da_study --output visual_predictions
python verify.py visual_predictions --method visual
```

Use `--target scannet` for one fold. The verifier expects all three folds with the frozen object coverage. Output archives contain aligned `ids` and integer `prediction` arrays. The reference hashes cover every ID and prediction in order.

The visual control uses the same source objects and only the image-derived caches in seed42/, scale/ and parts/. It fits its own error regressor, uses the frozen visual temperature and support thresholds, and performs visual retrieval. Its OA is 95.68 / 77.90 / 92.20 (mean 88.59). The point-query-only ablation in the research diagnostics holds all other fusion modules fixed and answers a different question.

## Inputs

To generate and check the 18 paired cache files from RGB/depth HDF5 and native point arrays, follow the [preprocessing guide](preprocess/README.md). Bi-WKV scores are produced separately. The paired roster and reference hashes are included.


For complete native-test coverage, add `--point-fallback` to both the prediction
and verification commands. Supply `--point-root` for either method in this mode.
The archive includes a boolean `used_point_fallback` per native object. At e26
the fusion scores are 819/856, 1394/1769 and 2324/2492. Only ShapeNet has
missing RGB predictions (18 objects, of which the point branch classifies 10
correctly). The visual comparator uses the same fallback on those 18 objects.
The default paired-only mode retains its original coverage and verification hashes.

Replace DOMAIN with modelnet, scannet or shapenet. The source and target roles rotate. Supply the original object ordering and encoder versions to reproduce the reference.

| Path under --data | Required arrays |
| --- | --- |
| seed42/DOMAIN.npz | Source object ids, v (object-level DINO features), y (class indices 0–9) |
| scale/DOMAIN.npz | Target ids, v (objects × 12 × 1024), area (objects × 12) |
| parts/DOMAIN_train.npz and DOMAIN_test.npz under parts/ | ids, fg (foreground descriptor), bg (contrast descriptor) |
| xyz/DOMAIN_train.npz and DOMAIN_test.npz under xyz/ | ids, x (XYZ descriptors) |

The point archive is `--point-root/DOMAIN/target/e26.npz` with `indices` and ten-class `logits`. Both modalities must use the same class order. Rendering, encoder training and feature extraction precede this entry point. Feature archives, render assets and encoder weights are supplied separately by the experiment owner.

For the seed-42 fusion recipe run the following from the repository root.
Supply the original unnormalized FPS evaluation inputs in native object order
and set FPS_ROOT to the directory containing the three DOMAIN.npy files.
The ordinary standalone presets use different random seeds. The fusion option
seeds initialization, source sampling and both augmentation streams with 42.
It preserves the 100-epoch learning-rate schedule. Use the same option to resume.

```bash
for domain in modelnet scannet shapenet; do
  bash scripts/train_pointda.sh "$domain" data/PointDA_data "outputs/$domain" --fusion-seed 42 --eval-points "$FPS_ROOT/$domain.npy"
  python pointda_fusion/export_epoch.py --run "outputs/$domain" --point-root outputs/retrained_points
done
python pointda_fusion/predict.py --data /path/to/da_study --point-root outputs/retrained_points --output outputs/retrained_fusion
python pointda_fusion/score.py outputs/retrained_fusion --data-root data/PointDA_data
```

The exporter reads the epoch and step from each training log and preserves the
native object order. Use a fresh destination for a different run. The frozen
reference hashes apply only to the original predictions. New runs require
evaluation against the labels for their corresponding object IDs. The score
command checks the evaluated roster, prints correct/total for each target and
reports the equal-domain mean OA. For complete native outputs, also pass
`--point-fallback` to the score command.

For fusion training the Bi-WKV model copies same-name, same-shape entries
from a freshly initialized WKV6 model using the same seed. Training and
inference use Bi-WKV. On all three seed-42 folds this reconstruction matched
every one of the 242 archived initial state entries. The release source
sampler also reproduced the first pre-augmentation coordinates and labels.
The original worker deferred target evaluation. Full GPU training equivalence
through epoch 26 remains unverified.

## Code

- **features.py** loads and aligns cached inputs, fits weighted ridge heads and computes source-domain support statistics.
- **correction.py** builds cross-source error targets, fits a visual–geometric residual regressor, selects its strength on held-out source objects and computes retrieval proposals.
- **predict.py** combines point-guided view weighting, sample-specific score correction, class-pair refinement and retrieval.

## Frozen reference

| Target | Correct / evaluated | OA |
| --- | ---: | ---: |
| ModelNet | 819 / 856 | 95.68% |
| ScanNet | 1394 / 1769 | 78.80% |
| ShapeNet | 2314 / 2474 | 93.53% |
| Equal-domain mean | | 89.34% |

These results cover objects with paired inputs. The classifier fits on source labels; the historical checkpoint and some design choices were explored with access to target metrics. The result is a frozen exploratory reference. The visual stream uses rendered images as additional inputs.
