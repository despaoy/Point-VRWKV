# Point-VRWKV

Vision-RWKV adapted to point-cloud classification on **PointDA-10** and
**PointDG-3to1**, organized with a compact OpenPoints framework and YAML configs.

## PointDA-10 · 实验代码入口

| 方法 | 代码与复现说明 | 输入 | 三域平均 OA |
| --- | --- | --- | ---: |
| 纯点云 Point-VRWKV（Bi-WKV） | [训练配置](cfgs/pointda/) · 训练步骤见下文 | XYZ | 随 checkpoint 而定 |
| 纯视觉 DINOv3 RGB12 v1 | [基线目录](baselines/pointda_dinov3_v1/) · [分类入口](baselines/pointda_dinov3_v1/baseline.py) | 12 个 RGB 视角与深度前景掩码 | 85.65% |
| DINOv3 + Bi-WKV 三阶段融合 | [融合目录](pointda_fusion/) · [分类入口](pointda_fusion/predict.py) | 缓存的视觉与几何特征、点云分数 | 89.34% |

两个视觉实验均报告三个目标域 OA 的等权平均。RGB12 v1 是冻结的早期视觉基线。融合实验中的强化纯视觉对照为 88.59%，完整融合相对该对照提升 0.75 个百分点。各目录的 README 列出了各自需要的输入和复现命令。

89.34% 对应有配对渲染的 5,099 件物体。要评估全部 5,117 件，可在融合预测与校验命令中加入 `--point-fallback`。ShapeNet 有 18 件缺少配对特征，程序使用同一轮 Bi-WKV 预测并逐件标记。该设置的三域平均 OA 为 89.25%，采用相同回退的视觉对照为 88.50%。

## Overview

Both point-cloud baselines share FPS/KNN patch encoding, geometric positional
embeddings, 3D Q-Shift, channel mixing, mean pooling and a linear classifier.
The default model uses 12 layers, width 192 and 256 tokens from 1024 points.

| Baseline | PointDA-10 presets | PointDG-3to1 presets |
| --- | --- | --- |
| Point-VRWKV6 (legacy WKV6) | `cfgs/wkv6/pointda/` | `cfgs/wkv6/pointdg/` |
| Point-VRWKV (default Bi-WKV) | `cfgs/pointda/` | `cfgs/pointdg/` |

ModelNet uses six-axis grid-snake ordering. Other targets use Morton-xyz.
Each family keeps its own training recipe. Checkpoints are operator-specific.
Bi-WKV CUDA adaptations are described in `THIRD_PARTY_NOTICES.md`.

## Installation

Requirements include Linux, Python 3.10+, a CUDA-compatible PyTorch installation,
the CUDA toolkit with nvcc, and a compatible C++ compiler.

```bash
pip install -r requirements.txt
export CUDA_HOME=/usr/local/cuda
export MAX_JOBS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
```

Bi-WKV (or WKV6) and input-FPS extensions compile on first use.

## Datasets

Prepare the benchmarks using the data resources provided by
[PointDGMamba](https://github.com/yxltya/PointDGMamba).
Each domain contains `train_pts.npy`, `train_label.npy`, `test_pts.npy` and
`test_label.npy`. Input features are XYZ coordinates.

```text
data/
├── PointDA_data/
│   ├── modelnet/
│   ├── shapenet/
│   └── scannet/
└── PDG3to1/
    ├── A/   # ModelNet-5
    ├── B/   # ScanNet-5
    ├── C/   # ShapeNet-5
    └── D/   # 3D-FUTURE-Completion
```

Use consistent zero-based labels across domains, in the following class order.

- PointDA-10 — bathtub, bed, bookshelf, cabinet, chair, lamp, monitor, plant, sofa, table.
- PointDG-3to1 — cabinet, chair, lamp, sofa, table.

Evaluation uses FPS1024, unit-sphere normalization and a single view. Original
PointDA runs used cached FPS inputs. Supply the matching unnormalized
`[samples,1024,3]` NPY with `--eval-points`, preserving the test-label object order.

## Training

### PointDA-10

```bash
bash scripts/train_pointda.sh scannet data/PointDA_data outputs/scannet
bash scripts/train_pointda.sh shapenet data/PointDA_data outputs/shapenet
bash scripts/train_pointda.sh modelnet data/PointDA_data outputs/modelnet
```

### PointDG-3to1

```bash
bash scripts/train_pointdg.sh D data/PDG3to1 outputs/ABC_D
bash scripts/train_pointdg.sh C data/PDG3to1 outputs/ABD_C
bash scripts/train_pointdg.sh B data/PDG3to1 outputs/ACD_B
bash scripts/train_pointdg.sh A data/PDG3to1 outputs/BCD_A
```

The default Bi-WKV runs train for 100 epochs with 5 warmup epochs followed by
cosine decay through epoch 100. Each epoch ends with target-domain evaluation.
To reproduce a legacy WKV6 run, set `POINT_VRWKV_OPERATOR=wkv6` or pass the
matching configuration under `cfgs/wkv6/` when resuming.

```bash
CUDA_VISIBLE_DEVICES=0 python examples/classification/main.py \
  --cfg cfgs/pointdg/D.yaml --data-root data/PDG3to1 \
  --output outputs/ABC_D_bi_wkv seed=42 sampling_seed=42
```

Optimization uses source-domain train labels. Per-task recipes include
domain-balanced sampling, optional batch-class balancing, smoothing, augmentation,
warmup and cosine decay. Best checkpoints are selected using target OA.
The Bi-WKV presets disable early stopping. Effective
settings are stored in the run's `cfg.yaml`.

## Evaluation and resume

```bash
python evaluate.py --checkpoint outputs/ABC_D/best_target.pt \
  --data-root data/PDG3to1 --output outputs/ABC_D_eval

python examples/classification/main.py --cfg cfgs/pointdg/D.yaml \
  --data-root data/PDG3to1 --output outputs/ABC_D \
  --resume outputs/ABC_D/last.pt
```

Resume with the original configuration and data paths. Outputs include
`best_target.pt`, `last.pt`, training curves, per-sample predictions and confusion
matrices. Evaluation runs in FP32 with a single view.

## Acknowledgements

The implementation builds on [Vision-RWKV](https://github.com/OpenGVLab/Vision-RWKV)
and the OpenPoints framework used by
[PointDGMamba](https://github.com/yxltya/PointDGMamba).
Repository organization also follows [OptDE](https://github.com/azuki-miho/OptDE).
Source and license notices are in `THIRD_PARTY_NOTICES.md`.
