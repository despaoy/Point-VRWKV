# PointDA-10 · DINOv3 RGB12 v1

冻结的 DINOv3 ViT-L/16，12 个配对 RGB 渲染视角，两个源域训练，留一域测试。输入还需要深度前景掩码。没有点云编码器、文本、目标域校准或按目标 OA 选轮。该基线用于衡量联合模型相对纯视觉的贡献。它使用额外渲染信息，与仅输入 XYZ 的模型分表报告。

## 固定参考结果

| 训练域 | 测试域 | 正确 / 有图 / 全部 | OA (%) | mAcc (%) |
|---|---|---:|---:|---:|
| ScanNet + ShapeNet | ModelNet | 799 / 856 / 856 | 93.34 | 93.70 |
| ModelNet + ShapeNet | ScanNet | 1312 / 1769 / 1769 | 74.17 | 70.54 |
| ModelNet + ScanNet | ShapeNet | 2213 / 2474 / 2492 | 89.45 | 88.52 |
| 三域 OA 等权平均 | | | **85.65** | |

ShapeNet 测试集共有 2492 件，其中 17 件未出现在渲染清单。另有 1 件（零基 point_row 667）存在渲染记录和可读深度，但未进入历史 v1 特征缓存，原因未确认。v1 重提特征按冻结行号集合排除该行，覆盖 2474 件（99.28%），不用点云补分。所有六个清单按此规则处理后的行号摘要与 reference.json 一致。新研究应另建版本评估全部可用渲染，不能按预测对错筛选。配对消融须限定相同物体。另做全样本回退时必须单独标记。该表是已有实验缓存的冻结复核。目标集历史上已用于探索，不能宣称是全新盲测。

## 从缓存复现

在本目录运行。参考环境使用 NumPy 2.2.6。模型拟合和测试仅依赖 NumPy。运行目录必须是新路径。

~~~sh
python -m pip install -r requirements.txt
python -m unittest -v
python baseline.py --cache /path/cache --data /path/PointDA_data --out runs/v1 --verify reference.json
~~~

- 数据目录下每个域各有 train_label.npy 和 test_label.npy。域名为 modelnet、scannet、shapenet，类别为共享的 0 至 9。源训练有图样本分别为 4183、6110、17278。
- 缓存名形如 modelnet_train_00000.npz，六个域与划分组合各自按起始编号排序。rows 为原始零基行号，area 为 N×12 前景比例，cls 为 N×12×1024。兼容旧缓存 features 的第三个通道。每次仅使用一套缓存。
- 每个任务只读取两个源域训练标签。目标预测确定后再读测试标签计算 OA 和逐类召回率的算术均值 mAcc。输出每个域的逐样本 CSV 和 report.json。核验覆盖率、正确数、浮点指标和按行号排序的预测摘要。摘要用小端 int64 字节计算 SHA-256。
- 缓存、模型、渲染、标签、逐样本结果均不在仓库内。只有合成测试可在无数据环境独立运行。

## 可选的特征提取

使用本地 Hugging Face 格式的 DINOv3 ViT-L/16，CUDA 上冻结推理。参考环境使用 PyTorch 2.8.0、Transformers 4.57.6，另需 h5py。自行按显卡环境安装。参考表已用原有特征缓存重新拟合核对，未从头重渲染。

~~~sh
python extract.py --model /path/dinov3_vitl16 --manifests /path/manifests --base /path/renders --out cache_new
~~~

清单如 modelnet_train_pairs.csv，列为 point_row、h5_file、rgb_key。相对 HDF5 路径从 base 解析。rgb_key 的父组内应有 rgb（12×224×224×3，uint8）和 depth（12×224×224）。深度大于零定义前景。按 ImageNet 均值和标准差归一化，BF16 前向，最后一层 CLS 以 FP16 缓存。不同渲染、模型快照或数值环境可能导致摘要不同。

## 固定算法

1. 各视角 CLS 做 L2 归一化，前景面积加权求和后再做 L2 归一化。
2. 在物体向量上拟合两个带截距的岭回归头。普通头正则为 1，域与类别联合频数倒数加权头为 10。样本权重均值归一到 1。
3. 普通头给出物体分数及逐视角分数。每个类别沿视角做温度 0.15 的 softmax，用它加权该类视角分数，再与物体分数等权求平均。
4. 普通物体分数、上述视角增强分数、平衡头物体分数分别沿类别标准化后取均值，输出最大分数类别。三项都来自同一个图像编码器。

## 版本管理

本目录只收录 v1 的固定协议和汇总指纹。任何预处理、类别映射、视角数、分类头、缺图处理的变化都新建版本目录。融合、蒸馏和文本实验独立存放。比较时记录提交号、覆盖行号摘要和各方向 OA，保留退化方向。
