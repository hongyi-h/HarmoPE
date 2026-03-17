# HarmoPE：异构监督下的肺栓塞协调化分割框架

多源肺栓塞分割框架，通过 2.5D UNet 与教师–学生伪标签机制，在 FUMPE、CAD-PE 和 RSPECT 数据集上协调**强监督**、**框级监督**和**弱监督**三类异构标注。

## 项目结构

```
pe_seg_project/
├── configs/
│   ├── default.yaml          # 主配置文件 — 包含所有超参数
│   ├── supervised_only.yaml  # 阶段 1 — 仅强监督基线
│   ├── harmonized.yaml       # 阶段 3 — 完整协调化训练
│   └── ablation.yaml         # 消融实验配置网格
├── src/
│   ├── utils/
│   │   ├── config.py         # YAML 配置加载器，支持 _base_ 继承与命令行覆盖
│   │   ├── seed.py           # 随机种子固定（可复现性）
│   │   ├── io.py             # 统一 I/O：DICOM / NRRD / MAT / NIFTI
│   │   ├── preprocess.py     # CT 窗宽窗位、2.5D 切片堆叠
│   │   ├── logger.py         # 控制台 + 文件日志
│   │   ├── checkpoint.py     # 断点保存与恢复
│   │   ├── visualization.py  # 切片可视化与叠加图
│   │   └── wandb_logger.py   # W&B 实验跟踪封装
│   ├── datasets/
│   │   ├── manifests.py      # 构建统一 CSV 样本清单
│   │   ├── transforms.py     # albumentations 数据增强管线
│   │   ├── base_dataset.py   # 抽象基类 — 统一 __getitem__ 接口
│   │   ├── fumpe_dataset.py  # FUMPE DICOM + .mat 掩膜
│   │   ├── cadpe_dataset.py  # CAD-PE NRRD 体数据
│   │   ├── rspect_box_dataset.py   # Augmented RSPECT 边界框标注
│   │   ├── rspect_weak_dataset.py  # RSPECT 弱标签 + 伪标签
│   │   ├── mixed_dataset.py  # 混合数据加载器 + 加权采样
│   │   └── collate.py        # 混合监督自定义 collate 函数
│   ├── models/
│   │   ├── unet_2p5d.py      # smp UNet，5 通道 2.5D 输入
│   │   └── teacher_student.py # EMA 教师–学生模型封装
│   ├── training/
│   │   ├── losses.py         # Dice / BCE / Focal / 协调化损失
│   │   ├── metrics.py        # Dice、IoU、Hausdorff-95 等指标
│   │   ├── box_supervision.py # 边界框 → 掩膜（硬/软/高斯）
│   │   ├── harmonization.py  # LabelHarmonizer — 置信度加权
│   │   ├── pseudo_label.py   # 教师推理 → .npy 伪标签掩膜
│   │   ├── ablation.py       # 消融实验配置迭代
│   │   └── trainer.py        # 训练循环（AMP、EMA、断点保存）
│   ├── train_supervised.py   # 阶段 1 入口
│   ├── train_teacher.py      # 阶段 1（教师训练）
│   ├── generate_pseudo_labels.py  # 阶段 2
│   ├── train_harmonized.py   # 阶段 3
│   ├── run_ablation.py       # 消融实验批量运行
│   ├── validate.py           # 模型评估
│   └── infer.py              # 单例推理
├── notebooks/
│   └── sanity_check.ipynb    # 数据完整性可视化检查
├── requirements.txt
└── README.md
```

## 数据目录结构

将数据放置在项目目录的 `../data/` 下：

```
data/
├── FUMPE/
│   ├── CT_scans/         # PAT*/D*.dcm（DICOM 切片）
│   └── GroundTruth/      # PAT*.mat（像素级掩膜）
├── CAD-PE/
│   ├── images/           # *.nrrd（CT 体数据）
│   └── rs/               # *RefStd.nrrd（参考标准掩膜）
└── RSPECT_Tiny/
    ├── train.csv          # pe_present_on_image 列（切片级标签）
    ├── augmented_rspect.csv  # 边界框标注（x, y, width, height）
    ├── train/             # StudyUID/SeriesUID/*.dcm
    └── test/
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 阶段 1 — 训练教师模型（强监督）

使用 FUMPE + CAD-PE 像素级标注数据训练基线模型：

```bash
cd pe_seg_project
python -m src.train_teacher --config configs/supervised_only.yaml
```

### 3. 阶段 2 — 生成伪标签

用训练好的教师模型在 RSPECT 弱监督数据上生成伪掩膜：

```bash
python -m src.generate_pseudo_labels \
    --config configs/default.yaml \
    --teacher_ckpt outputs/teacher/best.pt \
    --output_dir pseudo_labels
```

### 4. 阶段 3 — 协调化联合训练

将强监督（FUMPE/CAD-PE）、框级监督（Augmented RSPECT）和弱监督（RSPECT 伪标签）统一进行协调化训练：

```bash
python -m src.train_harmonized \
    --config configs/harmonized.yaml \
    --teacher_ckpt outputs/teacher/best.pt
```

### 5. 模型评估

```bash
python -m src.validate \
    --config configs/harmonized.yaml \
    --checkpoint outputs/harmonized/best.pt \
    --save_results results/metrics.json
```

### 6. 推理

```bash
python -m src.infer \
    --checkpoint outputs/harmonized/best.pt \
    --input /path/to/dicom_dir \
    --output results/
```

## 消融实验

### 方式 A：通过 `run_ablation` 批量运行（推荐）

一条命令运行全部或指定的消融变体，运行结束后自动汇总结果并在 W&B 中按组分类。

```bash
# 运行全部 7 组预定义消融实验
python -m src.run_ablation --config configs/ablation.yaml

# 仅运行指定消融组合
python -m src.run_ablation --config configs/ablation.yaml --only supervised_fumpe harmonized_full
```

### 方式 B：通过 `train_*` 配合配置覆盖手动运行

也可以使用标准训练脚本逐个运行每组消融实验，通过 `--override` 控制开关：

```bash
# V1: 仅 FUMPE（不含 CAD-PE、框级、弱监督）
python -m src.train_supervised --config configs/supervised_only.yaml \
    --override supervision.use_cadpe=false \
              data.save_dir=outputs/ablation/supervised_fumpe

# V2: FUMPE + CAD-PE（仅强监督）
python -m src.train_supervised --config configs/supervised_only.yaml \
    --override data.save_dir=outputs/ablation/supervised_strong

# V3: 强监督 + 框级监督（无弱监督/伪标签）
python -m src.train_harmonized --config configs/harmonized.yaml \
    --override supervision.use_rspect_weak=false \
              method.use_pseudo_labels=false \
              method.use_consistency_loss=false \
              data.save_dir=outputs/ablation/strong_plus_box

# V4: 强监督 + 弱监督含伪标签（无框级监督）
python -m src.train_harmonized --config configs/harmonized.yaml \
    --override supervision.use_aug_rspect=false \
              method.use_box_supervision=false \
              method.use_consistency_loss=false \
              data.save_dir=outputs/ablation/strong_plus_weak

# V5: 完整协调化训练（强 + 框 + 弱 + 一致性）
python -m src.train_harmonized --config configs/harmonized.yaml \
    --override data.save_dir=outputs/ablation/harmonized_full

# V6: 完整协调化但关闭来源感知加权（SAW）
python -m src.train_harmonized --config configs/harmonized.yaml \
    --override method.use_source_aware_weighting=false \
              data.save_dir=outputs/ablation/harmonized_no_saw

# V7: 完整协调化但使用硬框掩膜（替代软框掩膜）
python -m src.train_harmonized --config configs/harmonized.yaml \
    --override method.use_soft_box_target=false \
              data.save_dir=outputs/ablation/harmonized_hard_box
```

此方式可完全控制每次运行的保存目录、W&B 标签和断点恢复行为。

### 预定义消融变体：

| 名称 | 强监督 | 框级监督 | 弱监督/伪标签 | 标签协调化 |
|------|--------|----------|---------------|------------|
| supervised_fumpe | 仅 FUMPE | ✗ | ✗ | ✗ |
| supervised_strong | FUMPE + CAD-PE | ✗ | ✗ | ✗ |
| strong_plus_box | FUMPE + CAD-PE | ✓ | ✗ | ✗ |
| strong_plus_weak | FUMPE + CAD-PE | ✗ | ✓ | ✗ |
| harmonized_full | FUMPE + CAD-PE | ✓ | ✓ | ✓ |
| harmonized_no_saw | FUMPE + CAD-PE | ✓ | ✓ | ✓（均匀权重） |
| harmonized_hard_box | FUMPE + CAD-PE | ✓（硬掩膜） | ✓ | ✓ |

## 配置覆盖

任何参数都可以通过命令行覆盖：

```bash
python -m src.train_supervised \
    --config configs/supervised_only.yaml \
    --override training.epochs=50 training.lr=0.0005
```

## W&B 实验跟踪

在配置文件中设置 `wandb.use_wandb: true` 并配置相关参数：

```yaml
wandb:
  use_wandb: true
  project: "HarmoPE"
  mode: "online"   # online | offline | disabled
```

关闭 W&B 时训练流程仍可正常运行，不会因缺少 W&B 而报错。

## 核心设计

- **2.5D 输入**：将 5 张相邻 CT 切片堆叠为多通道输入，在不引入完整 3D 开销的前提下获取层间上下文信息
- **来源感知损失（SAW）**：根据样本监督来源分配不同损失权重（强监督 > 框级 > 弱监督）
- **标签协调化**：基于置信度加权的软标签机制，显式建模不同标注来源的质量差异
- **EMA 教师模型**：指数移动平均教师网络，用于生成伪标签与一致性正则化
- **框级监督**：将边界框转换为软掩膜（中心区域高置信度 + 边界不确定带）
