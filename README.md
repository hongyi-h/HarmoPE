# HarmoPE: Harmonised Pulmonary Embolism Segmentation

Multi-source PE segmentation framework that harmonises **strong**, **box-level**, and **weak** supervision across FUMPE, CAD-PE, and RSPECT datasets using a 2.5D UNet with teacher–student pseudo-label refinement.

## Project Structure

```
pe_seg_project/
├── configs/
│   ├── default.yaml          # master config – all hyper-parameters
│   ├── supervised_only.yaml  # stage 1 – strong supervision baseline
│   ├── harmonized.yaml       # stage 3 – full harmonised training
│   └── ablation.yaml         # ablation experiments grid
├── src/
│   ├── utils/
│   │   ├── config.py         # YAML loader with _base_ + overrides
│   │   ├── seed.py           # reproducibility
│   │   ├── io.py             # I/O for DICOM / NRRD / MAT / NIFTI
│   │   ├── preprocess.py     # CT windowing, 2.5D stacking
│   │   ├── logger.py         # console + file logging
│   │   ├── checkpoint.py     # save / resume
│   │   ├── visualization.py  # slice + overlay plots
│   │   └── wandb_logger.py   # W&B integration wrapper
│   ├── datasets/
│   │   ├── manifests.py      # build unified CSV manifests
│   │   ├── transforms.py     # albumentations pipelines
│   │   ├── base_dataset.py   # abstract base – unified __getitem__
│   │   ├── fumpe_dataset.py  # FUMPE DICOM + .mat masks
│   │   ├── cadpe_dataset.py  # CAD-PE NRRD volumes
│   │   ├── rspect_box_dataset.py   # augmented RSPECT bounding boxes
│   │   ├── rspect_weak_dataset.py  # RSPECT weak labels + pseudo
│   │   ├── mixed_dataset.py  # build loaders + weighted sampling
│   │   └── collate.py        # custom collate for mixed supervision
│   ├── models/
│   │   ├── unet_2p5d.py      # smp UNet with 5-ch 2.5D input
│   │   └── teacher_student.py # EMA teacher–student wrapper
│   ├── training/
│   │   ├── losses.py         # Dice / BCE / Focal / Harmonised loss
│   │   ├── metrics.py        # Dice, IoU, Hausdorff-95, etc.
│   │   ├── box_supervision.py # box → mask (hard/soft/gaussian)
│   │   ├── harmonization.py  # LabelHarmonizer – confidence weighting
│   │   ├── pseudo_label.py   # teacher inference → .npy pseudo masks
│   │   ├── ablation.py       # iterate ablation configs
│   │   └── trainer.py        # training loop (AMP, EMA, checkpoints)
│   ├── train_supervised.py   # Stage 1 entry point
│   ├── train_teacher.py      # Stage 1 (teacher naming)
│   ├── generate_pseudo_labels.py  # Stage 2
│   ├── train_harmonized.py   # Stage 3
│   ├── run_ablation.py       # ablation sweep
│   ├── validate.py           # evaluation
│   └── infer.py              # single-study inference
├── notebooks/
│   └── sanity_check.ipynb    # visual sanity checks
├── requirements.txt
└── README.md
```

## Data Layout

Place data under `../data/` relative to this project directory:

```
data/
├── FUMPE/
│   ├── CT_scans/         # PAT*/D*.dcm
│   └── GroundTruth/      # PAT*.mat
├── CAD-PE/
│   ├── images/           # *.nrrd volumes
│   └── rs/               # *RefStd.nrrd masks
└── RSPECT_Tiny/
    ├── train.csv          # pe_present_on_image column
    ├── augmented_rspect.csv  # bounding-box annotations
    ├── train/             # StudyUID/SeriesUID/.dcm
    └── test/
```

## Quick Start

### 1. Install

```bash
pip install -r requirements.txt
```

### 2. Stage 1 — Train Teacher (Strong Supervision)

```bash
cd pe_seg_project
python -m src.train_teacher --config configs/supervised_only.yaml
```

### 3. Stage 2 — Generate Pseudo Labels

```bash
python -m src.generate_pseudo_labels \
    --config configs/default.yaml \
    --teacher_ckpt outputs/teacher/best.pt \
    --output_dir pseudo_labels
```

### 4. Stage 3 — Harmonised Training

```bash
python -m src.train_harmonized \
    --config configs/harmonized.yaml \
    --teacher_ckpt outputs/teacher/best.pt
```

### 5. Evaluate

```bash
python -m src.validate \
    --config configs/harmonized.yaml \
    --checkpoint outputs/harmonized/best.pt \
    --save_results results/metrics.json
```

### 6. Inference

```bash
python -m src.infer \
    --checkpoint outputs/harmonized/best.pt \
    --input /path/to/dicom_dir \
    --output results/
```

## Ablation Experiments

### Option A: Batch run via `run_ablation` (recommended)

Run all or selected ablation variants in a single command. Results are automatically summarised and grouped in W&B.

```bash
# Run all 7 pre-defined ablations
python -m src.run_ablation --config configs/ablation.yaml

# Run specific ablations only
python -m src.run_ablation --config configs/ablation.yaml --only supervised_fumpe harmonized_full
```

### Option B: Manual runs via `train_*` with config overrides

Alternatively, run each ablation individually using the standard training scripts with `--override` flags:

```bash
# V1: FUMPE only (no CAD-PE, no box, no weak)
python -m src.train_supervised --config configs/supervised_only.yaml \
    --override supervision.use_cadpe=false \
              data.save_dir=outputs/ablation/supervised_fumpe

# V2: FUMPE + CAD-PE (strong supervision only)
python -m src.train_supervised --config configs/supervised_only.yaml \
    --override data.save_dir=outputs/ablation/supervised_strong

# V3: Strong + Box (no weak/pseudo)
python -m src.train_harmonized --config configs/harmonized.yaml \
    --override supervision.use_rspect_weak=false \
              method.use_pseudo_labels=false \
              method.use_consistency_loss=false \
              data.save_dir=outputs/ablation/strong_plus_box

# V4: Strong + Weak with pseudo labels (no box)
python -m src.train_harmonized --config configs/harmonized.yaml \
    --override supervision.use_aug_rspect=false \
              method.use_box_supervision=false \
              method.use_consistency_loss=false \
              data.save_dir=outputs/ablation/strong_plus_weak

# V5: Full harmonized (strong + box + weak + consistency)
python -m src.train_harmonized --config configs/harmonized.yaml \
    --override data.save_dir=outputs/ablation/harmonized_full

# V6: Full harmonized WITHOUT source-aware weighting
python -m src.train_harmonized --config configs/harmonized.yaml \
    --override method.use_source_aware_weighting=false \
              data.save_dir=outputs/ablation/harmonized_no_saw

# V7: Full harmonized with HARD box targets (instead of soft)
python -m src.train_harmonized --config configs/harmonized.yaml \
    --override method.use_soft_box_target=false \
              data.save_dir=outputs/ablation/harmonized_hard_box
```

This approach gives you full control over each run's save directory, W&B tags, and resume behaviour.

### Defined ablation variants:
| Name | Strong | Box | Weak/Pseudo | Harmonization |
|------|--------|-----|-------------|---------------|
| supervised_fumpe | FUMPE only | ✗ | ✗ | ✗ |
| supervised_strong | FUMPE + CAD-PE | ✗ | ✗ | ✗ |
| strong_plus_box | FUMPE + CAD-PE | ✓ | ✗ | ✗ |
| strong_plus_weak | FUMPE + CAD-PE | ✗ | ✓ | ✗ |
| harmonized_full | FUMPE + CAD-PE | ✓ | ✓ | ✓ |
| harmonized_no_saw | FUMPE + CAD-PE | ✓ | ✓ | ✓ (uniform wt) |
| harmonized_hard_box | FUMPE + CAD-PE | ✓ (hard) | ✓ | ✓ |

## Config Overrides

Any parameter can be overridden from the command line:

```bash
python -m src.train_supervised \
    --config configs/supervised_only.yaml \
    --override training.epochs=50 training.lr=0.0005
```

## W&B Tracking

Set `wandb.use_wandb: true` in config and configure:

```yaml
wandb:
  use_wandb: true
  project: "HarmoPE"
  mode: "online"   # online | offline | disabled
```

## Key Design Choices

- **2.5D Input**: 5 adjacent CT slices stacked as channels, providing inter-slice context without full 3D overhead
- **Source-Aware Loss (SAW)**: Per-sample weighting based on supervision source (strong > box > weak)
- **Label Harmonization**: Confidence-weighted soft labels that account for annotation quality differences
- **EMA Teacher**: Exponential moving average teacher for pseudo-label generation and consistency regularisation
- **Box Supervision**: Converts bounding boxes to soft masks (high-confidence interior + uncertain boundary band)
