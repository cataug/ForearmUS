# 🩻 ForearmUS

### Multi-Class Forearm Ultrasound Segmentation  
#### An artifact-first benchmark for semantic and instance segmentation

[![Python](https://img.shields.io/badge/Python-research%20pipeline-3776AB?style=for-the-badge&logo=python&logoColor=white)](#quick-start)
[![Task](https://img.shields.io/badge/Task-ultrasound%20segmentation-6D3A9C?style=for-the-badge)](#benchmark-design)
[![Artifacts](https://img.shields.io/badge/Artifacts-results%20%7C%20plots%20%7C%20logs-008A8A?style=for-the-badge)](#artifacts)
[![Status](https://img.shields.io/badge/Status-research%20artifact-E59F27?style=for-the-badge)](#interpretation-guardrails)

[**Overview**](#overview) ·
[**Artifacts**](#artifacts) ·
[**Methods**](#model-families) ·
[**Quick Start**](#quick-start) ·
[**Results**](#results-and-reports) ·
[**Data Policy**](#data-policy) ·
[**Citation**](#citation)

</div>

<br>

<p align="center">
  <a href="./STATS/UZI_WOW_PLOTS_REPORT.pdf">
    <img src="./STATS/plots_wow/00_cover.png" width="49%" alt="ForearmUS semantic-segmentation benchmark cover">
  </a>
  <a href="./STATS/YOLO/YOLO_WOW_METRICS_REPORT.pdf">
    <img src="./STATS/YOLO/plots_wow/00_yolo_cover.png" width="49%" alt="ForearmUS YOLO segmentation benchmark cover">
  </a>
</p>

---

## Overview

**ForearmUS** is a reproducible research repository for evaluating multi-class anatomical segmentation in forearm ultrasound imagery.

The project compares several model families under shared dataset formulations and exports the full trail of experimental evidence: structured metrics, epoch histories, qualitative prediction mosaics, visual reports, logs, and file-level audits.

> [!NOTE]
> This repository is an **experimental research artifact**, not a clinical decision-support system.  
> It must not be used for diagnosis, treatment planning, or any safety-critical medical workflow.

### What is included

| Component | Contents |
|---|---|
| **Semantic segmentation benchmark** | CNN, encoder-based U-Net, transformer, foundation-feature, temporal, adversarial, and zero-shot baselines |
| **YOLO segmentation track** | Instance-segmentation experiments reported with box and mask metrics |
| **Three label formulations** | `all7`, `muscles4`, and `muscle_union` |
| **Two stored split protocols** | `series` and `pseudo_person` |
| **Reproducibility artifacts** | CSV tables, training histories, run logs, generated PDF reports, PNG figures, and qualitative outputs |
| **Data subset** | A deterministic 100-image sample from the raw ultrasound image directory |

---

## Why ForearmUS?

Forearm ultrasound segmentation is challenging because anatomical boundaries are weak, local texture changes rapidly, acoustic artifacts are common, and several structures can occupy only a small region of the frame.

ForearmUS was designed around three practical questions:

1. **Which architecture family is most reliable for multi-class forearm anatomy segmentation?**
2. **How does performance change when the target formulation shifts from all structures to muscle-focused tasks?**
3. **Do visual predictions, scalar metrics, training curves, and protocol audits tell the same story?**

The repository therefore keeps both **numerical evaluation** and **visual evidence** together.

---

## Benchmark Design

```text
Ultrasound image
      │
      ├── all7          → seven-class anatomical segmentation
      ├── muscles4      → four muscle-focused classes
      └── muscle_union  → binary/union-style muscle formulation
      │
      ├── series split
      └── pseudo_person split
      │
      ├── semantic segmentation models → Dice / IoU
      └── YOLO segmentation models     → Precision / Recall / mAP
````

### Evaluation tracks

| Track                          | Primary model families                                                                  | Main metrics                                | Output location                             |
| ------------------------------ | --------------------------------------------------------------------------------------- | ------------------------------------------- | ------------------------------------------- |
| **Semantic segmentation**      | Tiny U-Net, ResNet U-Net, SegFormer, DINOv2, CLIPSeg, temporal and adversarial variants | Macro Dice, class-wise Dice, IoU            | [`STATS/`](./STATS)                         |
| **YOLO instance segmentation** | YOLO11 and YOLOv8 segmentation variants                                                 | Box/mask precision, recall, mAP50, mAP50-95 | [`STATS/YOLO/`](./STATS/YOLO)               |
| **Qualitative analysis**       | Saved predictions and label mosaics from completed runs                                 | Visual inspection and sample alignment      | [`STATS/QUALITATIVE/`](./STATS/QUALITATIVE) |
| **Protocol audit**             | File inventory, run status, raw/canonical tables                                        | Traceability and result filtering           | [`STATS/tables/`](./STATS/tables)           |

---

## Model Families

| Family                         | Implemented variants                       | Role                                         |
| ------------------------------ | ------------------------------------------ | -------------------------------------------- |
| **Compact CNN**                | `tinyunet`, `tinyunet_big`                 | Lightweight convolutional baselines          |
| **Encoder U-Net**              | `unet_resnet34`                            | Strong encoder-decoder reference             |
| **Transformer segmentation**   | `segformer_b0`, `segformer_b1`             | Multi-scale transformer baselines            |
| **Foundation representations** | `dinov2_small`, `dinov2_base`              | Frozen/pretrained visual feature transfer    |
| **Zero-shot segmentation**     | `clipseg_zero`                             | Prompt-driven reference baseline             |
| **Training variants**          | `adv_tinyunet`, `temporal_tinyunet`        | Robustness and temporal-context experiments  |
| **Instance segmentation**      | `yolo11n`, `yolo11s`, `yolov8n`, `yolov8s` | YOLO segmentation pilot track                |
| **Diagnostic references**      | `bbox_oracle`, `mask_refiner`              | Sanity-check or upper-bound diagnostics only |

> [!IMPORTANT]
> `bbox_oracle` and `mask_refiner` are **diagnostic references**, not fair learned baselines.
> They are excluded from paper-safe comparisons and should not be used as headline model results.

---

## Results and Reports

### Semantic segmentation reports

| Resource                                                                  | Description                                                    |
| ------------------------------------------------------------------------- | -------------------------------------------------------------- |
| [Main statistics report](./STATS/UZI_STATISTICS_REPORT.pdf)               | Multi-page aggregated experiment report                        |
| [Styled benchmark report](./STATS/UZI_WOW_PLOTS_REPORT.pdf)               | Presentation-ready figures with large labels and ranking plots |
| [Main leaderboard](./STATS/plots_wow/01_main_leaderboard_all7_series.pdf) | Paper-safe all7 / series comparison                            |
| [Protocol heatmap](./STATS/plots_wow/03_protocol_heatmap.pdf)             | Model performance across label and split configurations        |
| [Learning curves](./STATS/plots_wow/07_learning_curves_all7_series.pdf)   | Validation-Dice trajectories                                   |
| [Qualitative atlas](./STATS/QUALITATIVE/UZI_QUALITATIVE_ATLAS.pdf)        | Saved prediction mosaics across methods                        |

### YOLO reports

| Resource                                                                            | Description                                      |
| ----------------------------------------------------------------------------------- | ------------------------------------------------ |
| [YOLO metrics report](./STATS/YOLO/YOLO_WOW_METRICS_REPORT.pdf)                     | Dedicated YOLO box/mask evaluation report        |
| [YOLO qualitative atlas](./STATS/YOLO/YOLO_QUALITATIVE_ATLAS.pdf)                   | YOLO validation labels and prediction mosaics    |
| [Mask mAP50-95 leaderboard](./STATS/YOLO/plots_wow/01_mask_map5095_leaderboard.pdf) | Mask-level ranking within the YOLO track         |
| [Box vs mask mAP50](./STATS/YOLO/plots_wow/02_box_mask_map50.pdf)                   | Detection versus segmentation comparison         |
| [Precision-recall profile](./STATS/YOLO/plots_wow/03_mask_precision_recall.pdf)     | Mask precision-recall trade-offs                 |
| [Protocol heatmap](./STATS/YOLO/plots_wow/04_protocol_heatmap.pdf)                  | YOLO results across label and split formulations |

### Machine-readable tables

| Table                                                                          | Purpose                                            |
| ------------------------------------------------------------------------------ | -------------------------------------------------- |
| [`canonical_results.csv`](./STATS/tables/canonical_results.csv)                | Preferred non-duplicated experiment rows           |
| [`paper_safe_results.csv`](./STATS/tables/paper_safe_results.csv)              | Filtered table excluding oracle-style diagnostics  |
| [`all_history_long.csv`](./STATS/tables/all_history_long.csv)                  | Epoch-level histories across runs                  |
| [`history_summary.csv`](./STATS/tables/history_summary.csv)                    | Best and final training-history statistics         |
| [`file_structure_audit.csv`](./STATS/tables/file_structure_audit.csv)          | Expected artifact presence by experiment directory |
| [`yolo_canonical_metrics.csv`](./STATS/YOLO/tables/yolo_canonical_metrics.csv) | YOLO box/mask metric summary                       |
| [`yolo_history_long.csv`](./STATS/YOLO/tables/yolo_history_long.csv)           | YOLO training-history extraction                   |
| [`yolo_preview_inventory.csv`](./STATS/YOLO/tables/yolo_preview_inventory.csv) | YOLO qualitative image inventory                   |

---

## Artifact Map

```text
ForearmUS/
│
├── run_uzi_experiments.py
│   └── Main experiment runner
│
├── launch_FULL_SIDELOAD_SAFE_CORE_THEN_YOLO.sh
│   └── Full semantic-segmentation + YOLO execution plan
│
├── collect_uzi_stats.py
│   └── Aggregates experiment outputs into STATS/
│
├── make_uzi_wow_plots.py
│   └── Generates styled semantic-segmentation figures
│
├── make_uzi_qualitative_atlas.py
│   └── Builds qualitative method and sample comparisons
│
├── build_yolo_wow_report.py
│   └── Builds YOLO-specific metrics and qualitative reports
│
├── coco_data/
│   ├── result.json
│   └── images/
│       └── Deterministic 100-image repository subset
│
├── runs_FULL_SIDELOAD_SAFE/
│   └── Experiment outputs, summaries, histories, and previews
│
├── logs_runs/
│   └── Execution logs
│
└── STATS/
    ├── plots_wow/
    ├── QUALITATIVE/
    ├── YOLO/
    ├── tables/
    └── PDF reports
```

---

## Quick Start

```bash
git clone git@github.com:cataug/ForearmUS.git
cd ForearmUS
```

Inspect available experiment options:

```bash
python run_uzi_experiments.py --help
```

Inspect the project environment and launch logic:

```bash
sed -n '1,240p' env_uzi.sh
sed -n '1,260p' launch_FULL_SIDELOAD_SAFE_CORE_THEN_YOLO.sh
```

Rebuild the semantic-segmentation statistics and visual reports:

```bash
python collect_uzi_stats.py \
  --root "$(pwd)" \
  --out "$(pwd)/STATS"

python make_uzi_wow_plots.py
python make_uzi_qualitative_atlas.py
```

Rebuild the YOLO-specific reports:

```bash
python build_yolo_wow_report.py
```

---

## Interpretation Guardrails

> [!CAUTION]
> The repository preserves outputs exactly as produced by the experiment scripts.
> Presence of a number in a CSV or graph does not automatically make it a final paper claim.

* **Do not compare semantic Dice and YOLO mask mAP directly.** They measure different tasks and scoring procedures.
* **Read YOLO status fields before using a run as a final result.** Some pilot entries may contain recovered validation metrics after a non-zero process exit.
* **Treat oracle-style outputs as diagnostics only.** They are not comparable learned baselines.
* **Interpret `series` and `pseudo_person` as configured partition labels.** Do not claim patient- or subject-independent generalization without validating the underlying grouping metadata.
* **Use repeated seeds for final statistical claims.** Single-seed runs are useful for screening and debugging, not for robust uncertainty estimates.
* **Inspect qualitative predictions alongside scores.** High overlap can still conceal boundary leakage, fragmented structures, or implausible anatomy.

---

## Data Policy

The repository intentionally includes a deterministic **100-image sample** from `coco_data/images` for inspection and code validation.

The complete raw image collection, archives, local environments, and files beyond ordinary GitHub limits are not stored here.

| Resource                                                             | Description                                   |
| -------------------------------------------------------------------- | --------------------------------------------- |
| [`COCO_IMAGE_SAMPLE_MANIFEST.csv`](./COCO_IMAGE_SAMPLE_MANIFEST.csv) | Exact selected image paths, sizes, and hashes |
| [`DATASET_SUBSET_NOTICE.md`](./DATASET_SUBSET_NOTICE.md)             | Repository data policy                        |
| [`GIT_SPLIT_PUSH_OMITTED.tsv`](./GIT_SPLIT_PUSH_OMITTED.tsv)         | Files omitted from Git publishing             |
| [`GIT_SAMPLE_IMAGES.txt`](./GIT_SAMPLE_IMAGES.txt)                   | Deterministic raw-image subset list           |

> [!WARNING]
> Before adding any new medical data, verify that publication, redistribution, and de-identification conditions are satisfied.

---

## Reproducibility Checklist

* [x] Main experiment runner included
* [x] Launch scripts included
* [x] Raw and canonical metrics tables included
* [x] Epoch-level histories included
* [x] Execution logs included
* [x] Styled PNG/PDF reports included
* [x] Qualitative outputs included
* [x] YOLO-specific reports separated from semantic-segmentation reports
* [x] File-structure audit included
* [x] Deterministic image-subset manifest included

---

