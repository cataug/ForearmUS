# UZI Statistics Summary

Generated: `2026-07-06 07:55:56`
Root: `/home/tahiti/uzi`

## Inventory

- Run roots scanned: **8**
- Raw result rows: **499**
- Canonical result rows: **169**
- Training-history rows: **2331**
- History files: **135**

## Canonical status counts

- `ok`: **161**
- `failed`: **8**

## Top paper-safe models: all7 / series / main

| Rank | Model | Macro Dice |
|---:|---|---:|
| 1 | segformer_b0 | 0.9318 |
| 2 | segformer_b1 | 0.9316 |
| 3 | dinov2_small | 0.9224 |
| 4 | dinov2_base | 0.9218 |
| 5 | unet_resnet34 | 0.9200 |
| 6 | tinyunet | 0.9096 |
| 7 | tinyunet_big | 0.9073 |
| 8 | temporal_tinyunet | 0.9043 |
| 9 | adv_tinyunet | 0.9010 |
| 10 | clipseg_zero | 0.5691 |

## Protocol note

Models whose name contains `bbox_oracle`, `mask_refiner`, or `oracle` are retained in all raw tables but excluded from paper-safe figures. They should be reviewed manually before being treated as fair baselines.

## Main outputs

- `UZI_STATISTICS_REPORT.pdf` — multi-page report
- `plots/` — each figure as both PNG and PDF
- `tables/canonical_results.csv` — one preferred row per completed experiment
- `tables/paper_safe_results.csv` — filtered analysis table
- `tables/all_history_long.csv` — all epoch-level logs
- `tables/history_summary.csv` — best/latest epoch statistics
