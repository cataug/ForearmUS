# UZI Qualitative Atlas

Generated: `2026-07-06 08:30:33`
Run root: `/home/tahiti/uzi/runs_FULL_SIDELOAD_SAFE`
Run group: `all7_series_main`
Label mode: `all7`
Split: `series`
Alignment mode: `filename-derived sample key`

## What these figures show

Every tile is an image saved by the completed experiment itself. This script does not create artificial masks or fabricate prediction overlays.

## Main outputs

- `UZI_QUALITATIVE_ATLAS.pdf` — all visual pages in one PDF
- `pages/` — each page in both PNG and PDF
- `tables/preview_discovery.csv` — every discovered prediction/preview file
- `tables/sample_alignment.csv` — actual image-to-method mapping
- `tables/selected_methods.csv` — included methods and their metric labels

## Important note

Oracle-style methods (`bbox_oracle`, `mask_refiner`) are excluded by default. Use `--include-oracles` only for appendix or diagnostic material.