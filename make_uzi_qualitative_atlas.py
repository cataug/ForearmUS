#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle


# ============================================================
# STYLE
# ============================================================

BG = "#F5F1F7"
PANEL = "#FFFCFF"
INK = "#201A2D"
MUTED = "#6B6472"
WHITE = "#FFFFFF"

FAMILY_COLORS = {
    "SegFormer": "#6D3A9C",
    "ResNet U-Net": "#D1495B",
    "DINOv2": "#008A8A",
    "Tiny U-Net": "#E59F27",
    "CLIPSeg": "#E86A33",
    "Temporal": "#3C5A99",
    "Adversarial": "#A61E4D",
    "YOLO": "#5B7F39",
    "Other": "#6C757D",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 18,
    "axes.titlesize": 28,
    "axes.labelsize": 21,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "savefig.dpi": 320,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

MODEL_DIR_RE = re.compile(
    r"^(?P<model>.+?)__labels-(?P<label_mode>.+?)__split-(?P<split>.+?)__size-(?P<img_size>\d+)__seed-(?P<seed>\d+)$"
)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

PREVIEW_HINTS = (
    "preview",
    "qualitative",
    "qual",
    "visual",
    "prediction",
    "pred",
    "sample",
    "overlay",
    "result",
    "test",
)

EXCLUDE_HINTS = (
    "confusion",
    "curve",
    "learning",
    "loss",
    "batch",
    "label.jpg",
    "labels.jpg",
    "events.out",
    "results.png",
    "f1_curve",
    "pr_curve",
    "precision_curve",
    "recall_curve",
)

DEFAULT_METHOD_ORDER = [
    "tinyunet",
    "tinyunet_big",
    "unet_resnet34",
    "segformer_b0",
    "segformer_b1",
    "dinov2_small",
    "dinov2_base",
    "clipseg_zero",
    "adv_tinyunet",
    "temporal_tinyunet",
    "yolo11n",
    "yolo11s",
    "yolov8n",
    "yolov8s",
]


# ============================================================
# UTILS
# ============================================================

def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text)).strip("_")


def natural_key(path: Path):
    return [
        int(x) if x.isdigit() else x.lower()
        for x in re.split(r"(\d+)", str(path))
    ]


def family_of(model: str) -> str:
    x = str(model).lower()

    if "segformer" in x:
        return "SegFormer"
    if "resnet" in x or "unet_resnet" in x:
        return "ResNet U-Net"
    if "dino" in x:
        return "DINOv2"
    if "clipseg" in x:
        return "CLIPSeg"
    if "temporal" in x:
        return "Temporal"
    if "adv_" in x or "adversarial" in x:
        return "Adversarial"
    if "yolo" in x:
        return "YOLO"
    if "tinyunet" in x:
        return "Tiny U-Net"

    return "Other"


def color_of(model: str) -> str:
    return FAMILY_COLORS[family_of(model)]


def is_oracle(model: str) -> bool:
    x = str(model).lower()
    return any(token in x for token in ("bbox_oracle", "mask_refiner", "oracle"))


def parse_model_dir(model_dir: Path) -> dict | None:
    m = MODEL_DIR_RE.match(model_dir.name)

    if not m:
        return None

    d = m.groupdict()
    d["img_size"] = int(d["img_size"])
    d["seed"] = int(d["seed"])
    d["model_dir"] = str(model_dir)
    d["run_group"] = model_dir.parent.name

    return d


def read_csv_safely(path: Path) -> pd.DataFrame:
    if path is None or not path.exists():
        return pd.DataFrame()

    for kwargs in ({}, {"encoding": "utf-8"}, {"encoding": "latin1"}):
        try:
            return pd.read_csv(path, **kwargs)
        except Exception:
            pass

    return pd.DataFrame()


def choose_metric(df: pd.DataFrame) -> str | None:
    for col in [
        "dice_macro",
        "macro_dice",
        "mean_dice",
        "dice_mean",
        "val_dice_macro",
        "val_dice",
    ]:
        if col in df.columns:
            values = pd.to_numeric(df[col], errors="coerce")
            if values.notna().any():
                return col

    return None


def preview_sample_key(path: Path, slot: int) -> str:
    stem = path.stem.lower()

    stem = re.sub(
        r"(preview|qualitative|visualization|visual|prediction|pred|result|sample|image|test|mask|overlay|panel|figure|fig)",
        " ",
        stem,
    )

    stem = re.sub(r"[^a-z0-9]+", " ", stem).strip()
    nums = re.findall(r"\d+", stem)

    if nums:
        return "sample_" + "_".join(nums[-2:])

    if stem:
        return "sample_" + safe_name(stem)

    return f"slot_{slot:03d}"


def image_quality_score(path: Path) -> float:
    """
    Prefer broad composite panels over tiny artifacts / masks.
    """
    try:
        with Image.open(path) as im:
            w, h = im.size
        ratio = w / max(h, 1)
        area = w * h
    except Exception:
        return -1e9

    text = str(path).lower()

    bonus = 0.0
    if "preview" in text:
        bonus += 20000
    if "qual" in text:
        bonus += 15000
    if "pred" in text:
        bonus += 10000

    # Wide images usually contain Input | GT | Prediction.
    return bonus + area * 0.00001 + ratio * 1000


def find_preview_images(model_dir: Path) -> list[Path]:
    candidates = []

    for p in model_dir.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue

        try:
            rel = p.relative_to(model_dir)
        except Exception:
            continue

        if len(rel.parts) > 6:
            continue

        low = str(rel).lower()

        if any(token in low for token in EXCLUDE_HINTS):
            continue

        if any(token in low for token in PREVIEW_HINTS):
            candidates.append(p)

    # Fallback: if no explicit preview paths were found,
    # use remaining images under the model folder.
    if not candidates:
        for p in model_dir.rglob("*"):
            if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
                continue

            try:
                rel = p.relative_to(model_dir)
            except Exception:
                continue

            if len(rel.parts) > 5:
                continue

            low = str(rel).lower()

            if any(token in low for token in EXCLUDE_HINTS):
                continue

            candidates.append(p)

    return sorted(set(candidates), key=natural_key)


def make_one_file_per_key(files: list[Path]) -> dict[str, Path]:
    grouped = defaultdict(list)

    for i, f in enumerate(files):
        grouped[preview_sample_key(f, i)].append(f)

    out = {}

    for key, paths in grouped.items():
        out[key] = max(paths, key=image_quality_score)

    return out


def draw_tile(ax, image_path: Path | None, model: str, score: float | None, metric_name: str):
    ax.set_facecolor(PANEL)
    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_visible(False)

    border = color_of(model)

    if image_path is None:
        ax.text(
            0.5,
            0.5,
            "Preview not found",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=20,
            color=MUTED,
            bbox=dict(
                boxstyle="round,pad=0.45",
                facecolor=WHITE,
                edgecolor=border,
                linewidth=2,
            ),
        )
    else:
        try:
            with Image.open(image_path) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                ax.imshow(im)
        except Exception as e:
            ax.text(
                0.5,
                0.5,
                f"Cannot load image\n{e}",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=16,
                color=INK,
            )

    ax.add_patch(
        Rectangle(
            (0.005, 0.005),
            0.99,
            0.99,
            transform=ax.transAxes,
            fill=False,
            linewidth=3.0,
            edgecolor=border,
            zorder=20,
        )
    )

    title = f"{model}\n{family_of(model)}"

    if score is not None and np.isfinite(score):
        title += f"\n{metric_name}: {score:.4f}"

    ax.text(
        0.022,
        0.975,
        title,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=15,
        fontweight="bold",
        color=INK,
        bbox=dict(
            boxstyle="round,pad=0.36,rounding_size=0.12",
            facecolor=WHITE,
            edgecolor=border,
            linewidth=1.8,
            alpha=0.98,
        ),
        zorder=25,
    )

    if image_path is not None:
        ax.text(
            0.02,
            0.02,
            image_path.name,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=10,
            color=INK,
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor=WHITE,
                edgecolor=INK,
                linewidth=0.8,
                alpha=0.90,
            ),
            zorder=25,
        )


def export_figure(fig, name: str, out_dir: Path, report: PdfPages, manifest: list[dict]):
    png = out_dir / f"{name}.png"
    pdf = out_dir / f"{name}.pdf"

    fig.savefig(png, dpi=320, bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(pdf, bbox_inches="tight", facecolor=fig.get_facecolor())
    report.savefig(fig, bbox_inches="tight", facecolor=fig.get_facecolor())

    manifest.append({
        "figure": name,
        "png": str(png),
        "pdf": str(pdf),
        "created_at": now(),
    })

    plt.close(fig)


def render_page(
    title: str,
    subtitle: str,
    items: list[dict],
    name: str,
    out_dir: Path,
    report: PdfPages,
    manifest: list[dict],
    columns: int,
    metric_name: str,
):
    if not items:
        return

    ncols = min(columns, len(items))
    nrows = math.ceil(len(items) / ncols)

    fig_w = ncols * 6.2
    fig_h = nrows * 4.8 + 1.9

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(fig_w, fig_h),
        squeeze=False,
        constrained_layout=False,
    )

    fig.patch.set_facecolor(BG)

    fig.suptitle(
        title,
        x=0.02,
        y=0.985,
        ha="left",
        va="top",
        fontsize=30,
        fontweight="bold",
        color=INK,
    )

    fig.text(
        0.02,
        0.944,
        subtitle,
        ha="left",
        va="top",
        fontsize=16,
        color=MUTED,
    )

    for ax, item in zip(axes.ravel(), items):
        draw_tile(
            ax=ax,
            image_path=item.get("image_path"),
            model=item["model"],
            score=item.get("score"),
            metric_name=metric_name,
        )

    for ax in axes.ravel()[len(items):]:
        ax.set_axis_off()

    fig.text(
        0.02,
        0.012,
        "Every panel is a real image saved by the corresponding completed experiment. "
        "No synthetic prediction was generated by this atlas.",
        ha="left",
        va="bottom",
        fontsize=13,
        color=MUTED,
    )

    fig.subplots_adjust(
        left=0.02,
        right=0.985,
        top=0.90,
        bottom=0.055,
        wspace=0.055,
        hspace=0.10,
    )

    export_figure(fig, name, out_dir, report, manifest)


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--root", default="/home/tahiti/uzi")
    parser.add_argument("--run-root", default="runs_FULL_SIDELOAD_SAFE")
    parser.add_argument("--run-group", default="all7_series_main")
    parser.add_argument("--label-mode", default="all7")
    parser.add_argument("--split", default="series")

    parser.add_argument("--max-methods", type=int, default=10)
    parser.add_argument("--max-samples", type=int, default=5)
    parser.add_argument("--columns", type=int, default=3)

    parser.add_argument("--include-oracles", action="store_true")
    parser.add_argument("--models", default="")

    args = parser.parse_args()

    root = Path(args.root).resolve()
    run_root = root / args.run_root

    out_root = root / "STATS" / "QUALITATIVE"
    pages_dir = out_root / "pages"
    tables_dir = out_root / "tables"

    pages_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    for f in pages_dir.glob("*"):
        if f.is_file():
            f.unlink()

    print("=" * 84)
    print("UZI QUALITATIVE ATLAS")
    print("time:", now())
    print("root:", root)
    print("run root:", run_root)
    print("run group:", args.run_group)
    print("label mode:", args.label_mode)
    print("split:", args.split)
    print("=" * 84)

    if not run_root.exists():
        raise SystemExit(f"Run root not found: {run_root}")

    # --------------------------------------------------------
    # Read completed numerical results for labels.
    # --------------------------------------------------------

    stats_tables = root / "STATS" / "tables"

    result_file = None
    for candidate in [
        stats_tables / "paper_safe_results.csv",
        stats_tables / "canonical_results.csv",
        stats_tables / "all_raw_results.csv",
    ]:
        if candidate.exists():
            result_file = candidate
            break

    results = read_csv_safely(result_file)
    metric = choose_metric(results) if len(results) else None
    metric_label = "Macro Dice"

    if len(results):
        for col in ["model", "run_group", "label_mode", "split"]:
            if col not in results.columns:
                results[col] = ""

        if "status_norm" in results.columns:
            results = results[
                results["status_norm"].astype(str).str.lower().isin(["ok", "done", "complete"])
            ].copy()

        if "source_type" in results.columns:
            test = results[results["source_type"].astype(str).eq("test_metrics")].copy()
            if len(test):
                results = test

    # --------------------------------------------------------
    # Discover actual preview files.
    # --------------------------------------------------------

    discovered_rows = []
    model_records = []

    for model_dir in sorted(run_root.rglob("*__labels-*__split-*__size-*__seed-*")):
        if not model_dir.is_dir():
            continue

        meta = parse_model_dir(model_dir)

        if meta is None:
            continue

        if args.run_group != "auto" and meta["run_group"] != args.run_group:
            continue

        if args.label_mode != "auto" and meta["label_mode"] != args.label_mode:
            continue

        if args.split != "auto" and meta["split"] != args.split:
            continue

        if not args.include_oracles and is_oracle(meta["model"]):
            continue

        files = find_preview_images(model_dir)
        per_key = make_one_file_per_key(files)

        for slot, f in enumerate(files):
            discovered_rows.append({
                **meta,
                "slot": slot,
                "sample_key": preview_sample_key(f, slot),
                "path": str(f),
                "exists": f.exists(),
                "score": image_quality_score(f),
            })

        if per_key:
            model_records.append({
                **meta,
                "preview_count": len(per_key),
                "preview_map": per_key,
            })

    discovery = pd.DataFrame(discovered_rows)
    discovery_path = tables_dir / "preview_discovery.csv"
    discovery.to_csv(discovery_path, index=False)

    if not model_records:
        txt = out_root / "NO_PREVIEWS_FOUND.txt"
        txt.write_text(
            "No usable preview images were found.\n\n"
            f"Scanned: {run_root}\n"
            f"run_group={args.run_group}\n"
            f"label_mode={args.label_mode}\n"
            f"split={args.split}\n\n"
            "Inspect preview_discovery.csv and run:\n"
            f"find {run_root} -type f \\( -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' \\) | head -100\n",
            encoding="utf-8",
        )

        print("No preview images found.")
        print("Diagnostic:", txt)
        print("Discovery table:", discovery_path)
        return

    # --------------------------------------------------------
    # Score lookup.
    # --------------------------------------------------------

    def get_model_score(meta: dict) -> float | None:
        if results.empty or metric is None:
            return None

        x = results.copy()
        x[metric] = pd.to_numeric(x[metric], errors="coerce")

        exact = x[
            (x["model"].astype(str) == str(meta["model"]))
            & (x["run_group"].astype(str) == str(meta["run_group"]))
            & (x["label_mode"].astype(str) == str(meta["label_mode"]))
            & (x["split"].astype(str) == str(meta["split"]))
        ].copy()

        if exact.empty:
            exact = x[
                (x["model"].astype(str) == str(meta["model"]))
                & (x["label_mode"].astype(str) == str(meta["label_mode"]))
                & (x["split"].astype(str) == str(meta["split"]))
            ].copy()

        values = pd.to_numeric(exact.get(metric, pd.Series(dtype=float)), errors="coerce").dropna()

        if len(values):
            return float(values.mean())

        return None

    for rec in model_records:
        rec["metric"] = get_model_score(rec)

    # --------------------------------------------------------
    # Select models.
    # --------------------------------------------------------

    requested = [
        x.strip()
        for x in args.models.split(",")
        if x.strip()
    ]

    record_by_model = {r["model"]: r for r in model_records}

    selected = []

    if requested:
        for model in requested:
            if model in record_by_model:
                selected.append(record_by_model[model])
    else:
        for model in DEFAULT_METHOD_ORDER:
            if model in record_by_model:
                selected.append(record_by_model[model])

        remaining = [
            r for r in model_records
            if r["model"] not in {z["model"] for z in selected}
        ]

        remaining = sorted(
            remaining,
            key=lambda r: (
                r["metric"] is None,
                -(r["metric"] if r["metric"] is not None else -999),
                r["model"],
            ),
        )

        selected.extend(remaining)

    selected = selected[:args.max_methods]

    selected_table = pd.DataFrame([{
        "model": r["model"],
        "family": family_of(r["model"]),
        "metric": r["metric"],
        "preview_count": r["preview_count"],
        "run_group": r["run_group"],
        "label_mode": r["label_mode"],
        "split": r["split"],
        "model_dir": r["model_dir"],
    } for r in selected])

    selected_table.to_csv(tables_dir / "selected_methods.csv", index=False)

    if not selected:
        raise SystemExit("No selected methods with preview images.")

    # --------------------------------------------------------
    # Find common samples by filename-derived keys.
    # --------------------------------------------------------

    coverage = defaultdict(list)

    for rec in selected:
        for key in rec["preview_map"]:
            coverage[key].append(rec["model"])

    common_keys = sorted(
        coverage,
        key=lambda k: (-len(coverage[k]), natural_key(Path(k))),
    )

    # Prefer sample keys shown by at least half the methods.
    min_coverage = max(2, math.ceil(len(selected) * 0.5))

    aligned_keys = [
        k for k in common_keys
        if len(coverage[k]) >= min_coverage
    ][:args.max_samples]

    alignment_mode = "filename-derived sample key"

    # If files cannot be matched by names, fall back to preview order.
    if not aligned_keys:
        alignment_mode = "preview-slot fallback"
        max_common_slots = min(len(r["preview_map"]) for r in selected)
        aligned_keys = [f"slot_{i:03d}" for i in range(min(args.max_samples, max_common_slots))]

        for rec in selected:
            ordered = sorted(rec["preview_map"].values(), key=natural_key)
            rec["preview_map"] = {
                f"slot_{i:03d}": p
                for i, p in enumerate(ordered)
            }

    alignment_rows = []

    for key in aligned_keys:
        for rec in selected:
            path = rec["preview_map"].get(key)

            alignment_rows.append({
                "sample_key": key,
                "model": rec["model"],
                "family": family_of(rec["model"]),
                "has_preview": path is not None,
                "preview_path": str(path) if path else "",
                "metric": rec["metric"],
                "alignment_mode": alignment_mode,
            })

    pd.DataFrame(alignment_rows).to_csv(
        tables_dir / "sample_alignment.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Render atlas.
    # --------------------------------------------------------

    report_path = out_root / "UZI_QUALITATIVE_ATLAS.pdf"
    manifest = []

    with PdfPages(report_path) as report:
        # Page 1: method overview on same first aligned sample.
        if aligned_keys:
            key = aligned_keys[0]

            items = [{
                "model": rec["model"],
                "score": rec["metric"],
                "image_path": rec["preview_map"].get(key),
            } for rec in selected]

            render_page(
                title="Qualitative method overview",
                subtitle=(
                    f"Sample: {key} • alignment: {alignment_mode} • "
                    "Each tile is the model's original saved preview."
                ),
                items=items,
                name="00_method_overview",
                out_dir=pages_dir,
                report=report,
                manifest=manifest,
                columns=args.columns,
                metric_name=metric_label,
            )

        # Pages: same test sample across all methods.
        for page_idx, key in enumerate(aligned_keys, start=1):
            items = [{
                "model": rec["model"],
                "score": rec["metric"],
                "image_path": rec["preview_map"].get(key),
            } for rec in selected]

            render_page(
                title=f"Same-sample comparison #{page_idx}",
                subtitle=(
                    f"Sample: {key} • alignment: {alignment_mode} • "
                    "Large panels preserve the visual output generated by every method."
                ),
                items=items,
                name=f"01_same_sample_{page_idx:02d}_{safe_name(key)}",
                out_dir=pages_dir,
                report=report,
                manifest=manifest,
                columns=args.columns,
                metric_name=metric_label,
            )

        # Pages: one method through several images.
        for rec in selected:
            keys_for_model = [
                key for key in aligned_keys
                if key in rec["preview_map"]
            ]

            if not keys_for_model:
                keys_for_model = list(rec["preview_map"].keys())[:args.max_samples]

            items = [{
                "model": rec["model"],
                "score": rec["metric"],
                "image_path": rec["preview_map"].get(key),
            } for key in keys_for_model]

            render_page(
                title=f"Visual storyboard: {rec['model']}",
                subtitle=(
                    f"{family_of(rec['model'])} • {len(items)} saved predictions • "
                    "One method across multiple evaluation images."
                ),
                items=items,
                name=f"02_story_{safe_name(rec['model'])}",
                out_dir=pages_dir,
                report=report,
                manifest=manifest,
                columns=min(args.columns, max(1, len(items))),
                metric_name=metric_label,
            )

    manifest_df = pd.DataFrame(manifest)
    manifest_df.to_csv(tables_dir / "qualitative_pages_manifest.csv", index=False)

    # --------------------------------------------------------
    # README
    # --------------------------------------------------------

    readme = []
    readme.append("# UZI Qualitative Atlas")
    readme.append("")
    readme.append(f"Generated: `{now()}`")
    readme.append(f"Run root: `{run_root}`")
    readme.append(f"Run group: `{args.run_group}`")
    readme.append(f"Label mode: `{args.label_mode}`")
    readme.append(f"Split: `{args.split}`")
    readme.append(f"Alignment mode: `{alignment_mode}`")
    readme.append("")
    readme.append("## What these figures show")
    readme.append("")
    readme.append(
        "Every tile is an image saved by the completed experiment itself. "
        "This script does not create artificial masks or fabricate prediction overlays."
    )
    readme.append("")
    readme.append("## Main outputs")
    readme.append("")
    readme.append("- `UZI_QUALITATIVE_ATLAS.pdf` — all visual pages in one PDF")
    readme.append("- `pages/` — each page in both PNG and PDF")
    readme.append("- `tables/preview_discovery.csv` — every discovered prediction/preview file")
    readme.append("- `tables/sample_alignment.csv` — actual image-to-method mapping")
    readme.append("- `tables/selected_methods.csv` — included methods and their metric labels")
    readme.append("")
    readme.append("## Important note")
    readme.append("")
    readme.append(
        "Oracle-style methods (`bbox_oracle`, `mask_refiner`) are excluded by default. "
        "Use `--include-oracles` only for appendix or diagnostic material."
    )

    (out_root / "README.md").write_text("\n".join(readme), encoding="utf-8")

    archive = out_root / f"UZI_QUALITATIVE_ATLAS_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    shutil.copy2(report_path, archive)

    print()
    print("=" * 84)
    print("DONE")
    print("PDF atlas:", report_path)
    print("Pages:", pages_dir)
    print("Discovery:", discovery_path)
    print("Selected:", tables_dir / "selected_methods.csv")
    print("Alignment:", tables_dir / "sample_alignment.csv")
    print("=" * 84)


if __name__ == "__main__":
    main()
