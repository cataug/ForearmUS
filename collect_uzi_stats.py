#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


# ============================================================
# CONFIG
# ============================================================

FONT = "DejaVu Sans"

plt.rcParams.update({
    "font.family": FONT,
    "font.size": 15,
    "axes.titlesize": 24,
    "axes.labelsize": 18,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 12,
    "figure.titlesize": 26,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "savefig.dpi": 260,
})

MODEL_DIR_RE = re.compile(
    r"^(?P<model>.+?)__labels-(?P<label_mode>.+?)__split-(?P<split>.+?)__size-(?P<img_size>\d+)__seed-(?P<seed>\d+)$"
)

ORACLE_TOKENS = (
    "bbox_oracle",
    "mask_refiner",
    "oracle",
)

PREFERRED_METRICS = [
    "dice_macro",
    "macro_dice",
    "mean_dice",
    "dice_mean",
    "val_dice_macro",
    "val_dice",
]


# ============================================================
# HELPERS
# ============================================================

def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def safe_read_csv(path: Path) -> pd.DataFrame | None:
    attempts = [
        {},
        {"encoding": "utf-8"},
        {"encoding": "utf-8", "encoding_errors": "replace"},
        {"encoding": "latin1"},
    ]

    for kwargs in attempts:
        try:
            df = pd.read_csv(path, **kwargs)
            if len(df.columns) == 0:
                return None
            return df
        except pd.errors.EmptyDataError:
            return None
        except Exception:
            continue

    print(f"[WARN] Could not read CSV: {path}", file=sys.stderr)
    return None


def numericize_metrics(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    protected = {
        "model", "status", "error", "source_file", "source_type",
        "run_group", "run_root", "label_mode", "split", "seed",
        "img_size", "model_dir",
    }

    for col in df.columns:
        low = str(col).lower()
        if col in protected:
            continue
        if (
            low == "epoch"
            or "loss" in low
            or "dice" in low
            or "iou" in low
            or "map" in low
            or "precision" in low
            or "recall" in low
            or "fps" in low
            or "time" in low
        ):
            try:
                converted = pd.to_numeric(df[col], errors="raise")
                df[col] = converted
            except (ValueError, TypeError):
                pass

    return df


def find_run_root(path: Path) -> Path | None:
    candidates = [path.parent] + list(path.parents)
    for parent in candidates:
        if parent.name.startswith("runs_"):
            return parent
    return None


def parse_model_meta(path: Path) -> dict:
    candidates = [path.parent] + list(path.parents)

    for candidate in candidates:
        m = MODEL_DIR_RE.match(candidate.name)
        if m:
            d = m.groupdict()
            d["img_size"] = int(d["img_size"])
            d["seed"] = int(d["seed"])
            d["model_dir"] = str(candidate)
            d["run_group"] = candidate.parent.name
            root = find_run_root(candidate)
            d["run_root"] = str(root) if root else ""
            return d

    return {
        "model": None,
        "label_mode": None,
        "split": None,
        "img_size": None,
        "seed": None,
        "model_dir": None,
        "run_group": path.parent.name,
        "run_root": str(find_run_root(path) or ""),
    }


def parse_summary_meta(path: Path) -> dict:
    text = path.stem.lower()

    label_mode = None
    for candidate in ["muscle_union", "muscles4", "all7"]:
        if candidate in text:
            label_mode = candidate
            break

    split = None
    if "pseudo_person" in text:
        split = "pseudo_person"
    elif "series" in text:
        split = "series"

    seed_match = re.search(r"seed[_-]?(\d+)", text)
    seed = int(seed_match.group(1)) if seed_match else None

    root = find_run_root(path)

    return {
        "model": None,
        "label_mode": label_mode,
        "split": split,
        "img_size": None,
        "seed": seed,
        "model_dir": None,
        "run_group": path.parent.name,
        "run_root": str(root) if root else "",
    }


def apply_meta(df: pd.DataFrame, meta: dict) -> pd.DataFrame:
    out = df.copy()

    for key, value in meta.items():
        if key not in out.columns:
            out[key] = value
        elif value is not None:
            out[key] = out[key].replace("", np.nan).fillna(value)

    return out


def first_metric_column(df: pd.DataFrame, preferred=None) -> str | None:
    if preferred is None:
        preferred = PREFERRED_METRICS

    for col in preferred:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce")
            if vals.notna().any():
                return col

    return None


def normalize_status(value) -> str:
    if pd.isna(value):
        return "ok"

    text = str(value).strip().lower()

    if text in {"", "nan", "none"}:
        return "ok"
    if "fail" in text or "error" in text:
        return "failed"
    if "run" in text:
        return "running"
    if "ok" in text or "done" in text or "complete" in text:
        return "ok"

    return text


def is_oracle_model(model) -> bool:
    text = str(model).lower()
    return any(token in text for token in ORACLE_TOKENS)


def safe_name(text: str) -> str:
    text = str(text)
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return text.strip("_")


def canonical_key_frame(df: pd.DataFrame) -> pd.Series:
    cols = ["run_group", "model", "label_mode", "split", "img_size", "seed"]
    parts = []

    for col in cols:
        if col not in df.columns:
            parts.append(pd.Series([""] * len(df), index=df.index))
        else:
            parts.append(df[col].fillna("").astype(str))

    key = parts[0]
    for part in parts[1:]:
        key = key + "||" + part

    return key


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def save_figure(fig, stem: str, plot_dir: Path, report: PdfPages, manifest: list[dict]):
    png = plot_dir / f"{stem}.png"
    pdf = plot_dir / f"{stem}.pdf"

    fig.savefig(png, dpi=260, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    report.savefig(fig, bbox_inches="tight")

    manifest.append({
        "plot": stem,
        "png": str(png),
        "pdf": str(pdf),
        "created_at": now_str(),
    })

    plt.close(fig)


def add_bar_labels(ax, values, orientation="h"):
    values = list(values)

    if not values:
        return

    max_abs = max(max(abs(float(v)) for v in values if pd.notna(v)), 1e-6)

    if orientation == "h":
        for patch, value in zip(ax.patches, values):
            if pd.isna(value):
                continue
            x = patch.get_width()
            y = patch.get_y() + patch.get_height() / 2
            shift = 0.01 * max_abs if x >= 0 else -0.01 * max_abs
            ha = "left" if x >= 0 else "right"
            ax.text(x + shift, y, f"{float(value):.4f}", va="center", ha=ha, fontsize=12)
    else:
        for patch, value in zip(ax.patches, values):
            if pd.isna(value):
                continue
            x = patch.get_x() + patch.get_width() / 2
            y = patch.get_height()
            ax.text(x, y, f"{float(value):.4f}", va="bottom", ha="center", fontsize=11)


def plot_placeholder(title: str, message: str, stem: str, plot_dir: Path, report: PdfPages, manifest: list[dict]):
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.axis("off")
    ax.text(
        0.5, 0.58, title,
        ha="center", va="center",
        fontsize=27, fontweight="bold",
        transform=ax.transAxes,
    )
    ax.text(
        0.5, 0.42, message,
        ha="center", va="center",
        fontsize=17,
        transform=ax.transAxes,
    )
    save_figure(fig, stem, plot_dir, report, manifest)


# ============================================================
# PLOTS
# ============================================================

def plot_status_overview(canonical, history_summary, plot_dir, report, manifest):
    completed = int(((canonical["status_norm"] == "ok") & (canonical["source_type"] == "test_metrics")).sum())
    failed = int((canonical["status_norm"] == "failed").sum())

    active = 0
    if len(history_summary):
        cutoff = datetime.now() - timedelta(minutes=25)
        recent = history_summary[
            pd.to_datetime(history_summary["mtime"], errors="coerce") >= cutoff
        ]
        active = len(recent)

    data = pd.DataFrame({
        "status": ["Completed test evaluations", "Failed evaluations", "Recently updating histories"],
        "count": [completed, failed, active],
    })

    fig, ax = plt.subplots(figsize=(13, 7))
    ax.bar(data["status"], data["count"])
    ax.set_title("UZI experiment status overview", pad=18, fontweight="bold")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=12)
    add_bar_labels(ax, data["count"], orientation="v")
    save_figure(fig, "01_status_overview", plot_dir, report, manifest)


def plot_leaderboard(df, metric, title, stem, plot_dir, report, manifest, top_n=18):
    if metric is None or metric not in df.columns:
        plot_placeholder(title, "No compatible metric column found.", stem, plot_dir, report, manifest)
        return

    x = df.copy()
    x[metric] = pd.to_numeric(x[metric], errors="coerce")
    x = x.dropna(subset=[metric])

    if len(x) == 0:
        plot_placeholder(title, "No scored experiments found.", stem, plot_dir, report, manifest)
        return

    agg = (
        x.groupby("model", as_index=False)[metric]
        .mean()
        .sort_values(metric, ascending=False)
        .head(top_n)
        .sort_values(metric, ascending=True)
    )

    fig_h = max(7, 0.52 * len(agg) + 2)
    fig, ax = plt.subplots(figsize=(15, fig_h))
    ax.barh(agg["model"], agg[metric])
    ax.set_title(title, pad=18, fontweight="bold")
    ax.set_xlabel(metric.replace("_", " ").title())
    ax.set_xlim(left=max(0, float(agg[metric].min()) - 0.05), right=min(1.03, float(agg[metric].max()) + 0.05))
    add_bar_labels(ax, agg[metric], orientation="h")
    save_figure(fig, stem, plot_dir, report, manifest)


def plot_heatmap(df, metric, title, stem, plot_dir, report, manifest, top_n=14):
    if metric is None or metric not in df.columns:
        plot_placeholder(title, "No compatible metric column found.", stem, plot_dir, report, manifest)
        return

    x = df.copy()
    x[metric] = pd.to_numeric(x[metric], errors="coerce")
    x = x.dropna(subset=[metric])

    if len(x) == 0:
        plot_placeholder(title, "No scored experiments found.", stem, plot_dir, report, manifest)
        return

    x["condition"] = x["label_mode"].fillna("unknown") + "\n" + x["split"].fillna("unknown")

    pivot = x.pivot_table(
        index="model",
        columns="condition",
        values=metric,
        aggfunc="mean",
    )

    pivot["__mean__"] = pivot.mean(axis=1)
    pivot = pivot.sort_values("__mean__", ascending=False).drop(columns="__mean__").head(top_n)

    if pivot.empty:
        plot_placeholder(title, "Not enough complete condition data.", stem, plot_dir, report, manifest)
        return

    fig_w = max(13, 2.3 * len(pivot.columns))
    fig_h = max(7, 0.65 * len(pivot.index) + 3)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    masked = np.ma.masked_invalid(pivot.to_numpy(dtype=float))
    image = ax.imshow(masked, aspect="auto")

    ax.set_title(title, pad=18, fontweight="bold")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index)

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            value = pivot.iloc[i, j]
            if pd.notna(value):
                ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=12)

    cbar = fig.colorbar(image, ax=ax)
    cbar.set_label(metric.replace("_", " ").title(), fontsize=15)

    save_figure(fig, stem, plot_dir, report, manifest)


def plot_split_gap(df, metric, plot_dir, report, manifest):
    title = "Generalization gap: pseudo-person minus series"

    if metric is None or metric not in df.columns:
        plot_placeholder(title, "No compatible metric column found.", "05_split_generalization_gap", plot_dir, report, manifest)
        return

    x = df.copy()
    x = x[x["split"].isin(["series", "pseudo_person"])]
    x[metric] = pd.to_numeric(x[metric], errors="coerce")
    x = x.dropna(subset=[metric])

    if len(x) == 0:
        plot_placeholder(title, "No paired series / pseudo-person results.", "05_split_generalization_gap", plot_dir, report, manifest)
        return

    g = (
        x.groupby(["model", "label_mode", "split"], as_index=False)[metric]
        .mean()
    )

    pivot = g.pivot_table(
        index=["model", "label_mode"],
        columns="split",
        values=metric,
        aggfunc="mean",
    ).dropna()

    if not {"series", "pseudo_person"}.issubset(pivot.columns):
        plot_placeholder(title, "No complete paired split measurements.", "05_split_generalization_gap", plot_dir, report, manifest)
        return

    pivot["gap"] = pivot["pseudo_person"] - pivot["series"]
    out = (
        pivot.reset_index()
        .assign(label=lambda z: z["model"] + " | " + z["label_mode"])
        .sort_values("gap")
        .tail(24)
    )

    fig_h = max(8, 0.48 * len(out) + 2)
    fig, ax = plt.subplots(figsize=(16, fig_h))
    ax.barh(out["label"], out["gap"])
    ax.axvline(0, linewidth=1.4)
    ax.set_title(title, pad=18, fontweight="bold")
    ax.set_xlabel("Macro Dice difference")
    add_bar_labels(ax, out["gap"], orientation="h")
    save_figure(fig, "05_split_generalization_gap", plot_dir, report, manifest)


def plot_label_mode_lines(df, metric, plot_dir, report, manifest):
    title = "Performance across label formulations"

    if metric is None or metric not in df.columns:
        plot_placeholder(title, "No compatible metric column found.", "06_label_mode_comparison", plot_dir, report, manifest)
        return

    x = df.copy()
    x[metric] = pd.to_numeric(x[metric], errors="coerce")
    x = x.dropna(subset=[metric])

    if len(x) == 0:
        plot_placeholder(title, "No complete data.", "06_label_mode_comparison", plot_dir, report, manifest)
        return

    g = x.groupby(["model", "label_mode"], as_index=False)[metric].mean()
    ranking = g.groupby("model")[metric].mean().sort_values(ascending=False)
    selected = list(ranking.head(10).index)

    g = g[g["model"].isin(selected)]
    order = [v for v in ["all7", "muscles4", "muscle_union"] if v in set(g["label_mode"])]
    if not order:
        order = sorted(g["label_mode"].dropna().unique())

    fig, ax = plt.subplots(figsize=(15, 8))

    for model in selected:
        one = g[g["model"] == model].set_index("label_mode").reindex(order)
        ax.plot(order, one[metric], marker="o", linewidth=2.4, label=model)

    ax.set_title(title, pad=18, fontweight="bold")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_xlabel("Label formulation")
    ax.legend(ncol=2, loc="best")
    save_figure(fig, "06_label_mode_comparison", plot_dir, report, manifest)


def plot_classwise_heatmap(df, metric, plot_dir, report, manifest):
    title = "Class-wise Dice for strongest paper-safe models"

    class_cols = [
        c for c in df.columns
        if str(c).startswith("dice_")
        and c != "dice_macro"
        and c != "dice_mean"
    ]

    if not class_cols:
        plot_placeholder(title, "No class-wise Dice columns found.", "07_classwise_heatmap", plot_dir, report, manifest)
        return

    x = df.copy()
    if metric and metric in x.columns:
        x[metric] = pd.to_numeric(x[metric], errors="coerce")
        x = x.sort_values(metric, ascending=False)

    x = x.drop_duplicates(subset=["model", "label_mode", "split"], keep="first")
    x = x.head(12)

    if len(x) == 0:
        plot_placeholder(title, "No scored models found.", "07_classwise_heatmap", plot_dir, report, manifest)
        return

    labels = [
        f"{row.model}\n{row.label_mode}/{row.split}"
        for row in x.itertuples()
    ]

    matrix = x[class_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)

    fig_w = max(14, 1.7 * len(class_cols))
    fig_h = max(8, 0.65 * len(labels) + 3)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    image = ax.imshow(np.ma.masked_invalid(matrix), aspect="auto")

    ax.set_title(title, pad=18, fontweight="bold")
    ax.set_xticks(np.arange(len(class_cols)))
    ax.set_xticklabels([c.replace("dice_", "") for c in class_cols], rotation=18, ha="right")
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            if np.isfinite(value):
                ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=11)

    cbar = fig.colorbar(image, ax=ax)
    cbar.set_label("Dice", fontsize=15)

    save_figure(fig, "07_classwise_heatmap", plot_dir, report, manifest)


def plot_learning_curves(history, run_group, plot_dir, report, manifest):
    title = f"Learning curves: {run_group}"

    if history.empty:
        plot_placeholder(title, "No history files found.", f"08_learning_{safe_name(run_group)}", plot_dir, report, manifest)
        return

    x = history[history["run_group"] == run_group].copy()
    if x.empty:
        plot_placeholder(title, "No matching training histories.", f"08_learning_{safe_name(run_group)}", plot_dir, report, manifest)
        return

    val_col = first_metric_column(x, ["val_dice_macro", "val_dice", "dice_macro"])
    if val_col is None:
        plot_placeholder(title, "No validation Dice column in history.", f"08_learning_{safe_name(run_group)}", plot_dir, report, manifest)
        return

    x["epoch"] = pd.to_numeric(x["epoch"], errors="coerce")
    x[val_col] = pd.to_numeric(x[val_col], errors="coerce")
    x = x.dropna(subset=["epoch", val_col])

    if x.empty:
        plot_placeholder(title, "No numeric history points.", f"08_learning_{safe_name(run_group)}", plot_dir, report, manifest)
        return

    last_scores = (
        x.sort_values("epoch")
        .groupby("model", as_index=False)
        .tail(1)
        .sort_values(val_col, ascending=False)
    )

    models = list(last_scores["model"].head(10))

    fig, ax = plt.subplots(figsize=(16, 9))

    for model in models:
        one = x[x["model"] == model].sort_values("epoch")
        ax.plot(one["epoch"], one[val_col], linewidth=2.3, label=model)

    ax.set_title(title, pad=18, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation macro Dice")
    ax.legend(ncol=2, loc="best")
    save_figure(fig, f"08_learning_{safe_name(run_group)}", plot_dir, report, manifest)


def plot_loss_curves(history, run_group, plot_dir, report, manifest):
    title = f"Training losses: {run_group}"

    if history.empty:
        plot_placeholder(title, "No history files found.", f"09_loss_{safe_name(run_group)}", plot_dir, report, manifest)
        return

    x = history[history["run_group"] == run_group].copy()
    if x.empty or "loss" not in x.columns:
        plot_placeholder(title, "No standard loss curves available.", f"09_loss_{safe_name(run_group)}", plot_dir, report, manifest)
        return

    x["epoch"] = pd.to_numeric(x["epoch"], errors="coerce")
    x["loss"] = pd.to_numeric(x["loss"], errors="coerce")
    x = x.dropna(subset=["epoch", "loss"])

    if x.empty:
        plot_placeholder(title, "No numeric loss points.", f"09_loss_{safe_name(run_group)}", plot_dir, report, manifest)
        return

    final_losses = (
        x.sort_values("epoch")
        .groupby("model", as_index=False)
        .tail(1)
        .sort_values("loss")
    )

    models = list(final_losses["model"].head(10))

    fig, ax = plt.subplots(figsize=(16, 9))

    for model in models:
        one = x[x["model"] == model].sort_values("epoch")
        ax.plot(one["epoch"], one["loss"], linewidth=2.3, label=model)

    ax.set_title(title, pad=18, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training loss")
    ax.legend(ncol=2, loc="best")
    save_figure(fig, f"09_loss_{safe_name(run_group)}", plot_dir, report, manifest)


def plot_ablation_curve(df, metric, kind, title, stem, plot_dir, report, manifest):
    if metric is None or metric not in df.columns:
        plot_placeholder(title, "No compatible metric column found.", stem, plot_dir, report, manifest)
        return

    x = df.copy()
    x = x[x["run_group"].fillna("").str.contains(kind, case=False, regex=False)]
    x[metric] = pd.to_numeric(x[metric], errors="coerce")
    x = x.dropna(subset=[metric])

    if len(x) == 0:
        plot_placeholder(title, "No completed ablation results yet.", stem, plot_dir, report, manifest)
        return

    if kind == "ablation_res":
        x["ablation_x"] = x["run_group"].str.extract(r"ablation_res(?:olution)?_(\d+)", expand=False)
        x["ablation_x"] = pd.to_numeric(x["ablation_x"], errors="coerce")
        xlabel = "Input resolution"
        x = x.dropna(subset=["ablation_x"])
        x["ablation_x"] = x["ablation_x"].astype(int)

    elif kind == "ablation_loss":
        x["ablation_x"] = x["run_group"].str.replace("ablation_loss_", "", regex=False)
        xlabel = "Loss configuration"

    else:
        x["ablation_x"] = x["run_group"].str.extract(r"ablation_lowdata_N(\d+)", expand=False)
        x["ablation_x"] = pd.to_numeric(x["ablation_x"], errors="coerce")
        xlabel = "Maximum images"
        x = x.dropna(subset=["ablation_x"])
        x["ablation_x"] = x["ablation_x"].astype(int)

    ranking = x.groupby("model")[metric].mean().sort_values(ascending=False)
    models = list(ranking.head(9).index)
    x = x[x["model"].isin(models)]

    fig, ax = plt.subplots(figsize=(16, 9))

    for model in models:
        one = x[x["model"] == model].groupby("ablation_x", as_index=False)[metric].mean()

        if kind != "ablation_loss":
            one = one.sort_values("ablation_x")

        ax.plot(one["ablation_x"], one[metric], marker="o", linewidth=2.4, label=model)

    ax.set_title(title, pad=18, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.legend(ncol=2, loc="best")
    save_figure(fig, stem, plot_dir, report, manifest)


def plot_val_test_scatter(canonical, history_summary, metric, plot_dir, report, manifest):
    title = "Best validation Dice versus final test Dice"

    if metric is None or metric not in canonical.columns or history_summary.empty:
        plot_placeholder(title, "No matching validation and test statistics.", "13_val_vs_test", plot_dir, report, manifest)
        return

    keys = ["run_group", "model", "label_mode", "split", "img_size", "seed"]

    left = canonical.copy()
    right = history_summary.copy()

    for col in keys:
        if col not in left.columns:
            left[col] = ""
        if col not in right.columns:
            right[col] = ""

        left[col] = left[col].fillna("").astype(str)
        right[col] = right[col].fillna("").astype(str)

    left[metric] = pd.to_numeric(left[metric], errors="coerce")
    right["best_val_dice"] = pd.to_numeric(right["best_val_dice"], errors="coerce")

    merged = left.merge(
        right[keys + ["best_val_dice"]],
        on=keys,
        how="inner",
    ).dropna(subset=[metric, "best_val_dice"])

    merged = merged[~merged["model"].map(is_oracle_model)]

    if len(merged) == 0:
        plot_placeholder(title, "No paired validation/test points.", "13_val_vs_test", plot_dir, report, manifest)
        return

    fig, ax = plt.subplots(figsize=(11, 10))
    ax.scatter(merged["best_val_dice"], merged[metric], s=95)

    low = min(float(merged["best_val_dice"].min()), float(merged[metric].min()))
    high = max(float(merged["best_val_dice"].max()), float(merged[metric].max()))
    pad = 0.02

    ax.plot([low - pad, high + pad], [low - pad, high + pad], linewidth=1.5)
    ax.set_xlim(low - pad, high + pad)
    ax.set_ylim(low - pad, high + pad)

    for row in merged.itertuples():
        ax.annotate(
            str(row.model),
            (row.best_val_dice, getattr(row, metric)),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=10,
        )

    ax.set_title(title, pad=18, fontweight="bold")
    ax.set_xlabel("Best validation macro Dice")
    ax.set_ylabel("Test macro Dice")
    save_figure(fig, "13_val_vs_test", plot_dir, report, manifest)


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/home/tahiti/uzi")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    root = Path(args.root).resolve()
    out = Path(args.out).resolve() if args.out else root / "STATS"

    plots = out / "plots"
    tables = out / "tables"
    meta_dir = out / "meta"

    ensure_dir(out)
    ensure_dir(plots)
    ensure_dir(tables)
    ensure_dir(meta_dir)

    # Remove only old graph assets. Tables are overwritten in place.
    for ext in ("*.png", "*.pdf"):
        for old in plots.glob(ext):
            old.unlink(missing_ok=True)

    print("=" * 80)
    print("UZI STATISTICS COLLECTOR")
    print("time:", now_str())
    print("root:", root)
    print("out:", out)
    print("=" * 80)

    run_roots = sorted([p for p in root.glob("runs_*") if p.is_dir()])

    if not run_roots:
        raise SystemExit(f"No runs_* folders found under {root}")

    inventory_rows = []
    result_frames = []
    history_frames = []
    history_summary_rows = []
    job_status_frames = []

    # --------------------------------------------------------
    # Scan
    # --------------------------------------------------------

    for run_root in run_roots:
        print("Scanning:", run_root.name)

        test_files = list(run_root.rglob("test_metrics.csv"))
        summary_files = list(run_root.rglob("summary_*.csv"))
        history_files = list(run_root.rglob("history.csv"))
        status_files = list(run_root.rglob("_job_status.csv"))

        inventory_rows.append({
            "run_root": str(run_root),
            "test_metrics_files": len(test_files),
            "summary_files": len(summary_files),
            "history_files": len(history_files),
            "job_status_files": len(status_files),
        })

        for path in test_files:
            df = safe_read_csv(path)
            if df is None or df.empty:
                continue

            meta = parse_model_meta(path)
            df = apply_meta(df, meta)
            df["source_type"] = "test_metrics"
            df["source_file"] = str(path)
            df["status"] = df.get("status", "ok")
            df["status_norm"] = df["status"].map(normalize_status)
            result_frames.append(numericize_metrics(df))

        for path in summary_files:
            df = safe_read_csv(path)
            if df is None or df.empty:
                continue

            meta = parse_summary_meta(path)
            df = apply_meta(df, meta)
            df["source_type"] = "summary"
            df["source_file"] = str(path)
            df["status"] = df.get("status", "ok")
            df["status_norm"] = df["status"].map(normalize_status)
            result_frames.append(numericize_metrics(df))

        for path in history_files:
            df = safe_read_csv(path)
            if df is None or df.empty:
                continue

            meta = parse_model_meta(path)
            df = apply_meta(df, meta)
            df["source_file"] = str(path)
            df["mtime"] = datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")

            if "epoch" not in df.columns:
                df["epoch"] = np.arange(1, len(df) + 1)

            df = numericize_metrics(df)
            history_frames.append(df)

            val_col = first_metric_column(df, ["val_dice_macro", "val_dice", "dice_macro"])
            loss_col = first_metric_column(df, ["loss", "loss_g", "train_loss"])

            temp = df.copy()
            temp["epoch"] = pd.to_numeric(temp["epoch"], errors="coerce")
            temp = temp.dropna(subset=["epoch"]).sort_values("epoch")

            if len(temp) == 0:
                continue

            last = temp.iloc[-1]

            if val_col and val_col in temp.columns:
                numeric_val = pd.to_numeric(temp[val_col], errors="coerce")
                if numeric_val.notna().any():
                    best_idx = numeric_val.idxmax()
                    best_row = temp.loc[best_idx]
                    best_val = float(numeric_val.loc[best_idx])
                    best_epoch = int(best_row["epoch"])
                    last_val = float(pd.to_numeric(pd.Series([last[val_col]]), errors="coerce").iloc[0])
                else:
                    best_val, best_epoch, last_val = np.nan, np.nan, np.nan
            else:
                best_val, best_epoch, last_val = np.nan, np.nan, np.nan

            last_loss = np.nan
            if loss_col and loss_col in temp.columns:
                last_loss = pd.to_numeric(pd.Series([last[loss_col]]), errors="coerce").iloc[0]

            history_summary_rows.append({
                **meta,
                "source_file": str(path),
                "mtime": datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
                "last_epoch": int(last["epoch"]),
                "best_epoch": best_epoch,
                "best_val_dice": best_val,
                "last_val_dice": last_val,
                "last_loss": last_loss,
            })

        for path in status_files:
            df = safe_read_csv(path)
            if df is None or df.empty:
                continue
            df["source_file"] = str(path)
            df["run_root"] = str(run_root)
            job_status_frames.append(df)

    # --------------------------------------------------------
    # Save inventory and raw tables
    # --------------------------------------------------------

    inventory = pd.DataFrame(inventory_rows)
    inventory.to_csv(tables / "run_inventory.csv", index=False)

    raw_results = pd.concat(result_frames, ignore_index=True) if result_frames else pd.DataFrame()
    raw_history = pd.concat(history_frames, ignore_index=True) if history_frames else pd.DataFrame()
    history_summary = pd.DataFrame(history_summary_rows)
    job_status = pd.concat(job_status_frames, ignore_index=True) if job_status_frames else pd.DataFrame()

    if not raw_results.empty:
        raw_results.to_csv(tables / "all_raw_results.csv", index=False)

    if not raw_history.empty:
        raw_history.to_csv(tables / "all_history_long.csv", index=False)

    if not history_summary.empty:
        history_summary.to_csv(tables / "history_summary.csv", index=False)

    if not job_status.empty:
        job_status.to_csv(tables / "job_status_all.csv", index=False)

    # --------------------------------------------------------
    # Canonical result table
    # Prefer test_metrics; use summary for failures or missing tests.
    # --------------------------------------------------------

    if raw_results.empty:
        canonical = pd.DataFrame()
    else:
        raw_results = raw_results.copy()
        raw_results["status_norm"] = raw_results["status_norm"].map(normalize_status)
        raw_results["_key"] = canonical_key_frame(raw_results)

        tests = raw_results[raw_results["source_type"] == "test_metrics"].copy()
        summaries = raw_results[raw_results["source_type"] == "summary"].copy()

        test_keys = set(tests["_key"].tolist())

        keep_summary = summaries[
            (~summaries["_key"].isin(test_keys))
            | (summaries["status_norm"] == "failed")
        ]

        canonical = pd.concat([tests, keep_summary], ignore_index=True)
        canonical = canonical.drop_duplicates(subset=["_key", "source_type"], keep="last")
        canonical = canonical.drop(columns=["_key"], errors="ignore")

    if not canonical.empty:
        canonical["paper_safe"] = ~canonical["model"].map(is_oracle_model)
        canonical.to_csv(tables / "canonical_results.csv", index=False)

        paper_safe = canonical[canonical["paper_safe"]].copy()
        paper_safe.to_csv(tables / "paper_safe_results.csv", index=False)
    else:
        paper_safe = pd.DataFrame()

    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    meta = {
        "generated_at": now_str(),
        "root": str(root),
        "out": str(out),
        "run_roots": [str(p) for p in run_roots],
        "raw_result_rows": int(len(raw_results)),
        "canonical_result_rows": int(len(canonical)),
        "history_rows": int(len(raw_history)),
        "history_files": int(len(history_summary)),
        "job_status_rows": int(len(job_status)),
    }

    with open(meta_dir / "collector_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # --------------------------------------------------------
    # Plot selection
    # --------------------------------------------------------

    metric = first_metric_column(canonical) if not canonical.empty else None

    completed = canonical[
        (canonical["status_norm"] == "ok")
        & (canonical["source_type"] == "test_metrics")
    ].copy() if not canonical.empty else pd.DataFrame()

    completed_safe = completed[
        ~completed["model"].map(is_oracle_model)
    ].copy() if not completed.empty else pd.DataFrame()

    main_all7_series = completed[
        (completed["label_mode"] == "all7")
        & (completed["split"] == "series")
        & (completed["run_group"].fillna("").str.contains("main"))
    ].copy()

    if main_all7_series.empty:
        main_all7_series = completed[
            (completed["label_mode"] == "all7")
            & (completed["split"] == "series")
        ].copy()

    main_all7_series_safe = main_all7_series[
        ~main_all7_series["model"].map(is_oracle_model)
    ].copy() if not main_all7_series.empty else pd.DataFrame()

    report_path = out / "UZI_STATISTICS_REPORT.pdf"
    manifest = []

    with PdfPages(report_path) as report:
        plot_status_overview(canonical if not canonical.empty else pd.DataFrame(columns=["status_norm", "source_type"]), history_summary, plots, report, manifest)

        plot_leaderboard(
            main_all7_series,
            metric,
            "All models: all7 / series / main protocol",
            "02_leaderboard_all7_series_all_models",
            plots,
            report,
            manifest,
        )

        plot_leaderboard(
            main_all7_series_safe,
            metric,
            "Paper-safe models: all7 / series / main protocol",
            "03_leaderboard_all7_series_paper_safe",
            plots,
            report,
            manifest,
        )

        plot_heatmap(
            completed_safe,
            metric,
            "Macro Dice across tasks and split protocols",
            "04_model_condition_heatmap",
            plots,
            report,
            manifest,
        )

        plot_split_gap(
            completed_safe,
            metric,
            plots,
            report,
            manifest,
        )

        plot_label_mode_lines(
            completed_safe,
            metric,
            plots,
            report,
            manifest,
        )

        plot_classwise_heatmap(
            completed_safe,
            metric,
            plots,
            report,
            manifest,
        )

        for run_group in ["all7_series_main", "all7_pseudoperson_main", "muscles4_series_main", "muscles4_pseudoperson_main"]:
            plot_learning_curves(raw_history, run_group, plots, report, manifest)
            plot_loss_curves(raw_history, run_group, plots, report, manifest)

        plot_ablation_curve(
            completed_safe,
            metric,
            "ablation_res",
            "Resolution ablation",
            "10_ablation_resolution",
            plots,
            report,
            manifest,
        )

        plot_ablation_curve(
            completed_safe,
            metric,
            "ablation_loss",
            "Loss-function ablation",
            "11_ablation_loss",
            plots,
            report,
            manifest,
        )

        plot_ablation_curve(
            completed_safe,
            metric,
            "ablation_lowdata",
            "Low-data ablation",
            "12_ablation_low_data",
            plots,
            report,
            manifest,
        )

        plot_val_test_scatter(
            completed_safe,
            history_summary,
            metric,
            plots,
            report,
            manifest,
        )

    manifest_df = pd.DataFrame(manifest)
    manifest_df.to_csv(tables / "plots_manifest.csv", index=False)

    # --------------------------------------------------------
    # Markdown report
    # --------------------------------------------------------

    lines = []
    lines.append("# UZI Statistics Summary")
    lines.append("")
    lines.append(f"Generated: `{now_str()}`")
    lines.append(f"Root: `{root}`")
    lines.append("")
    lines.append("## Inventory")
    lines.append("")
    lines.append(f"- Run roots scanned: **{len(run_roots)}**")
    lines.append(f"- Raw result rows: **{len(raw_results)}**")
    lines.append(f"- Canonical result rows: **{len(canonical)}**")
    lines.append(f"- Training-history rows: **{len(raw_history)}**")
    lines.append(f"- History files: **{len(history_summary)}**")
    lines.append("")

    if not canonical.empty:
        status_counts = canonical["status_norm"].value_counts(dropna=False)
        lines.append("## Canonical status counts")
        lines.append("")
        for key, value in status_counts.items():
            lines.append(f"- `{key}`: **{int(value)}**")
        lines.append("")

    if metric and not main_all7_series_safe.empty:
        top = (
            main_all7_series_safe.assign(_metric=pd.to_numeric(main_all7_series_safe[metric], errors="coerce"))
            .dropna(subset=["_metric"])
            .groupby("model", as_index=False)["_metric"]
            .mean()
            .sort_values("_metric", ascending=False)
            .head(12)
        )

        lines.append("## Top paper-safe models: all7 / series / main")
        lines.append("")
        lines.append("| Rank | Model | Macro Dice |")
        lines.append("|---:|---|---:|")
        for idx, (_, row) in enumerate(top.iterrows(), start=1):
            lines.append(f"| {idx} | {row['model']} | {float(row['_metric']):.4f} |")
        lines.append("")

    lines.append("## Protocol note")
    lines.append("")
    lines.append(
        "Models whose name contains `bbox_oracle`, `mask_refiner`, or `oracle` are retained in all raw tables "
        "but excluded from paper-safe figures. They should be reviewed manually before being treated as fair baselines."
    )
    lines.append("")
    lines.append("## Main outputs")
    lines.append("")
    lines.append("- `UZI_STATISTICS_REPORT.pdf` — multi-page report")
    lines.append("- `plots/` — each figure as both PNG and PDF")
    lines.append("- `tables/canonical_results.csv` — one preferred row per completed experiment")
    lines.append("- `tables/paper_safe_results.csv` — filtered analysis table")
    lines.append("- `tables/all_history_long.csv` — all epoch-level logs")
    lines.append("- `tables/history_summary.csv` — best/latest epoch statistics")
    lines.append("")

    (out / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")

    # Copy the global report once more with a timestamp for archival.
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    shutil.copy2(report_path, out / f"UZI_STATISTICS_REPORT_{stamp}.pdf")

    print("=" * 80)
    print("DONE")
    print("Report:", report_path)
    print("Tables:", tables)
    print("Plots:", plots)
    print("Summary:", out / "SUMMARY.md")
    print("=" * 80)


if __name__ == "__main__":
    main()
