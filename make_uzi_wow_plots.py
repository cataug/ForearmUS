#!/usr/bin/env python3
from __future__ import annotations

import re
import json
import shutil
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D


# ============================================================
# VISUAL STYLE
# ============================================================

BG = "#F5F1F7"
PANEL = "#FFFCFF"
INK = "#201A2D"
MUTED = "#6B6472"
GRID = "#D9D1DF"
WHITE = "#FFFFFF"

PALETTE = {
    "SegFormer": "#6D3A9C",      # purple
    "ResNet U-Net": "#D1495B",   # crimson
    "DINOv2": "#008A8A",         # teal
    "Tiny U-Net": "#E59F27",     # amber
    "CLIPSeg": "#E86A33",        # orange
    "Temporal": "#3C5A99",       # muted indigo
    "Adversarial": "#A61E4D",    # magenta-red
    "YOLO": "#5B7F39",           # olive
    "Other": "#6C757D",          # gray
}

HEATMAP = LinearSegmentedColormap.from_list(
    "uzi_wow",
    ["#FFF4E8", "#F3C06B", "#D86552", "#7B2E83", "#2F164F"],
    N=256,
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 18,
    "axes.titlesize": 28,
    "axes.labelsize": 21,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 14,
    "figure.titlesize": 32,
    "axes.linewidth": 1.3,
    "savefig.dpi": 320,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ============================================================
# SMALL HELPERS
# ============================================================

def stamp():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def safe_name(x: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(x)).strip("_")


def model_family(model: str) -> str:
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
    if "tinyunet" in x or "tiny_unet" in x:
        return "Tiny U-Net"

    return "Other"


def model_color(model: str) -> str:
    return PALETTE[model_family(model)]


def is_oracle(model: str) -> bool:
    x = str(model).lower()
    return any(t in x for t in ["oracle", "mask_refiner", "bbox_oracle"])


def first_existing(paths):
    for p in paths:
        if Path(p).exists():
            return Path(p)
    return None


def read_csv(path: Path) -> pd.DataFrame:
    if path is None or not path.exists():
        return pd.DataFrame()

    for kwargs in [{}, {"encoding": "utf-8"}, {"encoding": "latin1"}]:
        try:
            return pd.read_csv(path, **kwargs)
        except Exception:
            pass

    return pd.DataFrame()


def choose_metric(df: pd.DataFrame) -> str | None:
    preferred = [
        "dice_macro",
        "macro_dice",
        "mean_dice",
        "dice_mean",
        "val_dice_macro",
        "val_dice",
    ]

    for col in preferred:
        if col in df.columns:
            v = pd.to_numeric(df[col], errors="coerce")
            if v.notna().any():
                return col

    return None


def ensure_cols(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    df = df.copy()
    for col in cols:
        if col not in df.columns:
            df[col] = "unknown"
    return df


def make_axes(figsize=(16, 9)):
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)

    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)

    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)
    ax.tick_params(colors=INK)
    ax.grid(axis="x", color=GRID, linewidth=0.9)
    ax.set_axisbelow(True)

    return fig, ax


def style_title(ax, title: str, subtitle: str = ""):
    ax.set_title(title, loc="left", pad=26, fontweight="bold", color=INK)

    if subtitle:
        ax.text(
            0.0, 1.015, subtitle,
            transform=ax.transAxes,
            fontsize=15,
            color=MUTED,
            ha="left",
            va="bottom",
        )


def number_box(ax, x, y, text, ha="left", va="center", fontsize=14, offset=(0, 0), arrow=False):
    arrowprops = None
    if arrow:
        arrowprops = dict(arrowstyle="-", color=INK, lw=1.0, alpha=0.7)

    return ax.annotate(
        text,
        xy=(x, y),
        xytext=offset,
        textcoords="offset points",
        ha=ha,
        va=va,
        fontsize=fontsize,
        color=INK,
        clip_on=False,
        bbox=dict(
            boxstyle="round,pad=0.30,rounding_size=0.14",
            facecolor=WHITE,
            edgecolor=INK,
            linewidth=1.15,
            alpha=0.97,
        ),
        arrowprops=arrowprops,
        zorder=10,
    )


def export(fig, name: str, plot_dir: Path, report: PdfPages, manifest: list[dict]):
    png = plot_dir / f"{name}.png"
    pdf = plot_dir / f"{name}.pdf"

    fig.savefig(png, dpi=320, bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(pdf, bbox_inches="tight", facecolor=fig.get_facecolor())
    report.savefig(fig, bbox_inches="tight", facecolor=fig.get_facecolor())

    manifest.append({
        "figure": name,
        "png": str(png),
        "pdf": str(pdf),
        "created_at": stamp(),
    })

    plt.close(fig)


def empty_plot(title, text, name, plot_dir, report, manifest):
    fig, ax = make_axes((15, 7))
    ax.axis("off")

    ax.text(
        0.5, 0.60, title,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=31,
        fontweight="bold",
        color=INK,
    )

    ax.text(
        0.5, 0.41, text,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=19,
        color=MUTED,
        bbox=dict(
            boxstyle="round,pad=0.55,rounding_size=0.18",
            facecolor=WHITE,
            edgecolor=INK,
            linewidth=1.2,
        ),
    )

    export(fig, name, plot_dir, report, manifest)


def dedupe_results(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    keys = ["run_group", "model", "label_mode", "split", "img_size", "seed"]
    keys = [k for k in keys if k in df.columns]

    if not keys:
        return df

    if "source_type" in df.columns:
        df["_priority"] = np.where(df["source_type"].eq("test_metrics"), 0, 1)
    else:
        df["_priority"] = 0

    if "status_norm" in df.columns:
        df["_status_priority"] = np.where(df["status_norm"].eq("ok"), 0, 1)
    else:
        df["_status_priority"] = 0

    df = (
        df.sort_values(["_priority", "_status_priority"])
        .drop_duplicates(subset=keys, keep="first")
        .drop(columns=["_priority", "_status_priority"], errors="ignore")
    )

    return df


# ============================================================
# SMART LABELS
# ============================================================

def smart_scatter_labels(ax, xs, ys, labels):
    """
    Greedy non-overlapping labels in screen space.
    """
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    candidates = [
        (10, 10), (10, 28), (10, -18), (28, 10), (28, 28),
        (-10, 10), (-10, 28), (-10, -18), (10, 45), (35, -20),
    ]

    accepted = []

    for x, y, label in zip(xs, ys, labels):
        ann = None
        chosen = False

        for off in candidates:
            if ann is None:
                ann = number_box(
                    ax, x, y, label,
                    ha="left" if off[0] >= 0 else "right",
                    va="center",
                    fontsize=12,
                    offset=off,
                    arrow=True,
                )
            else:
                ann.set_position(off)
                ann.set_ha("left" if off[0] >= 0 else "right")

            fig.canvas.draw()
            box = ann.get_window_extent(renderer).expanded(1.04, 1.12)

            if not any(box.overlaps(old) for old in accepted):
                accepted.append(box)
                chosen = True
                break

        if not chosen and ann is not None:
            accepted.append(ann.get_window_extent(renderer))


def curve_endpoint_labels(ax, x_end, items):
    """
    items: [(model_name, final_y, color), ...]
    Places framed labels with enforced vertical spacing.
    """
    if not items:
        return

    ys = [v[1] for v in items]
    ymin, ymax = min(ys), max(ys)
    rng = max(ymax - ymin, 0.05)
    gap = rng * 0.11

    ordered = sorted(items, key=lambda z: z[1])
    placed = []

    for model, y, color in ordered:
        target = y if not placed else max(y, placed[-1] + gap)
        placed.append(target)

    ax.set_xlim(right=x_end + max(1, x_end * 0.22))

    for (model, y, color), target_y in zip(ordered, placed):
        ax.annotate(
            f"{model}\n{y:.4f}",
            xy=(x_end, y),
            xytext=(22, (target_y - y) * 1200),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=12,
            color=INK,
            clip_on=False,
            bbox=dict(
                boxstyle="round,pad=0.30,rounding_size=0.14",
                facecolor=WHITE,
                edgecolor=color,
                linewidth=1.7,
                alpha=0.98,
            ),
            arrowprops=dict(
                arrowstyle="-",
                color=color,
                lw=1.3,
                alpha=0.9,
            ),
            zorder=12,
        )


# ============================================================
# PLOTS
# ============================================================

def plot_cover(results, metric, plot_dir, report, manifest):
    fig, ax = make_axes((16, 9))
    ax.axis("off")

    safe = results[~results["model"].map(is_oracle)].copy() if len(results) else pd.DataFrame()

    n_done = len(safe)
    top_name = "—"
    top_score = np.nan

    if len(safe) and metric:
        safe[metric] = pd.to_numeric(safe[metric], errors="coerce")
        best = safe.dropna(subset=[metric]).sort_values(metric, ascending=False)

        if len(best):
            top_name = str(best.iloc[0]["model"])
            top_score = float(best.iloc[0][metric])

    ax.text(
        0.06, 0.78,
        "UZI\nEXPERIMENTAL ATLAS",
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=44,
        fontweight="bold",
        color=INK,
        linespacing=0.86,
    )

    ax.text(
        0.06, 0.49,
        "Forearm ultrasound segmentation\ncomparison, protocol audit, and ablations",
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=21,
        color=MUTED,
        linespacing=1.35,
    )

    ax.text(
        0.06, 0.18,
        f"Generated {stamp()}",
        transform=ax.transAxes,
        fontsize=15,
        color=MUTED,
        ha="left",
    )

    # Decorative cards
    cards = [
        ("Paper-safe results", f"{n_done}", "#6D3A9C"),
        ("Current leading model", top_name, "#008A8A"),
        ("Top measured Dice", f"{top_score:.4f}" if np.isfinite(top_score) else "—", "#D1495B"),
    ]

    y0 = 0.72
    for i, (label, value, color) in enumerate(cards):
        y = y0 - i * 0.20

        ax.text(
            0.61, y + 0.065, label,
            transform=ax.transAxes,
            fontsize=14,
            color=MUTED,
            ha="left",
        )

        ax.text(
            0.61, y - 0.015, value,
            transform=ax.transAxes,
            fontsize=24 if i != 1 else 19,
            color=INK,
            ha="left",
            va="center",
            fontweight="bold",
            bbox=dict(
                boxstyle="round,pad=0.45,rounding_size=0.18",
                facecolor=WHITE,
                edgecolor=color,
                linewidth=2.0,
            ),
        )

    export(fig, "00_cover", plot_dir, report, manifest)


def plot_leaderboard(df, metric, title, subtitle, name, plot_dir, report, manifest, top_n=15):
    if df.empty or metric is None:
        return empty_plot(title, "No completed numeric results yet.", name, plot_dir, report, manifest)

    x = df.copy()
    x[metric] = pd.to_numeric(x[metric], errors="coerce")
    x = x.dropna(subset=[metric])

    if x.empty:
        return empty_plot(title, "No completed numeric results yet.", name, plot_dir, report, manifest)

    agg = (
        x.groupby("model", as_index=False)[metric]
        .mean()
        .sort_values(metric, ascending=False)
        .head(top_n)
        .sort_values(metric, ascending=True)
    )

    fig_h = max(9, 0.72 * len(agg) + 3)
    fig, ax = make_axes((17, fig_h))

    colors = [model_color(m) for m in agg["model"]]
    bars = ax.barh(agg["model"], agg[metric], color=colors, edgecolor=INK, linewidth=0.85)

    left = max(0, float(agg[metric].min()) - 0.055)
    right = min(1.06, float(agg[metric].max()) + 0.11)

    ax.set_xlim(left, right)
    ax.set_xlabel("Macro Dice")
    style_title(ax, title, subtitle)

    for bar, val in zip(bars, agg[metric]):
        number_box(
            ax,
            float(val),
            bar.get_y() + bar.get_height() / 2,
            f"{float(val):.4f}",
            ha="left",
            fontsize=14,
            offset=(11, 0),
        )

    legend_families = sorted(set(model_family(x) for x in agg["model"]))
    handles = [
        Line2D([0], [0], marker="s", linestyle="", markersize=13,
               markerfacecolor=PALETTE[f], markeredgecolor=INK, label=f)
        for f in legend_families
    ]

    ax.legend(
        handles=handles,
        title="Model family",
        loc="lower right",
        frameon=True,
        facecolor=WHITE,
        edgecolor=INK,
        title_fontsize=14,
    )

    export(fig, name, plot_dir, report, manifest)


def plot_heatmap(df, metric, plot_dir, report, manifest):
    title = "Model × protocol performance matrix"

    if df.empty or metric is None:
        return empty_plot(title, "No completed numeric results yet.", "03_protocol_heatmap", plot_dir, report, manifest)

    x = df.copy()
    x[metric] = pd.to_numeric(x[metric], errors="coerce")
    x = x.dropna(subset=[metric])

    x["condition"] = (
        x["label_mode"].astype(str).str.replace("_", " ")
        + "\n"
        + x["split"].astype(str).str.replace("_", " ")
    )

    pivot = x.pivot_table(
        index="model",
        columns="condition",
        values=metric,
        aggfunc="mean",
    )

    if pivot.empty:
        return empty_plot(title, "No completed numeric results yet.", "03_protocol_heatmap", plot_dir, report, manifest)

    pivot["__mean__"] = pivot.mean(axis=1)
    pivot = pivot.sort_values("__mean__", ascending=False).drop(columns="__mean__").head(14)

    fig_w = max(16, 2.4 * len(pivot.columns))
    fig_h = max(10, 0.78 * len(pivot.index) + 4)

    fig, ax = make_axes((fig_w, fig_h))
    ax.grid(False)

    values = pivot.to_numpy(dtype=float)
    im = ax.imshow(np.ma.masked_invalid(values), aspect="auto", cmap=HEATMAP, vmin=0.55, vmax=1.0)

    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, fontsize=16)
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=16)

    style_title(
        ax,
        title,
        "Paper-safe results only. Each number is an aggregate final test macro Dice.",
    )

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            v = values[i, j]
            if np.isfinite(v):
                number_box(
                    ax, j, i, f"{v:.3f}",
                    ha="center", va="center",
                    fontsize=12,
                )

    cbar = fig.colorbar(im, ax=ax, pad=0.025)
    cbar.set_label("Macro Dice", fontsize=18)
    cbar.ax.tick_params(labelsize=14)

    export(fig, "03_protocol_heatmap", plot_dir, report, manifest)


def plot_split_dumbbell(df, metric, plot_dir, report, manifest):
    title = "Series → pseudo-person generalization gap"

    if df.empty or metric is None:
        return empty_plot(title, "No paired split results yet.", "04_split_dumbbell", plot_dir, report, manifest)

    x = df[df["split"].isin(["series", "pseudo_person"])].copy()
    x[metric] = pd.to_numeric(x[metric], errors="coerce")
    x = x.dropna(subset=[metric])

    g = (
        x.groupby(["model", "label_mode", "split"], as_index=False)[metric]
        .mean()
    )

    p = g.pivot_table(
        index=["model", "label_mode"],
        columns="split",
        values=metric,
        aggfunc="mean",
    ).dropna()

    if not {"series", "pseudo_person"}.issubset(p.columns):
        return empty_plot(title, "No paired split results yet.", "04_split_dumbbell", plot_dir, report, manifest)

    p["gap"] = p["pseudo_person"] - p["series"]
    p = p.reset_index()
    p["label"] = p["model"] + "  |  " + p["label_mode"]
    p = p.sort_values("gap", ascending=False).head(14).sort_values("gap")

    fig_h = max(10, 0.70 * len(p) + 3)
    fig, ax = make_axes((18, fig_h))

    y = np.arange(len(p))

    for i, row in enumerate(p.itertuples(index=False)):
        color = model_color(row.model)

        ax.plot(
            [row.series, row.pseudo_person],
            [i, i],
            color=color,
            linewidth=3.4,
            alpha=0.85,
            zorder=2,
        )

        ax.scatter(row.series, i, s=180, color=WHITE, edgecolor=color, linewidth=2.5, zorder=4)
        ax.scatter(row.pseudo_person, i, s=180, color=color, edgecolor=INK, linewidth=1.2, zorder=5)

        number_box(ax, row.series, i, f"{row.series:.3f}", ha="right", fontsize=11, offset=(-13, 0))
        number_box(ax, row.pseudo_person, i, f"{row.pseudo_person:.3f}", ha="left", fontsize=11, offset=(13, 0))

    low = min(p["series"].min(), p["pseudo_person"].min()) - 0.05
    high = min(1.04, max(p["series"].max(), p["pseudo_person"].max()) + 0.09)

    ax.set_xlim(max(0, low), high)
    ax.set_yticks(y)
    ax.set_yticklabels(p["label"], fontsize=14)
    ax.set_xlabel("Macro Dice")
    style_title(
        ax,
        title,
        "White markers: series split. Filled markers: pseudo-person split. Top paired model/formulation rows shown.",
    )

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=WHITE, markeredgecolor=INK,
               markeredgewidth=1.5, markersize=11, label="Series"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=INK, markeredgecolor=INK,
               markersize=11, label="Pseudo-person"),
    ]

    ax.legend(handles=handles, loc="lower right", frameon=True, facecolor=WHITE, edgecolor=INK)

    export(fig, "04_split_dumbbell", plot_dir, report, manifest)


def plot_label_modes(df, metric, plot_dir, report, manifest):
    title = "Performance across segmentation formulations"

    if df.empty or metric is None:
        return empty_plot(title, "No completed numeric results yet.", "05_label_mode_lines", plot_dir, report, manifest)

    x = df.copy()
    x[metric] = pd.to_numeric(x[metric], errors="coerce")
    x = x.dropna(subset=[metric])

    g = x.groupby(["model", "label_mode"], as_index=False)[metric].mean()

    ranking = g.groupby("model")[metric].mean().sort_values(ascending=False)
    models = list(ranking.head(8).index)

    g = g[g["model"].isin(models)]

    order = [z for z in ["all7", "muscles4", "muscle_union"] if z in set(g["label_mode"])]
    if not order:
        order = sorted(g["label_mode"].unique())

    if len(order) < 2:
        return empty_plot(title, "Not enough label-mode conditions yet.", "05_label_mode_lines", plot_dir, report, manifest)

    fig, ax = make_axes((17, 10))
    ax.grid(axis="y", color=GRID, linewidth=0.9)
    ax.grid(axis="x", visible=False)

    x_pos = np.arange(len(order))

    for model in models:
        one = g[g["model"] == model].set_index("label_mode").reindex(order)
        color = model_color(model)

        ax.plot(
            x_pos,
            one[metric],
            marker="o",
            markersize=10,
            linewidth=3.0,
            color=color,
            markeredgecolor=INK,
            markeredgewidth=1.0,
            label=model,
            zorder=3,
        )

        finite = one[metric].dropna()
        if len(finite):
            last_idx = order.index(finite.index[-1])
            last_val = float(finite.iloc[-1])

            number_box(
                ax,
                last_idx,
                last_val,
                f"{model}\n{last_val:.3f}",
                ha="left",
                fontsize=11,
                offset=(15, 0),
                arrow=True,
            )

    ax.set_xticks(x_pos)
    ax.set_xticklabels([z.replace("_", "\n") for z in order], fontsize=17)
    ax.set_ylabel("Macro Dice")
    style_title(
        ax,
        title,
        "Top paper-safe models. Endpoint boxes show each model's latest formulation score.",
    )

    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1.00),
        frameon=True,
        facecolor=WHITE,
        edgecolor=INK,
        title="Models",
        title_fontsize=15,
    )

    export(fig, "05_label_mode_lines", plot_dir, report, manifest)


def plot_classwise(df, metric, plot_dir, report, manifest):
    title = "Class-wise Dice profile of strongest models"

    class_cols = [
        c for c in df.columns
        if str(c).startswith("dice_")
        and c not in {"dice_macro", "dice_mean"}
    ]

    if df.empty or not class_cols:
        return empty_plot(title, "Class-level Dice columns are not available yet.", "06_classwise_heatmap", plot_dir, report, manifest)

    x = df.copy()

    if metric and metric in x.columns:
        x[metric] = pd.to_numeric(x[metric], errors="coerce")
        x = x.sort_values(metric, ascending=False)

    x = x.drop_duplicates(subset=["model", "label_mode", "split"], keep="first").head(10)

    values = x[class_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)

    if not np.isfinite(values).any():
        return empty_plot(title, "Class-level Dice columns contain no numeric values.", "06_classwise_heatmap", plot_dir, report, manifest)

    labels = [
        f"{row.model}\n{row.label_mode}/{row.split}"
        for row in x.itertuples()
    ]

    fig_w = max(17, 2.0 * len(class_cols))
    fig_h = max(10, 0.88 * len(labels) + 4)

    fig, ax = make_axes((fig_w, fig_h))
    ax.grid(False)

    im = ax.imshow(np.ma.masked_invalid(values), aspect="auto", cmap=HEATMAP, vmin=0.50, vmax=1.0)

    ax.set_xticks(np.arange(len(class_cols)))
    ax.set_xticklabels([c.replace("dice_", "") for c in class_cols], rotation=20, ha="right")
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels, fontsize=15)

    style_title(
        ax,
        title,
        "Rows are selected by strongest aggregate macro Dice. Values are final test Dice.",
    )

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            v = values[i, j]
            if np.isfinite(v):
                number_box(ax, j, i, f"{v:.3f}", ha="center", va="center", fontsize=11)

    cbar = fig.colorbar(im, ax=ax, pad=0.025)
    cbar.set_label("Class Dice", fontsize=18)
    cbar.ax.tick_params(labelsize=14)

    export(fig, "06_classwise_heatmap", plot_dir, report, manifest)


def plot_learning_curves(history, results, plot_dir, report, manifest):
    title = "Learning curves: all7 / series"

    if history.empty:
        return empty_plot(title, "No history CSV files found.", "07_learning_curves_all7_series", plot_dir, report, manifest)

    x = history.copy()
    x = ensure_cols(x, ["model", "label_mode", "split", "run_group"])

    x = x[
        (x["label_mode"].eq("all7"))
        & (x["split"].eq("series"))
    ].copy()

    metric = choose_metric(x)
    if metric is None:
        return empty_plot(title, "No validation Dice column in training history.", "07_learning_curves_all7_series", plot_dir, report, manifest)

    x["epoch"] = pd.to_numeric(x["epoch"], errors="coerce")
    x[metric] = pd.to_numeric(x[metric], errors="coerce")
    x = x.dropna(subset=["epoch", metric])

    if x.empty:
        return empty_plot(title, "No numeric learning curve points.", "07_learning_curves_all7_series", plot_dir, report, manifest)

    final = (
        x.sort_values("epoch")
        .groupby("model", as_index=False)
        .tail(1)
        .sort_values(metric, ascending=False)
    )

    models = list(final["model"].head(7))

    fig, ax = make_axes((18, 11))
    ax.grid(axis="y", color=GRID, linewidth=0.9)
    ax.grid(axis="x", visible=False)

    endpoints = []

    for model in models:
        one = x[x["model"] == model].sort_values("epoch")
        color = model_color(model)

        ax.plot(
            one["epoch"],
            one[metric],
            color=color,
            linewidth=3.0,
            label=model,
            zorder=3,
        )

        ax.scatter(
            [one["epoch"].iloc[-1]],
            [one[metric].iloc[-1]],
            color=color,
            edgecolor=INK,
            linewidth=1.0,
            s=90,
            zorder=5,
        )

        endpoints.append((model, float(one[metric].iloc[-1]), color))

    last_epoch = int(x["epoch"].max())
    curve_endpoint_labels(ax, last_epoch, endpoints)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation macro Dice")
    style_title(
        ax,
        title,
        "Top models by their final logged validation score. Framed endpoint labels are collision-aware.",
    )

    ax.legend(
        loc="lower right",
        frameon=True,
        facecolor=WHITE,
        edgecolor=INK,
        title="Models",
        title_fontsize=15,
    )

    export(fig, "07_learning_curves_all7_series", plot_dir, report, manifest)



def plot_loss_curves(history, plot_dir, report, manifest):
    title = "Training objective trajectories: all7 / series"

    if history.empty:
        return empty_plot(
            title,
            "No training-history CSV files found.",
            "08_loss_curves_all7_series",
            plot_dir, report, manifest
        )

    x = history.copy()
    x = ensure_cols(x, ["model", "label_mode", "split", "run_group"])

    # Main benchmark only, if those runs are already available.
    x = x[
        (x["label_mode"].eq("all7"))
        & (x["split"].eq("series"))
    ].copy()

    main_only = x[
        x["run_group"].astype(str).str.contains("main", case=False, na=False)
    ].copy()

    if len(main_only):
        x = main_only

    if x.empty:
        return empty_plot(
            title,
            "No all7 / series history rows found yet.",
            "08_loss_curves_all7_series",
            plot_dir, report, manifest
        )

    x["epoch"] = pd.to_numeric(x["epoch"], errors="coerce")
    x = x.dropna(subset=["epoch"])

    def norm_col(name):
        return re.sub(r"[^a-z0-9]+", "", str(name).lower())

    # Accept many possible spellings from normal, GAN, temporal, and custom runs.
    supervised_keys = {
        "loss", "trainloss", "totalloss", "losstotal",
        "segloss", "segmentationloss", "mainloss",
        "trainobjective", "objective",
    }

    generator_keys = {
        "g", "gloss", "lossg", "generatorloss",
        "genloss", "generatorobjective",
    }

    discriminator_keys = {
        "d", "dloss", "lossd", "discriminatorloss",
        "discloss", "discriminatorobjective",
    }

    ignored_tokens = {
        "valdice", "dicemacro", "dice", "iou", "map",
        "precision", "recall", "epoch", "lr", "learningrate",
        "step", "time", "fps",
    }

    detected = []

    for col in x.columns:
        key = norm_col(col)

        if key in ignored_tokens or key.startswith("val"):
            continue

        numeric = pd.to_numeric(x[col], errors="coerce")

        if numeric.notna().sum() < 2:
            continue

        objective_type = None

        if key in generator_keys:
            objective_type = "Generator objective"
        elif key in discriminator_keys:
            objective_type = "Discriminator objective"
        elif key in supervised_keys or "loss" in key:
            objective_type = "Segmentation objective"

        if objective_type is not None:
            detected.append({
                "column": col,
                "normalized": key,
                "objective_type": objective_type,
                "non_null_values": int(numeric.notna().sum()),
            })

    diagnostic_path = plot_dir.parent / "tables" / "detected_training_objectives.csv"
    pd.DataFrame(detected).to_csv(diagnostic_path, index=False)

    if not detected:
        all_cols = ", ".join(map(str, x.columns.tolist()))

        return empty_plot(
            title,
            "No objective-like numeric columns were detected.\n"
            "Detected history columns were saved to:\n"
            f"{diagnostic_path}\n\n"
            f"Columns: {all_cols[:800]}",
            "08_loss_curves_all7_series",
            plot_dir, report, manifest
        )

    # For every model and objective family choose one representative column only.
    priority = {
        "Segmentation objective": [
            "loss", "trainloss", "totalloss", "losstotal",
            "segloss", "segmentationloss", "mainloss",
            "trainobjective", "objective",
        ],
        "Generator objective": [
            "g", "gloss", "lossg", "generatorloss",
            "genloss", "generatorobjective",
        ],
        "Discriminator objective": [
            "d", "dloss", "lossd", "discriminatorloss",
            "discloss", "discriminatorobjective",
        ],
    }

    detected_df = pd.DataFrame(detected)
    entries = []

    for model in sorted(x["model"].dropna().astype(str).unique()):
        one_model = x[x["model"].astype(str) == model].copy()

        for objective_type in [
            "Segmentation objective",
            "Generator objective",
            "Discriminator objective",
        ]:
            candidates = detected_df[
                detected_df["objective_type"] == objective_type
            ]["column"].tolist()

            if not candidates:
                continue

            candidates = sorted(
                candidates,
                key=lambda c: (
                    priority[objective_type].index(norm_col(c))
                    if norm_col(c) in priority[objective_type]
                    else 999
                )
            )

            selected = None

            for col in candidates:
                values = pd.to_numeric(one_model[col], errors="coerce")

                if values.notna().sum() >= 2:
                    selected = col
                    break

            if selected is None:
                continue

            curve = one_model[["epoch", selected]].copy()
            curve[selected] = pd.to_numeric(curve[selected], errors="coerce")
            curve = curve.dropna().sort_values("epoch")

            if len(curve) < 2:
                continue

            entries.append({
                "model": model,
                "objective_type": objective_type,
                "column": selected,
                "curve": curve,
                "last_epoch": float(curve["epoch"].iloc[-1]),
                "last_value": float(curve[selected].iloc[-1]),
            })

    if not entries:
        return empty_plot(
            title,
            "Objective columns were found, but none contained enough values for a curve.",
            "08_loss_curves_all7_series",
            plot_dir, report, manifest
        )

    # Keep the plot readable: all supervised trajectories, then G/D objectives.
    supervised = [z for z in entries if z["objective_type"] == "Segmentation objective"]
    generators = [z for z in entries if z["objective_type"] == "Generator objective"]
    discriminators = [z for z in entries if z["objective_type"] == "Discriminator objective"]

    supervised = sorted(supervised, key=lambda z: z["last_value"])[:9]
    generators = sorted(generators, key=lambda z: z["last_value"])[:3]
    discriminators = sorted(discriminators, key=lambda z: z["last_value"])[:3]

    entries = supervised + generators + discriminators

    fig, ax = make_axes((20, 12))
    ax.grid(axis="y", color=GRID, linewidth=0.9)
    ax.grid(axis="x", visible=False)

    line_style = {
        "Segmentation objective": "-",
        "Generator objective": "--",
        "Discriminator objective": ":",
    }

    end_items = []

    for entry in entries:
        model = entry["model"]
        objective_type = entry["objective_type"]
        col = entry["column"]
        curve = entry["curve"]
        color = model_color(model)

        ax.plot(
            curve["epoch"],
            curve[col],
            color=color,
            linestyle=line_style[objective_type],
            linewidth=3.1,
            alpha=0.96,
            zorder=3,
        )

        ax.scatter(
            [entry["last_epoch"]],
            [entry["last_value"]],
            color=color,
            edgecolor=INK,
            linewidth=1.1,
            s=95,
            zorder=6,
        )

        short_kind = {
            "Segmentation objective": "seg",
            "Generator objective": "G",
            "Discriminator objective": "D",
        }[objective_type]

        end_items.append({
            "label": f"{model} · {short_kind}",
            "last_epoch": entry["last_epoch"],
            "last_value": entry["last_value"],
            "color": color,
        })

    # Collision-aware right-side labels.
    x_max = max(z["last_epoch"] for z in end_items)
    y_values = [z["last_value"] for z in end_items]

    y_min = min(y_values)
    y_max = max(y_values)
    y_range = max(y_max - y_min, 0.08)

    sorted_items = sorted(end_items, key=lambda z: z["last_value"])
    min_gap = max(y_range * 0.095, 0.035)

    targets = []
    for item in sorted_items:
        proposed = item["last_value"]

        if targets:
            proposed = max(proposed, targets[-1] + min_gap)

        targets.append(proposed)

    max_target = y_max + 0.36 * y_range
    overflow = max(0.0, targets[-1] - max_target)

    if overflow > 0:
        targets = [t - overflow for t in targets]

    label_x = x_max + max(2.0, x_max * 0.16)
    ax.set_xlim(left=max(0, x["epoch"].min() - 0.5), right=x_max + max(6.0, x_max * 0.38))
    ax.set_ylim(
        min(y_min - 0.16 * y_range, min(targets) - 0.10 * y_range),
        max(y_max + 0.42 * y_range, max(targets) + 0.12 * y_range),
    )

    for item, target_y in zip(sorted_items, targets):
        ax.annotate(
            f"{item['label']}\n{item['last_value']:.4f}",
            xy=(item["last_epoch"], item["last_value"]),
            xytext=(label_x, target_y),
            textcoords="data",
            ha="left",
            va="center",
            fontsize=12,
            color=INK,
            clip_on=False,
            bbox=dict(
                boxstyle="round,pad=0.34,rounding_size=0.16",
                facecolor=WHITE,
                edgecolor=item["color"],
                linewidth=1.8,
                alpha=0.98,
            ),
            arrowprops=dict(
                arrowstyle="-",
                color=item["color"],
                linewidth=1.35,
                alpha=0.90,
            ),
            zorder=15,
        )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training objective value")

    style_title(
        ax,
        title,
        "Solid = segmentation objective; dashed = generator objective; dotted = discriminator objective. "
        "Only all7 / series main runs are shown.",
    )

    objective_handles = [
        Line2D([0], [0], color=INK, lw=3, linestyle="-", label="Segmentation objective"),
        Line2D([0], [0], color=INK, lw=3, linestyle="--", label="Generator objective"),
        Line2D([0], [0], color=INK, lw=3, linestyle=":", label="Discriminator objective"),
    ]

    ax.legend(
        handles=objective_handles,
        loc="lower left",
        frameon=True,
        facecolor=WHITE,
        edgecolor=INK,
        title="Line semantics",
        title_fontsize=15,
    )

    export(fig, "08_loss_curves_all7_series", plot_dir, report, manifest)

def parse_ablation_x(run_group: str, kind: str):
    text = str(run_group)

    if kind == "resolution":
        m = re.search(r"(?:ablation_res|resolution).*?(\d+)", text)
        return int(m.group(1)) if m else np.nan

    if kind == "lowdata":
        m = re.search(r"lowdata_N(\d+)", text)
        return int(m.group(1)) if m else np.nan

    if kind == "loss":
        return text.replace("ablation_loss_", "")

    return np.nan


def plot_ablation(df, metric, kind, title, name, xlabel, plot_dir, report, manifest):
    if df.empty or metric is None:
        return empty_plot(title, "No completed ablation results yet.", name, plot_dir, report, manifest)

    x = df.copy()

    if kind == "resolution":
        x = x[x["run_group"].astype(str).str.contains("ablation_res", case=False, na=False)]
    elif kind == "lowdata":
        x = x[x["run_group"].astype(str).str.contains("ablation_lowdata", case=False, na=False)]
    elif kind == "loss":
        x = x[x["run_group"].astype(str).str.contains("ablation_loss", case=False, na=False)]

    x[metric] = pd.to_numeric(x[metric], errors="coerce")
    x = x.dropna(subset=[metric])

    if x.empty:
        return empty_plot(title, "No completed ablation results yet.", name, plot_dir, report, manifest)

    x["xval"] = x["run_group"].map(lambda z: parse_ablation_x(z, kind))
    x = x.dropna(subset=["xval"])

    ranking = x.groupby("model")[metric].mean().sort_values(ascending=False)
    models = list(ranking.head(8).index)
    x = x[x["model"].isin(models)]

    fig, ax = make_axes((18, 10))
    ax.grid(axis="y", color=GRID, linewidth=0.9)
    ax.grid(axis="x", visible=False)

    endpoints = []

    for model in models:
        one = x[x["model"] == model].groupby("xval", as_index=False)[metric].mean()

        if kind != "loss":
            one = one.sort_values("xval")

        color = model_color(model)

        ax.plot(
            one["xval"].astype(str) if kind == "loss" else one["xval"],
            one[metric],
            marker="o",
            markersize=10,
            linewidth=3.0,
            color=color,
            markeredgecolor=INK,
            markeredgewidth=1.0,
            label=model,
        )

        if len(one):
            endpoints.append((model, float(one[metric].iloc[-1]), color))

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Macro Dice")
    style_title(
        ax,
        title,
        "Top paper-safe methods only. Values are aggregated final test scores.",
    )

    ax.legend(
        loc="lower left",
        frameon=True,
        facecolor=WHITE,
        edgecolor=INK,
        ncol=2,
        title="Models",
        title_fontsize=15,
    )

    export(fig, name, plot_dir, report, manifest)


def plot_val_vs_test(results, history, metric, plot_dir, report, manifest):
    title = "Validation ↔ test consistency"

    if results.empty or history.empty or metric is None:
        return empty_plot(title, "No paired validation and test results yet.", "12_val_vs_test_scatter", plot_dir, report, manifest)

    h_metric = choose_metric(history)
    if h_metric is None:
        return empty_plot(title, "No validation Dice in history files.", "12_val_vs_test_scatter", plot_dir, report, manifest)

    h = history.copy()
    h = ensure_cols(h, ["model", "label_mode", "split", "run_group", "img_size", "seed"])
    h["epoch"] = pd.to_numeric(h["epoch"], errors="coerce")
    h[h_metric] = pd.to_numeric(h[h_metric], errors="coerce")
    h = h.dropna(subset=["epoch", h_metric])

    best_h = (
        h.sort_values(h_metric, ascending=False)
        .groupby(["model", "label_mode", "split", "run_group", "img_size", "seed"], as_index=False)
        .first()
    )

    r = results.copy()
    r = ensure_cols(r, ["model", "label_mode", "split", "run_group", "img_size", "seed"])
    r[metric] = pd.to_numeric(r[metric], errors="coerce")
    r = r.dropna(subset=[metric])

    keys = ["model", "label_mode", "split", "run_group", "img_size", "seed"]

    for col in keys:
        r[col] = r[col].fillna("").astype(str)
        best_h[col] = best_h[col].fillna("").astype(str)

    merged = r.merge(
        best_h[keys + [h_metric]],
        on=keys,
        how="inner",
        suffixes=("_test", "_val"),
    )

    merged = merged[~merged["model"].map(is_oracle)]

    if merged.empty:
        return empty_plot(title, "No paired validation and test results yet.", "12_val_vs_test_scatter", plot_dir, report, manifest)

    fig, ax = make_axes((14, 12))
    ax.grid(True, color=GRID, linewidth=0.9)

    colors = [model_color(m) for m in merged["model"]]

    ax.scatter(
        merged[h_metric],
        merged[metric],
        s=160,
        color=colors,
        edgecolor=INK,
        linewidth=1.2,
        alpha=0.94,
        zorder=5,
    )

    low = min(float(merged[h_metric].min()), float(merged[metric].min())) - 0.02
    high = max(float(merged[h_metric].max()), float(merged[metric].max())) + 0.03

    ax.plot([low, high], [low, high], color=INK, linestyle="--", linewidth=1.7, alpha=0.65)
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)

    labels = [
        f"{r.model}\n{r.label_mode}/{r.split}"
        for r in merged.itertuples()
    ]

    smart_scatter_labels(ax, merged[h_metric], merged[metric], labels)

    ax.set_xlabel("Best validation macro Dice")
    ax.set_ylabel("Final test macro Dice")
    style_title(
        ax,
        title,
        "Dashed diagonal denotes equal validation and test scores. Labels use framed, collision-aware annotations.",
    )

    export(fig, "12_val_vs_test_scatter", plot_dir, report, manifest)


# ============================================================
# MAIN
# ============================================================

def main():
    root = Path("/home/tahiti/uzi")
    stats = root / "STATS"
    tables = stats / "tables"

    plot_dir = stats / "plots_wow"
    report_path = stats / "UZI_WOW_PLOTS_REPORT.pdf"

    plot_dir.mkdir(parents=True, exist_ok=True)

    # Only clear our own previous wow plots.
    for f in plot_dir.glob("*"):
        if f.is_file():
            f.unlink()

    results_path = first_existing([
        tables / "paper_safe_results.csv",
        tables / "canonical_results.csv",
        tables / "all_raw_results.csv",
    ])

    history_path = first_existing([
        tables / "all_history_long.csv",
    ])

    results = read_csv(results_path)
    history = read_csv(history_path)

    if results.empty:
        raise SystemExit(
            "No result table found. First run collect_uzi_stats.py successfully."
        )

    results = ensure_cols(
        results,
        ["model", "label_mode", "split", "run_group", "img_size", "seed", "status_norm"],
    )

    if "status_norm" in results.columns:
        results = results[
            results["status_norm"].astype(str).str.lower().isin(["ok", "done", "complete"])
        ].copy()

    if "source_type" in results.columns:
        test_only = results[results["source_type"].eq("test_metrics")].copy()
        if len(test_only):
            results = test_only

    results = results[~results["model"].map(is_oracle)].copy()
    results = dedupe_results(results)

    if not history.empty:
        history = ensure_cols(
            history,
            ["model", "label_mode", "split", "run_group", "img_size", "seed"],
        )
        history = history[~history["model"].map(is_oracle)].copy()

    metric = choose_metric(results)

    print("=" * 80)
    print("UZI WOW PLOT RENDERER")
    print("time:", stamp())
    print("results:", results_path)
    print("history:", history_path)
    print("metric:", metric)
    print("output:", plot_dir)
    print("=" * 80)

    main_all7_series = results[
        (results["label_mode"].eq("all7"))
        & (results["split"].eq("series"))
    ].copy()

    main_only = main_all7_series[
        main_all7_series["run_group"].astype(str).str.contains("main", case=False, na=False)
    ].copy()

    if len(main_only):
        main_all7_series = main_only

    manifest = []

    with PdfPages(report_path) as report:
        plot_cover(results, metric, plot_dir, report, manifest)

        plot_leaderboard(
            main_all7_series,
            metric,
            "Main benchmark leaderboard",
            "all7 tissue segmentation • series protocol • paper-safe models only",
            "01_main_leaderboard_all7_series",
            plot_dir,
            report,
            manifest,
            top_n=16,
        )

        plot_leaderboard(
            results,
            metric,
            "Global benchmark leaderboard",
            "all completed protocols aggregated by model • paper-safe models only",
            "02_global_leaderboard",
            plot_dir,
            report,
            manifest,
            top_n=18,
        )

        plot_heatmap(results, metric, plot_dir, report, manifest)
        plot_split_dumbbell(results, metric, plot_dir, report, manifest)
        plot_label_modes(results, metric, plot_dir, report, manifest)
        plot_classwise(results, metric, plot_dir, report, manifest)
        plot_learning_curves(history, results, plot_dir, report, manifest)
        plot_loss_curves(history, plot_dir, report, manifest)

        plot_ablation(
            results, metric,
            "resolution",
            "Resolution ablation",
            "09_resolution_ablation",
            "Input resolution",
            plot_dir, report, manifest,
        )

        plot_ablation(
            results, metric,
            "loss",
            "Loss-function ablation",
            "10_loss_ablation",
            "Loss configuration",
            plot_dir, report, manifest,
        )

        plot_ablation(
            results, metric,
            "lowdata",
            "Low-data scaling ablation",
            "11_low_data_ablation",
            "Maximum training images",
            plot_dir, report, manifest,
        )

        plot_val_vs_test(results, history, metric, plot_dir, report, manifest)

    pd.DataFrame(manifest).to_csv(
        stats / "tables" / "wow_plots_manifest.csv",
        index=False,
    )

    summary = {
        "generated_at": stamp(),
        "results_rows": int(len(results)),
        "history_rows": int(len(history)),
        "metric": metric,
        "report": str(report_path),
        "plot_dir": str(plot_dir),
        "figures": manifest,
    }

    with open(stats / "tables" / "wow_plot_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    timestamped = stats / f"UZI_WOW_PLOTS_REPORT_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    shutil.copy2(report_path, timestamped)

    print()
    print("DONE")
    print("PDF report:", report_path)
    print("PNG/PDF figures:", plot_dir)
    print("Manifest:", stats / "tables" / "wow_plots_manifest.csv")


if __name__ == "__main__":
    main()
