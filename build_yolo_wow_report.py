#!/usr/bin/env python3
from __future__ import annotations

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
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


# ============================================================
# PATHS AND VISUAL STYLE
# ============================================================

ROOT = Path("/home/tahiti/uzi")
OUT = ROOT / "STATS" / "YOLO"
PLOTS = OUT / "plots_wow"
QUAL = OUT / "qualitative"
TABLES = OUT / "tables"

BG = "#F7F2F8"
PANEL = "#FFFDFE"
INK = "#211A2C"
MUTED = "#6D6574"
GRID = "#DDD4E1"
WHITE = "#FFFFFF"

MODEL_COLORS = {
    "yolo11n": "#5E2A84",
    "yolo11s": "#8E3A59",
    "yolov8n": "#E56B2F",
    "yolov8s": "#C23B52",
}

FALLBACK_COLORS = [
    "#5E2A84",
    "#008A8A",
    "#E56B2F",
    "#C23B52",
    "#4A6FA5",
    "#6C8E3D",
]

HEATMAP = LinearSegmentedColormap.from_list(
    "uzi_yolo_heat",
    ["#FFF5E9", "#F4C76A", "#E88348", "#B84661", "#55226D"],
    N=256,
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 18,
    "axes.titlesize": 28,
    "axes.labelsize": 21,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 14,
    "figure.titlesize": 32,
    "axes.linewidth": 1.2,
    "savefig.dpi": 320,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

YOLO_RUN_RE = re.compile(
    r"(?P<run_group>"
    r"YOLO_(?P<model>yolo[a-zA-Z0-9_-]+?)_"
    r"(?P<label_mode>all7|muscles4|muscle_union)_"
    r"(?P<split>pseudo_person|series)"
    r")",
    flags=re.IGNORECASE,
)

FINAL_LOG_METRIC_RE = re.compile(
    r"\ball\s+"
    r"(?P<images>\d+)\s+"
    r"(?P<instances>\d+)\s+"
    r"(?P<box_p>[0-9]*\.?[0-9]+)\s+"
    r"(?P<box_r>[0-9]*\.?[0-9]+)\s+"
    r"(?P<box_map50>[0-9]*\.?[0-9]+)\s+"
    r"(?P<box_map5095>[0-9]*\.?[0-9]+)\s+"
    r"(?P<mask_p>[0-9]*\.?[0-9]+)\s+"
    r"(?P<mask_r>[0-9]*\.?[0-9]+)\s+"
    r"(?P<mask_map50>[0-9]*\.?[0-9]+)\s+"
    r"(?P<mask_map5095>[0-9]*\.?[0-9]+)",
    flags=re.MULTILINE,
)

EXIT_RE = re.compile(
    r"END YOLO:\s*(?P<run_group>YOLO_[^\s]+)\s+status=(?P<status>\d+)",
    flags=re.IGNORECASE,
)


# ============================================================
# UTILS
# ============================================================

def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def ensure_dirs():
    for p in [OUT, PLOTS, QUAL, TABLES]:
        p.mkdir(parents=True, exist_ok=True)


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text)).strip("_")


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text).lower())


def natural_key(value):
    return [
        int(x) if x.isdigit() else x.lower()
        for x in re.split(r"(\d+)", str(value))
    ]


def read_csv(path: Path) -> pd.DataFrame:
    if not path or not path.exists():
        return pd.DataFrame()

    for kwargs in [{}, {"encoding": "utf-8"}, {"encoding": "latin1"}]:
        try:
            df = pd.read_csv(path, **kwargs)
            df.columns = [str(c).strip() for c in df.columns]
            return df
        except Exception:
            pass

    return pd.DataFrame()


def model_color(model: str) -> str:
    x = str(model).lower()

    if x in MODEL_COLORS:
        return MODEL_COLORS[x]

    idx = abs(hash(x)) % len(FALLBACK_COLORS)
    return FALLBACK_COLORS[idx]


def pretty_model(model: str) -> str:
    return str(model).replace("yolo", "YOLO")


def status_text(row) -> str:
    code = row.get("exit_code", np.nan)
    state = str(row.get("status", "")).strip()

    if pd.notna(code):
        try:
            code = int(code)
            if code == 0:
                return "complete"
            return f"partial metrics · exit {code}"
        except Exception:
            pass

    if state:
        return state.replace("_", " ")

    return "metrics available"


def label_for_row(row) -> str:
    return (
        f"{pretty_model(row['model'])}  |  "
        f"{row['label_mode']}  |  "
        f"{str(row['split']).replace('_', ' ')}"
    )


def make_axes(figsize=(16, 9), grid_axis="x"):
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)

    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)

    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)
    ax.tick_params(colors=INK)

    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.9)
        ax.set_axisbelow(True)

    return fig, ax


def style_title(ax, title: str, subtitle: str = ""):
    ax.set_title(
        title,
        loc="left",
        pad=28,
        fontsize=29,
        fontweight="bold",
        color=INK,
    )

    if subtitle:
        ax.text(
            0,
            1.017,
            subtitle,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=15,
            color=MUTED,
        )


def number_box(ax, x, y, text, ha="left", va="center", fontsize=13, offset=(0, 0), edge="#211A2C"):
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
            boxstyle="round,pad=0.33,rounding_size=0.14",
            facecolor=WHITE,
            edgecolor=edge,
            linewidth=1.5,
            alpha=0.98,
        ),
        zorder=20,
    )


def save_figure(fig, name: str, folder: Path, report: PdfPages, manifest: list[dict]):
    png = folder / f"{name}.png"
    pdf = folder / f"{name}.pdf"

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


def placeholder(title: str, message: str, name: str, folder: Path, report: PdfPages, manifest: list[dict]):
    fig, ax = make_axes((15, 7), grid_axis=None)
    ax.axis("off")

    ax.text(
        0.5,
        0.62,
        title,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=30,
        fontweight="bold",
        color=INK,
    )

    ax.text(
        0.5,
        0.40,
        message,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=18,
        color=MUTED,
        bbox=dict(
            boxstyle="round,pad=0.50,rounding_size=0.18",
            facecolor=WHITE,
            edgecolor=INK,
            linewidth=1.3,
        ),
    )

    save_figure(fig, name, folder, report, manifest)


# ============================================================
# METADATA AND CSV PARSING
# ============================================================

def parse_yolo_meta(text: str) -> dict:
    match = YOLO_RUN_RE.search(str(text))

    if match:
        d = match.groupdict()
        return {
            "run_group": d["run_group"],
            "model": d["model"].lower(),
            "label_mode": d["label_mode"].lower(),
            "split": d["split"].lower(),
        }

    raw = str(text).lower()

    model_match = re.search(r"(yolo[a-z0-9_-]+)", raw)
    model = model_match.group(1) if model_match else "unknown_yolo"

    label_mode = "unknown"
    for cand in ["muscle_union", "muscles4", "all7"]:
        if cand in raw:
            label_mode = cand
            break

    split = "pseudo_person" if "pseudo_person" in raw else ("series" if "series" in raw else "unknown")

    return {
        "run_group": f"YOLO_{model}_{label_mode}_{split}",
        "model": model,
        "label_mode": label_mode,
        "split": split,
    }


def find_column(df: pd.DataFrame, aliases: list[str]) -> str | None:
    lookup = {norm(col): col for col in df.columns}

    for alias in aliases:
        if alias in lookup:
            return lookup[alias]

    return None


def metric_columns(df: pd.DataFrame) -> dict:
    return {
        "box_p": find_column(df, ["metricsprecisionb", "boxp"]),
        "box_r": find_column(df, ["metricsrecallb", "boxr"]),
        "box_map50": find_column(df, ["metricsmap50b", "boxmap50"]),
        "box_map5095": find_column(df, ["metricsmap5095b", "boxmap5095"]),
        "mask_p": find_column(df, ["metricsprecisionm", "maskp"]),
        "mask_r": find_column(df, ["metricsrecallm", "maskr"]),
        "mask_map50": find_column(df, ["metricsmap50m", "maskmap50"]),
        "mask_map5095": find_column(df, ["metricsmap5095m", "maskmap5095"]),
    }


def train_columns(df: pd.DataFrame) -> dict:
    return {
        "epoch": find_column(df, ["epoch"]),
        "train_box_loss": find_column(df, ["trainboxloss"]),
        "train_seg_loss": find_column(df, ["trainsegloss"]),
        "train_cls_loss": find_column(df, ["trainclsloss"]),
        "train_dfl_loss": find_column(df, ["traindflloss"]),
    }


def parse_results_csv(path: Path) -> tuple[dict | None, pd.DataFrame]:
    df = read_csv(path)

    if df.empty:
        return None, pd.DataFrame()

    cols = metric_columns(df)
    any_metric = [c for c in cols.values() if c is not None]

    if not any_metric:
        return None, pd.DataFrame()

    meta = parse_yolo_meta(str(path))

    numeric = df.copy()
    for col in numeric.columns:
        numeric[col] = pd.to_numeric(numeric[col], errors="ignore")

    valid = numeric.copy()
    valid["_valid_metric"] = False

    for col in any_metric:
        valid["_valid_metric"] |= pd.to_numeric(valid[col], errors="coerce").notna()

    valid = valid[valid["_valid_metric"]]

    if valid.empty:
        return None, pd.DataFrame()

    row = valid.iloc[-1]
    tcols = train_columns(numeric)

    record = {
        **meta,
        "source_type": "results_csv",
        "source_file": str(path),
        "source_dir": str(path.parent),
        "mtime": datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
    }

    epoch_col = tcols["epoch"]
    record["epoch"] = pd.to_numeric(pd.Series([row[epoch_col]]), errors="coerce").iloc[0] if epoch_col else np.nan

    for name, col in cols.items():
        record[name] = pd.to_numeric(pd.Series([row[col]]), errors="coerce").iloc[0] if col else np.nan

    history = pd.DataFrame({
        "epoch": pd.to_numeric(numeric[epoch_col], errors="coerce") if epoch_col else np.arange(len(numeric)),
        "box_map5095": pd.to_numeric(numeric[cols["box_map5095"]], errors="coerce") if cols["box_map5095"] else np.nan,
        "mask_map5095": pd.to_numeric(numeric[cols["mask_map5095"]], errors="coerce") if cols["mask_map5095"] else np.nan,
        "train_box_loss": pd.to_numeric(numeric[tcols["train_box_loss"]], errors="coerce") if tcols["train_box_loss"] else np.nan,
        "train_seg_loss": pd.to_numeric(numeric[tcols["train_seg_loss"]], errors="coerce") if tcols["train_seg_loss"] else np.nan,
        "train_cls_loss": pd.to_numeric(numeric[tcols["train_cls_loss"]], errors="coerce") if tcols["train_cls_loss"] else np.nan,
        "train_dfl_loss": pd.to_numeric(numeric[tcols["train_dfl_loss"]], errors="coerce") if tcols["train_dfl_loss"] else np.nan,
    })

    for key, value in meta.items():
        history[key] = value

    history["source_file"] = str(path)

    return record, history


def load_job_statuses(root: Path) -> dict[str, int]:
    out = {}

    for file in root.glob("runs_*/_job_status.csv"):
        df = read_csv(file)

        if df.empty:
            continue

        cols = {norm(c): c for c in df.columns}
        job_col = cols.get("job") or cols.get("name") or cols.get("run")
        status_col = cols.get("status") or cols.get("exitcode")

        if not job_col or not status_col:
            continue

        for row in df.itertuples(index=False):
            data = row._asdict()
            job = str(data.get(job_col, "")).strip()
            status = pd.to_numeric(pd.Series([data.get(status_col)]), errors="coerce").iloc[0]

            if job and pd.notna(status):
                out[job] = int(status)

    return out


def parse_log_metrics(path: Path) -> dict | None:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None

    meta = parse_yolo_meta(text + "\n" + str(path))

    matches = list(FINAL_LOG_METRIC_RE.finditer(text))
    if not matches:
        return None

    data = matches[-1].groupdict()
    exit_matches = list(EXIT_RE.finditer(text))

    exit_code = np.nan
    for match in reversed(exit_matches):
        if match.group("run_group").lower() == meta["run_group"].lower():
            exit_code = int(match.group("status"))
            break

    record = {
        **meta,
        "source_type": "log_fallback",
        "source_file": str(path),
        "source_dir": "",
        "mtime": datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
        "epoch": np.nan,
        "images": int(data["images"]),
        "instances": int(data["instances"]),
        "box_p": float(data["box_p"]),
        "box_r": float(data["box_r"]),
        "box_map50": float(data["box_map50"]),
        "box_map5095": float(data["box_map5095"]),
        "mask_p": float(data["mask_p"]),
        "mask_r": float(data["mask_r"]),
        "mask_map50": float(data["mask_map50"]),
        "mask_map5095": float(data["mask_map5095"]),
        "exit_code": exit_code,
    }

    return record


def collect_yolo(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    job_status = load_job_statuses(root)

    records = []
    histories = []

    for run_root in sorted(root.glob("runs_*")):
        if not run_root.is_dir():
            continue

        for results_file in run_root.rglob("results.csv"):
            low = str(results_file).lower()

            if "yolo" not in low:
                # still allow a YOLO Ultralytics CSV if columns prove it.
                tmp = read_csv(results_file)
                if find_column(tmp, ["metricsmap5095m"]) is None and find_column(tmp, ["metricsmap5095b"]) is None:
                    continue

            record, history = parse_results_csv(results_file)

            if record is None:
                continue

            record["run_root"] = run_root.name
            records.append(record)

            if not history.empty:
                history["run_root"] = run_root.name
                histories.append(history)

    raw = pd.DataFrame(records)

    # Logs are a fallback only when no results.csv record exists for the same run group.
    csv_run_groups = set(raw["run_group"].astype(str)) if len(raw) else set()

    log_files = list((root / "logs_runs").glob("*[Yy][Oo][Ll][Oo]*.log"))

    for log in sorted(log_files):
        record = parse_log_metrics(log)

        if record is None:
            continue

        if record["run_group"] in csv_run_groups:
            continue

        record["run_root"] = "log_fallback"
        records.append(record)

    raw = pd.DataFrame(records)

    if raw.empty:
        return raw, pd.concat(histories, ignore_index=True) if histories else pd.DataFrame()

    raw["exit_code"] = raw.get("exit_code", np.nan)

    for i, row in raw.iterrows():
        if pd.isna(raw.at[i, "exit_code"]):
            code = job_status.get(str(row["run_group"]), np.nan)
            raw.at[i, "exit_code"] = code

    def state(row):
        code = row.get("exit_code", np.nan)

        has_metrics = any(
            pd.notna(row.get(c, np.nan))
            for c in ["mask_map5095", "box_map5095", "mask_map50", "box_map50"]
        )

        if pd.notna(code):
            try:
                code = int(code)
                if code == 0:
                    return "complete"
                if has_metrics:
                    return f"partial_metrics_exit_{code}"
                return f"failed_exit_{code}"
            except Exception:
                pass

        return "metrics_available" if has_metrics else "no_metrics"

    raw["status"] = raw.apply(state, axis=1)

    # Prefer full runs, then results.csv over log fallback, then most recently modified.
    raw["_full_priority"] = np.where(raw["run_root"].eq("runs_FULL_SIDELOAD_SAFE"), 0, 1)
    raw["_source_priority"] = np.where(raw["source_type"].eq("results_csv"), 0, 1)
    raw["_mtime_dt"] = pd.to_datetime(raw["mtime"], errors="coerce")

    canonical = (
        raw.sort_values(["_full_priority", "_source_priority", "_mtime_dt"], ascending=[True, True, False])
        .drop_duplicates(subset=["model", "label_mode", "split"], keep="first")
        .drop(columns=["_full_priority", "_source_priority", "_mtime_dt"])
        .reset_index(drop=True)
    )

    history_df = pd.concat(histories, ignore_index=True) if histories else pd.DataFrame()

    return canonical, history_df


# ============================================================
# WOW PLOTS
# ============================================================

def plot_cover(df, report, manifest):
    fig, ax = make_axes((16, 9), grid_axis=None)
    ax.axis("off")

    top_model = "—"
    top_score = np.nan

    if len(df) and df["mask_map5095"].notna().any():
        best = df.sort_values("mask_map5095", ascending=False).iloc[0]
        top_model = pretty_model(best["model"])
        top_score = float(best["mask_map5095"])

    ax.text(
        0.06,
        0.78,
        "YOLO\nSEGMENTATION ATLAS",
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=44,
        fontweight="bold",
        color=INK,
        linespacing=0.85,
    )

    ax.text(
        0.06,
        0.48,
        "Instance-segmentation metrics, training curves,\nand qualitative validation mosaics",
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=21,
        color=MUTED,
        linespacing=1.4,
    )

    cards = [
        ("Configurations with metrics", str(len(df)), "#5E2A84"),
        ("Best mask mAP50-95", f"{top_score:.4f}" if np.isfinite(top_score) else "—", "#008A8A"),
        ("Leading configuration", top_model, "#C23B52"),
    ]

    y = 0.71
    for label, value, color in cards:
        ax.text(
            0.62,
            y + 0.07,
            label,
            transform=ax.transAxes,
            fontsize=14,
            color=MUTED,
            ha="left",
        )

        ax.text(
            0.62,
            y,
            value,
            transform=ax.transAxes,
            fontsize=23 if label != "Leading configuration" else 18,
            color=INK,
            fontweight="bold",
            ha="left",
            va="center",
            bbox=dict(
                boxstyle="round,pad=0.46,rounding_size=0.18",
                facecolor=WHITE,
                edgecolor=color,
                linewidth=2.0,
            ),
        )
        y -= 0.20

    ax.text(
        0.06,
        0.12,
        f"Generated {now()}",
        transform=ax.transAxes,
        fontsize=15,
        color=MUTED,
    )

    save_figure(fig, "00_yolo_cover", PLOTS, report, manifest)


def plot_mask_leaderboard(df, report, manifest):
    title = "YOLO segmentation leaderboard"

    x = df.copy()
    x["mask_map5095"] = pd.to_numeric(x["mask_map5095"], errors="coerce")
    x = x.dropna(subset=["mask_map5095"])

    if x.empty:
        return placeholder(title, "No mask mAP50-95 metrics were found.", "01_mask_map5095_leaderboard", PLOTS, report, manifest)

    x["label"] = x.apply(label_for_row, axis=1)
    x = x.sort_values("mask_map5095", ascending=True)

    fig_h = max(8, 0.82 * len(x) + 3)
    fig, ax = make_axes((18, fig_h), grid_axis="x")

    bars = ax.barh(
        x["label"],
        x["mask_map5095"],
        color=[model_color(m) for m in x["model"]],
        edgecolor=INK,
        linewidth=0.9,
    )

    left = max(0, float(x["mask_map5095"].min()) - 0.07)
    right = min(1.04, float(x["mask_map5095"].max()) + 0.16)

    ax.set_xlim(left, right)
    ax.set_xlabel("Mask mAP50-95")

    style_title(
        ax,
        title,
        "Rows with non-zero exit codes are retained when final validation metrics were successfully produced.",
    )

    for bar, row in zip(bars, x.to_dict("records")):
        y = bar.get_y() + bar.get_height() / 2
        value = float(row["mask_map5095"])

        number_box(
            ax,
            value,
            y,
            f"{value:.4f}\n{status_text(row)}",
            fontsize=12,
            offset=(12, 0),
            edge=model_color(row["model"]),
        )

    export_note = (
        "Metric: mask mAP50-95. Values are not mixed with Dice from the non-YOLO segmentation benchmark."
    )

    ax.text(
        0.0,
        -0.12,
        export_note,
        transform=ax.transAxes,
        fontsize=13,
        color=MUTED,
        ha="left",
    )

    save_figure(fig, "01_mask_map5095_leaderboard", PLOTS, report, manifest)


def plot_box_mask_dumbbell(df, report, manifest):
    title = "Box versus mask mAP50"

    x = df.copy()
    x["box_map50"] = pd.to_numeric(x["box_map50"], errors="coerce")
    x["mask_map50"] = pd.to_numeric(x["mask_map50"], errors="coerce")
    x = x.dropna(subset=["box_map50", "mask_map50"])

    if x.empty:
        return placeholder(title, "No paired box/mask mAP50 values found.", "02_box_mask_map50", PLOTS, report, manifest)

    x["label"] = x.apply(label_for_row, axis=1)
    x = x.assign(gap=x["mask_map50"] - x["box_map50"]).sort_values("gap")

    fig_h = max(8, 0.86 * len(x) + 3)
    fig, ax = make_axes((18, fig_h), grid_axis="x")

    y = np.arange(len(x))

    for i, row in enumerate(x.to_dict("records")):
        color = model_color(row["model"])

        ax.plot(
            [row["box_map50"], row["mask_map50"]],
            [i, i],
            color=color,
            linewidth=4.0,
            alpha=0.84,
            zorder=2,
        )

        ax.scatter(
            row["box_map50"],
            i,
            color=WHITE,
            edgecolor=color,
            linewidth=2.6,
            s=190,
            zorder=4,
        )

        ax.scatter(
            row["mask_map50"],
            i,
            color=color,
            edgecolor=INK,
            linewidth=1.0,
            s=190,
            zorder=5,
        )

        number_box(
            ax,
            row["box_map50"],
            i,
            f"{row['box_map50']:.3f}",
            ha="right",
            fontsize=11,
            offset=(-12, 0),
            edge=color,
        )

        number_box(
            ax,
            row["mask_map50"],
            i,
            f"{row['mask_map50']:.3f}",
            ha="left",
            fontsize=11,
            offset=(12, 0),
            edge=color,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(x["label"])
    ax.set_xlim(
        max(0, min(x["box_map50"].min(), x["mask_map50"].min()) - 0.08),
        min(1.04, max(x["box_map50"].max(), x["mask_map50"].max()) + 0.10),
    )

    ax.set_xlabel("mAP50")

    style_title(
        ax,
        title,
        "White marker = box detection. Filled marker = segmentation mask.",
    )

    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor=WHITE,
                   markeredgecolor=INK, markersize=12, label="Box mAP50"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor=INK,
                   markeredgecolor=INK, markersize=12, label="Mask mAP50"),
        ],
        loc="lower right",
        frameon=True,
        facecolor=WHITE,
        edgecolor=INK,
    )

    save_figure(fig, "02_box_mask_map50", PLOTS, report, manifest)


def smart_scatter_labels(ax, xs, ys, labels, colors):
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    offsets = [
        (12, 12), (12, 32), (12, -18), (30, 10),
        (-12, 12), (-12, 32), (-12, -18), (26, -22),
        (12, 52), (44, 24),
    ]

    occupied = []

    for x, y, label, color in zip(xs, ys, labels, colors):
        chosen = None

        for off in offsets:
            ann = ax.annotate(
                label,
                xy=(x, y),
                xytext=off,
                textcoords="offset points",
                ha="left" if off[0] >= 0 else "right",
                va="center",
                fontsize=11,
                color=INK,
                bbox=dict(
                    boxstyle="round,pad=0.28,rounding_size=0.14",
                    facecolor=WHITE,
                    edgecolor=color,
                    linewidth=1.4,
                    alpha=0.98,
                ),
                arrowprops=dict(
                    arrowstyle="-",
                    color=color,
                    linewidth=1.0,
                ),
                zorder=20,
            )

            fig.canvas.draw()
            box = ann.get_window_extent(renderer).expanded(1.04, 1.10)

            if not any(box.overlaps(old) for old in occupied):
                occupied.append(box)
                chosen = ann
                break

            ann.remove()

        if chosen is None:
            ax.annotate(
                label,
                xy=(x, y),
                xytext=(12, 12),
                textcoords="offset points",
                fontsize=11,
                color=INK,
                bbox=dict(
                    boxstyle="round,pad=0.28",
                    facecolor=WHITE,
                    edgecolor=color,
                    linewidth=1.4,
                ),
                zorder=20,
            )


def plot_precision_recall(df, report, manifest):
    title = "Mask precision–recall profile"

    x = df.copy()
    x["mask_p"] = pd.to_numeric(x["mask_p"], errors="coerce")
    x["mask_r"] = pd.to_numeric(x["mask_r"], errors="coerce")
    x["mask_map5095"] = pd.to_numeric(x["mask_map5095"], errors="coerce")

    x = x.dropna(subset=["mask_p", "mask_r"])

    if x.empty:
        return placeholder(title, "No mask precision/recall pairs found.", "03_mask_precision_recall", PLOTS, report, manifest)

    fig, ax = make_axes((14, 12), grid_axis="both")

    sizes = 130 + 750 * x["mask_map5095"].fillna(x["mask_map5095"].median()).clip(0, 1)

    ax.scatter(
        x["mask_p"],
        x["mask_r"],
        s=sizes,
        color=[model_color(m) for m in x["model"]],
        edgecolor=INK,
        linewidth=1.4,
        alpha=0.93,
        zorder=5,
    )

    smart_scatter_labels(
        ax,
        x["mask_p"],
        x["mask_r"],
        [
            f"{pretty_model(r.model)}\n"
            f"{r.label_mode}/{str(r.split).replace('_', ' ')}\n"
            f"mAP50-95={r.mask_map5095:.3f}"
            for r in x.itertuples()
        ],
        [model_color(m) for m in x["model"]],
    )

    ax.set_xlabel("Mask precision")
    ax.set_ylabel("Mask recall")
    ax.set_xlim(max(0, x["mask_p"].min() - 0.08), min(1.02, x["mask_p"].max() + 0.10))
    ax.set_ylim(max(0, x["mask_r"].min() - 0.08), min(1.02, x["mask_r"].max() + 0.10))

    style_title(
        ax,
        title,
        "Marker area encodes mask mAP50-95. Bounded labels use a collision-aware placement strategy.",
    )

    save_figure(fig, "03_mask_precision_recall", PLOTS, report, manifest)


def plot_protocol_heatmap(df, report, manifest):
    title = "YOLO mask mAP50-95 across task formulations"

    x = df.copy()
    x["mask_map5095"] = pd.to_numeric(x["mask_map5095"], errors="coerce")
    x = x.dropna(subset=["mask_map5095"])

    if x.empty:
        return placeholder(title, "No mask mAP50-95 metrics found.", "04_protocol_heatmap", PLOTS, report, manifest)

    x["condition"] = x["label_mode"].astype(str).str.replace("_", " ") + "\n" + x["split"].astype(str).str.replace("_", " ")

    pivot = x.pivot_table(
        index="model",
        columns="condition",
        values="mask_map5095",
        aggfunc="mean",
    )

    if pivot.empty:
        return placeholder(title, "No condition matrix could be built.", "04_protocol_heatmap", PLOTS, report, manifest)

    pivot["__mean__"] = pivot.mean(axis=1)
    pivot = pivot.sort_values("__mean__", ascending=False).drop(columns="__mean__")

    fig_w = max(15, 2.6 * len(pivot.columns))
    fig_h = max(8, 1.15 * len(pivot.index) + 4)

    fig, ax = make_axes((fig_w, fig_h), grid_axis=None)
    ax.grid(False)

    values = pivot.to_numpy(dtype=float)
    im = ax.imshow(np.ma.masked_invalid(values), aspect="auto", cmap=HEATMAP, vmin=0.0, vmax=max(0.25, np.nanmax(values)))

    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels([pretty_model(m) for m in pivot.index])

    style_title(
        ax,
        title,
        "Only YOLO segmentation metrics are shown. Empty cells indicate unavailable or incomplete runs.",
    )

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            value = values[i, j]
            if np.isfinite(value):
                number_box(
                    ax,
                    j,
                    i,
                    f"{value:.3f}",
                    ha="center",
                    va="center",
                    fontsize=12,
                    edge=model_color(pivot.index[i]),
                )

    cbar = fig.colorbar(im, ax=ax, pad=0.025)
    cbar.set_label("Mask mAP50-95", fontsize=18)
    cbar.ax.tick_params(labelsize=14)

    save_figure(fig, "04_protocol_heatmap", PLOTS, report, manifest)


def endpoint_labels(ax, endpoints):
    if not endpoints:
        return

    endpoints = sorted(endpoints, key=lambda z: z["value"])
    values = [e["value"] for e in endpoints]

    yrange = max(max(values) - min(values), 0.03)
    min_gap = max(yrange * 0.12, 0.012)

    targets = []
    for e in endpoints:
        target = e["value"] if not targets else max(e["value"], targets[-1] + min_gap)
        targets.append(target)

    xmax = max(e["epoch"] for e in endpoints)
    ax.set_xlim(right=xmax + max(5, xmax * 0.35))

    for e, target in zip(endpoints, targets):
        ax.annotate(
            f"{pretty_model(e['model'])}\n{e['value']:.4f}",
            xy=(e["epoch"], e["value"]),
            xytext=(xmax + max(1.2, xmax * 0.08), target),
            textcoords="data",
            ha="left",
            va="center",
            fontsize=11,
            color=INK,
            clip_on=False,
            bbox=dict(
                boxstyle="round,pad=0.30,rounding_size=0.14",
                facecolor=WHITE,
                edgecolor=e["color"],
                linewidth=1.6,
            ),
            arrowprops=dict(
                arrowstyle="-",
                color=e["color"],
                linewidth=1.2,
            ),
            zorder=20,
        )


def plot_training_curves(history, report, manifest):
    if history.empty:
        return placeholder(
            "YOLO learning curves",
            "No Ultralytics results.csv histories were available.",
            "05_training_curves",
            PLOTS,
            report,
            manifest,
        )

    conditions = (
        history[["label_mode", "split"]]
        .drop_duplicates()
        .sort_values(["label_mode", "split"])
        .to_dict("records")
    )

    for cond in conditions:
        x = history[
            (history["label_mode"] == cond["label_mode"])
            & (history["split"] == cond["split"])
        ].copy()

        x["epoch"] = pd.to_numeric(x["epoch"], errors="coerce")
        x["mask_map5095"] = pd.to_numeric(x["mask_map5095"], errors="coerce")
        x = x.dropna(subset=["epoch", "mask_map5095"])

        if x.empty:
            continue

        title = f"YOLO learning curves: {cond['label_mode']} / {cond['split'].replace('_', ' ')}"

        fig, ax = make_axes((18, 10), grid_axis="y")
        ax.grid(axis="x", visible=False)

        endpoints = []

        for model in sorted(x["model"].unique()):
            one = x[x["model"] == model].sort_values("epoch")
            color = model_color(model)

            ax.plot(
                one["epoch"],
                one["mask_map5095"],
                color=color,
                linewidth=3.0,
                label=pretty_model(model),
            )

            last = one.iloc[-1]

            ax.scatter(
                last["epoch"],
                last["mask_map5095"],
                color=color,
                edgecolor=INK,
                linewidth=1.0,
                s=95,
                zorder=6,
            )

            endpoints.append({
                "model": model,
                "epoch": float(last["epoch"]),
                "value": float(last["mask_map5095"]),
                "color": color,
            })

        endpoint_labels(ax, endpoints)

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Mask mAP50-95")

        style_title(
            ax,
            title,
            "Curves come directly from Ultralytics results.csv. Endpoint values are framed and displaced to avoid overlap.",
        )

        ax.legend(
            loc="lower left",
            frameon=True,
            facecolor=WHITE,
            edgecolor=INK,
        )

        save_figure(
            fig,
            f"05_curve_{safe_name(cond['label_mode'])}_{safe_name(cond['split'])}",
            PLOTS,
            report,
            manifest,
        )


def plot_seg_loss_curves(history, report, manifest):
    if history.empty or "train_seg_loss" not in history.columns:
        return placeholder(
            "YOLO segmentation-loss curves",
            "No train/seg_loss column was available in Ultralytics results.csv.",
            "06_segmentation_loss_curves",
            PLOTS,
            report,
            manifest,
        )

    x = history.copy()
    x["epoch"] = pd.to_numeric(x["epoch"], errors="coerce")
    x["train_seg_loss"] = pd.to_numeric(x["train_seg_loss"], errors="coerce")
    x = x.dropna(subset=["epoch", "train_seg_loss"])

    if x.empty:
        return placeholder(
            "YOLO segmentation-loss curves",
            "No numeric segmentation-loss values were available.",
            "06_segmentation_loss_curves",
            PLOTS,
            report,
            manifest,
        )

    fig, ax = make_axes((18, 10), grid_axis="y")
    ax.grid(axis="x", visible=False)

    for model in sorted(x["model"].unique()):
        one = x[x["model"] == model].sort_values("epoch")

        ax.plot(
            one["epoch"],
            one["train_seg_loss"],
            color=model_color(model),
            linewidth=3.0,
            label=pretty_model(model),
        )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Train segmentation loss")

    style_title(
        ax,
        "YOLO segmentation-loss trajectories",
        "Loss scales may differ across task formulations; use this figure for convergence diagnostics, not direct cross-task ranking.",
    )

    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor=WHITE,
        edgecolor=INK,
        ncol=2,
    )

    save_figure(fig, "06_segmentation_loss_curves", PLOTS, report, manifest)


def plot_status(df, report, manifest):
    title = "YOLO execution-status audit"

    counts = (
        df["status"]
        .value_counts(dropna=False)
        .rename_axis("status")
        .reset_index(name="count")
        .sort_values("count")
    )

    fig_h = max(6, 1.2 * len(counts) + 3)
    fig, ax = make_axes((15, fig_h), grid_axis="x")

    bars = ax.barh(
        counts["status"],
        counts["count"],
        color="#6D3A9C",
        edgecolor=INK,
        linewidth=0.9,
    )

    ax.set_xlabel("Number of configurations")

    style_title(
        ax,
        title,
        "Partial metrics remain visible when a YOLO process exited after producing final validation output.",
    )

    for bar, value in zip(bars, counts["count"]):
        number_box(
            ax,
            float(value),
            bar.get_y() + bar.get_height() / 2,
            str(int(value)),
            fontsize=14,
            offset=(12, 0),
            edge="#6D3A9C",
        )

    save_figure(fig, "07_yolo_status_audit", PLOTS, report, manifest)


# ============================================================
# QUALITATIVE ATLAS
# ============================================================

def find_run_directory(row) -> Path | None:
    source_dir = Path(str(row.get("source_dir", "")))

    if source_dir.exists():
        return source_dir

    target = str(row["run_group"])

    for run_root in ROOT.glob("runs_*"):
        direct = run_root / target
        if direct.exists():
            return direct

        for p in run_root.rglob(target):
            if p.is_dir():
                return p

    return None


def batch_index(path: Path) -> int:
    match = re.search(r"val_batch(\d+)", path.name.lower())

    if match:
        return int(match.group(1))

    return 9999


def find_qualitative_pairs(row) -> list[dict]:
    base = find_run_directory(row)

    if base is None:
        return []

    candidates = []

    for pattern in ["val_batch*_pred.jpg", "val_batch*_pred.png", "*_pred.jpg", "*_pred.png"]:
        candidates.extend(base.rglob(pattern))

    candidates = sorted(set(candidates), key=lambda p: (batch_index(p), natural_key(p)))

    pairs = []

    for pred in candidates:
        if pred.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue

        labels_name = pred.name.replace("_pred", "_labels")
        labels = pred.with_name(labels_name)

        pairs.append({
            "batch": batch_index(pred),
            "pred": pred,
            "labels": labels if labels.exists() else None,
        })

    return pairs[:6]


def draw_image_tile(ax, image_path: Path | None, title: str, subtitle: str, edge_color: str):
    ax.set_facecolor(PANEL)
    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_visible(False)

    if image_path is None:
        ax.text(
            0.5,
            0.5,
            "Image not found",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=18,
            color=MUTED,
            bbox=dict(
                boxstyle="round,pad=0.45",
                facecolor=WHITE,
                edgecolor=edge_color,
                linewidth=1.8,
            ),
        )
    else:
        try:
            with Image.open(image_path) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                ax.imshow(im)
        except Exception as exc:
            ax.text(
                0.5,
                0.5,
                f"Cannot load image\n{exc}",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=14,
                color=INK,
            )

    ax.add_patch(
        Rectangle(
            (0.004, 0.004),
            0.992,
            0.992,
            transform=ax.transAxes,
            fill=False,
            edgecolor=edge_color,
            linewidth=3.0,
            zorder=10,
        )
    )

    ax.text(
        0.02,
        0.975,
        title,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=15,
        fontweight="bold",
        color=INK,
        bbox=dict(
            boxstyle="round,pad=0.32,rounding_size=0.12",
            facecolor=WHITE,
            edgecolor=edge_color,
            linewidth=1.6,
            alpha=0.98,
        ),
        zorder=15,
    )

    if subtitle:
        ax.text(
            0.02,
            0.02,
            subtitle,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=10,
            color=INK,
            bbox=dict(
                boxstyle="round,pad=0.20",
                facecolor=WHITE,
                edgecolor=INK,
                linewidth=0.8,
                alpha=0.95,
            ),
            zorder=15,
        )


def save_qual_page(fig, name: str, report: PdfPages, manifest: list[dict]):
    png = QUAL / f"{name}.png"
    pdf = QUAL / f"{name}.pdf"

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


def render_protocol_comparison(protocol_df: pd.DataFrame, protocol_name: str, report: PdfPages, manifest: list[dict]):
    visuals = []

    for _, row in protocol_df.iterrows():
        pairs = find_qualitative_pairs(row)

        if not pairs:
            continue

        choice = next((p for p in pairs if p["batch"] == 0), pairs[0])

        visuals.append({
            "model": row["model"],
            "label_mode": row["label_mode"],
            "split": row["split"],
            "score": row.get("mask_map5095", np.nan),
            "status": status_text(row),
            "pred": choice["pred"],
            "labels": choice["labels"],
            "batch": choice["batch"],
        })

    if not visuals:
        return

    ncols = 2
    nrows = math.ceil(len(visuals) / ncols)

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(ncols * 8.2, nrows * 5.9 + 1.5),
        squeeze=False,
    )

    fig.patch.set_facecolor(BG)

    fig.suptitle(
        f"YOLO qualitative comparison | {protocol_name}",
        x=0.02,
        y=0.985,
        ha="left",
        va="top",
        fontsize=29,
        fontweight="bold",
        color=INK,
    )

    fig.text(
        0.02,
        0.945,
        "Validation prediction mosaics saved by Ultralytics. "
        "Use comparisons only within this shared label/split protocol.",
        ha="left",
        va="top",
        fontsize=15,
        color=MUTED,
    )

    for ax, item in zip(axes.ravel(), visuals):
        score = item["score"]

        title = (
            f"{pretty_model(item['model'])}\n"
            f"Mask mAP50-95: {score:.4f}" if pd.notna(score)
            else f"{pretty_model(item['model'])}\nMask metric unavailable"
        )

        subtitle = f"val batch {item['batch']} · {item['status']}"

        draw_image_tile(
            ax,
            item["pred"],
            title,
            subtitle,
            model_color(item["model"]),
        )

    for ax in axes.ravel()[len(visuals):]:
        ax.set_axis_off()

    fig.subplots_adjust(
        left=0.02,
        right=0.985,
        top=0.89,
        bottom=0.04,
        wspace=0.05,
        hspace=0.08,
    )

    save_qual_page(
        fig,
        f"01_protocol_{safe_name(protocol_name)}",
        report,
        manifest,
    )


def render_method_story(row, report: PdfPages, manifest: list[dict]):
    pairs = find_qualitative_pairs(row)

    if not pairs:
        return

    nrows = len(pairs)
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=2,
        figsize=(17, nrows * 5.3 + 1.7),
        squeeze=False,
    )

    fig.patch.set_facecolor(BG)

    score = row.get("mask_map5095", np.nan)
    score_text = f"{score:.4f}" if pd.notna(score) else "unavailable"

    fig.suptitle(
        f"{pretty_model(row['model'])} visual storyboard",
        x=0.02,
        y=0.985,
        ha="left",
        va="top",
        fontsize=29,
        fontweight="bold",
        color=INK,
    )

    fig.text(
        0.02,
        0.945,
        f"{row['label_mode']} / {str(row['split']).replace('_', ' ')} · "
        f"Mask mAP50-95 = {score_text} · {status_text(row)}",
        ha="left",
        va="top",
        fontsize=15,
        color=MUTED,
    )

    color = model_color(row["model"])

    for i, pair in enumerate(pairs):
        draw_image_tile(
            axes[i, 0],
            pair["labels"],
            f"Ground-truth labels · val batch {pair['batch']}",
            "Ultralytics validation label mosaic",
            color,
        )

        draw_image_tile(
            axes[i, 1],
            pair["pred"],
            f"Predicted masks · val batch {pair['batch']}",
            "Ultralytics prediction mosaic",
            color,
        )

    fig.subplots_adjust(
        left=0.02,
        right=0.985,
        top=0.89,
        bottom=0.03,
        wspace=0.04,
        hspace=0.08,
    )

    save_qual_page(
        fig,
        f"02_story_{safe_name(row['model'])}_{safe_name(row['label_mode'])}_{safe_name(row['split'])}",
        report,
        manifest,
    )


def build_qualitative(df: pd.DataFrame):
    manifest = []
    report_path = OUT / "YOLO_QUALITATIVE_ATLAS.pdf"

    with PdfPages(report_path) as report:
        grouped = df.groupby(["label_mode", "split"], dropna=False)

        for (label_mode, split), g in grouped:
            protocol_name = f"{label_mode}_{split}"
            render_protocol_comparison(g.sort_values("mask_map5095", ascending=False), protocol_name, report, manifest)

        for _, row in df.sort_values(["label_mode", "split", "mask_map5095"], ascending=[True, True, False]).iterrows():
            render_method_story(row, report, manifest)

    pd.DataFrame(manifest).to_csv(TABLES / "yolo_qualitative_manifest.csv", index=False)

    return report_path, manifest


# ============================================================
# MAIN
# ============================================================

def main():
    ensure_dirs()

    # Clean only generated output of this script.
    for folder in [PLOTS, QUAL]:
        for f in folder.glob("*"):
            if f.is_file():
                f.unlink()

    print("=" * 88)
    print("UZI YOLO WOW REPORT")
    print("time:", now())
    print("root:", ROOT)
    print("=" * 88)

    canonical, history = collect_yolo(ROOT)

    if canonical.empty:
        raise SystemExit(
            "No YOLO metrics found. Check logs_runs and runs_* for Ultralytics results.csv."
        )

    # Save raw/canonical tables.
    canonical.to_csv(TABLES / "yolo_canonical_metrics.csv", index=False)

    if not history.empty:
        history.to_csv(TABLES / "yolo_history_long.csv", index=False)

    # Scan available qualitative sources.
    qual_rows = []

    for _, row in canonical.iterrows():
        for pair in find_qualitative_pairs(row):
            qual_rows.append({
                "run_group": row["run_group"],
                "model": row["model"],
                "label_mode": row["label_mode"],
                "split": row["split"],
                "batch": pair["batch"],
                "pred": str(pair["pred"]),
                "labels": str(pair["labels"]) if pair["labels"] else "",
            })

    pd.DataFrame(qual_rows).to_csv(TABLES / "yolo_preview_inventory.csv", index=False)

    wow_manifest = []
    wow_report = OUT / "YOLO_WOW_METRICS_REPORT.pdf"

    with PdfPages(wow_report) as report:
        plot_cover(canonical, report, wow_manifest)
        plot_mask_leaderboard(canonical, report, wow_manifest)
        plot_box_mask_dumbbell(canonical, report, wow_manifest)
        plot_precision_recall(canonical, report, wow_manifest)
        plot_protocol_heatmap(canonical, report, wow_manifest)
        plot_training_curves(history, report, wow_manifest)
        plot_seg_loss_curves(history, report, wow_manifest)
        plot_status(canonical, report, wow_manifest)

    pd.DataFrame(wow_manifest).to_csv(TABLES / "yolo_wow_plots_manifest.csv", index=False)

    qual_report, qual_manifest = build_qualitative(canonical)

    metadata = {
        "generated_at": now(),
        "metrics_rows": int(len(canonical)),
        "history_rows": int(len(history)),
        "partial_metric_rows": int(canonical["status"].astype(str).str.contains("partial").sum()),
        "wow_report": str(wow_report),
        "qualitative_report": str(qual_report),
        "plots_dir": str(PLOTS),
        "qualitative_dir": str(QUAL),
    }

    with open(TABLES / "yolo_report_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    shutil.copy2(wow_report, OUT / f"YOLO_WOW_METRICS_REPORT_{stamp}.pdf")
    shutil.copy2(qual_report, OUT / f"YOLO_QUALITATIVE_ATLAS_{stamp}.pdf")

    print()
    print("DONE")
    print("Metrics report:", wow_report)
    print("Qualitative atlas:", qual_report)
    print("Tables:", TABLES)
    print("WOW plots:", PLOTS)
    print("Qualitative pages:", QUAL)
    print("=" * 88)


if __name__ == "__main__":
    main()
