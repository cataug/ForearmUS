#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
UZI tissue segmentation benchmark.

Data:
  /home/tahiti/uzi/coco_data/images
  /home/tahiti/uzi/coco_data/result.json

Main modes:
  - tinyunet
  - unet_resnet34
  - segformer_b0
  - segformer_b1
  - dinov2_small
  - dinov2_base
  - clipseg_zero
  - bbox_oracle
  - adv_tinyunet
  - temporal_tinyunet
  - mask_refiner
  - yolo11n
  - yolo11s
  - yolov8n
  - yolov8s

Label modes:
  - all7
  - muscles4
  - muscle_union

No pip install. No environment mutation.
"""

import os
import re
import cv2
import csv
import sys
import json
import math
import time
import shutil
import random
import argparse
import warnings
import subprocess
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings("ignore")


# ============================================================
# Utils
# ============================================================

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
DEVICE_DEFAULT = "cuda" if torch.cuda.is_available() else "cpu"


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def human_time(sec):
    sec = int(sec)
    h = sec // 3600
    m = (sec % 3600) // 60
    s = sec % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def safe_mkdir(p):
    Path(p).mkdir(parents=True, exist_ok=True)
    return Path(p)


def list_images(root: Path):
    files = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            files.append(p)
    return sorted(files)


def clean_name(name: str):
    base = Path(name).name
    # Label Studio часто добавляет hash prefix: abcdef12-frame_0001.png
    base = re.sub(r"^[0-9a-fA-F]{6,}[-_]", "", base)
    return base


def parse_counter(name: str):
    s = clean_name(name).lower()
    m = re.search(r"(frame|image|img|slice)[_-]?(\d+)", s)
    if m:
        return m.group(1), int(m.group(2))
    nums = re.findall(r"\d+", s)
    if nums:
        return "num", int(nums[-1])
    return "none", -1


def infer_series(records):
    """
    Rough series inference if no previous grouping manifest exists.
    Works by sorted filename counters and reset/gap detection.
    """
    rows = []
    tmp = []
    for r in records:
        typ, cnt = parse_counter(r["file_name"])
        tmp.append((typ, cnt, clean_name(r["file_name"]), r))

    tmp.sort(key=lambda x: (x[0], x[1], x[2]))

    series_id = 0
    prev_typ = None
    prev_cnt = None

    for typ, cnt, cname, r in tmp:
        new_series = False
        if prev_typ is None:
            new_series = True
        elif typ != prev_typ:
            new_series = True
        elif cnt >= 0 and prev_cnt is not None:
            if cnt < prev_cnt:
                new_series = True
            if prev_cnt >= 0 and cnt - prev_cnt > 8:
                new_series = True

        if new_series:
            series_id += 1

        rr = dict(r)
        rr["series_id"] = f"series_{series_id:03d}"
        rr["frame_idx"] = cnt if cnt >= 0 else len(rows)
        rr["pseudo_person"] = f"person_{series_id:03d}"

        rows.append(rr)
        prev_typ = typ
        prev_cnt = cnt

    return rows


def load_existing_group_manifest(work: Path):
    candidates = [
        work / "coco_data" / "grouped_by_person_rough_jupyter" / "_image_manifest.csv",
        work / "grouped_by_person_rough_jupyter" / "_image_manifest.csv",
        work / "coco_data" / "_image_manifest.csv",
    ]
    for p in candidates:
        if p.exists():
            try:
                df = pd.read_csv(p)
                return df
            except Exception:
                pass
    return None


def resolve_image_path(images_root: Path, file_name: str, all_files_by_base):
    cand = images_root / file_name
    if cand.exists():
        return cand

    b = Path(file_name).name
    if b in all_files_by_base:
        return all_files_by_base[b]

    cb = clean_name(b)
    if cb in all_files_by_base:
        return all_files_by_base[cb]

    # suffix fallback
    hits = []
    for k, v in all_files_by_base.items():
        if k.endswith(b) or k.endswith(cb) or b.endswith(k):
            hits.append(v)
    if hits:
        return hits[0]

    return None


# ============================================================
# COCO parsing and masks
# ============================================================

def load_coco(coco_json: Path, images_root: Path, work: Path, label_mode: str):
    with open(coco_json, "r", encoding="utf-8") as f:
        coco = json.load(f)

    categories = coco.get("categories", [])
    cats_by_id = {int(c["id"]): c.get("name", str(c["id"])) for c in categories}

    anns_by_img = defaultdict(list)
    for ann in coco.get("annotations", []):
        anns_by_img[int(ann["image_id"])].append(ann)

    image_files = list_images(images_root)
    all_files_by_base = {}
    for p in image_files:
        all_files_by_base[p.name] = p
        all_files_by_base[clean_name(p.name)] = p

    raw_records = []
    missing = []

    for im in coco.get("images", []):
        image_id = int(im["id"])
        file_name = im.get("file_name", "")
        path = resolve_image_path(images_root, file_name, all_files_by_base)
        if path is None:
            missing.append(file_name)
            continue

        raw_records.append({
            "image_id": image_id,
            "file_name": file_name,
            "path": str(path),
            "width": int(im.get("width", 0) or 0),
            "height": int(im.get("height", 0) or 0),
            "n_anns": len(anns_by_img.get(image_id, [])),
        })

    # attach grouping
    group_df = load_existing_group_manifest(work)
    grouped = infer_series(raw_records)

    if group_df is not None:
        by_clean = {}
        for _, row in group_df.iterrows():
            fname = str(row.get("file_name", row.get("filename", row.get("image", ""))))
            if not fname or fname == "nan":
                continue
            by_clean[clean_name(fname)] = row

        new = []
        for r in grouped:
            rr = dict(r)
            key = clean_name(r["file_name"])
            if key in by_clean:
                row = by_clean[key]
                for cand in ["person", "pseudo_person", "person_id"]:
                    if cand in row and str(row[cand]) != "nan":
                        rr["pseudo_person"] = str(row[cand])
                        break
                for cand in ["series", "series_id"]:
                    if cand in row and str(row[cand]) != "nan":
                        rr["series_id"] = str(row[cand])
                        break
            new.append(rr)
        grouped = new

    # label mapping
    if label_mode == "all7":
        selected_cat_ids = sorted(cats_by_id.keys())
        class_names = [cats_by_id[cid] for cid in selected_cat_ids]
        cat_to_channel = {cid: i for i, cid in enumerate(selected_cat_ids)}

    elif label_mode == "muscles4":
        selected_cat_ids = [cid for cid, name in sorted(cats_by_id.items()) if "мышц" in name.lower()]
        class_names = [cats_by_id[cid] for cid in selected_cat_ids]
        cat_to_channel = {cid: i for i, cid in enumerate(selected_cat_ids)}

    elif label_mode == "muscle_union":
        selected_cat_ids = [cid for cid, name in sorted(cats_by_id.items()) if "мышц" in name.lower()]
        class_names = ["muscle_union"]
        cat_to_channel = {cid: 0 for cid in selected_cat_ids}

    else:
        raise ValueError(f"Unknown label_mode: {label_mode}")

    meta = {
        "cats_by_id": cats_by_id,
        "class_names": class_names,
        "selected_cat_ids": selected_cat_ids,
        "cat_to_channel": cat_to_channel,
        "missing_images": missing,
        "n_images_coco": len(coco.get("images", [])),
        "n_records": len(grouped),
        "n_annotations": len(coco.get("annotations", [])),
    }

    return grouped, anns_by_img, meta


def rasterize_mask_for_record(record, anns_by_img, meta, out_hw=None):
    """
    Returns H,W,C float32 mask in original size unless out_hw given.
    """
    image_id = int(record["image_id"])
    path = Path(record["path"])

    with Image.open(path) as img:
        w, h = img.size

    C = len(meta["class_names"])
    mask = np.zeros((h, w, C), dtype=np.uint8)

    for ann in anns_by_img.get(image_id, []):
        cid = int(ann.get("category_id", -999))
        if cid not in meta["cat_to_channel"]:
            continue
        ch = meta["cat_to_channel"][cid]

        seg = ann.get("segmentation", None)
        painted = False

        if isinstance(seg, list):
            for poly in seg:
                if not poly:
                    continue
                arr = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
                if len(arr) < 3:
                    continue
                pil_m = Image.new("L", (w, h), 0)
                draw = ImageDraw.Draw(pil_m)
                pts = [(float(x), float(y)) for x, y in arr]
                draw.polygon(pts, outline=1, fill=1)
                mask[:, :, ch] = np.maximum(mask[:, :, ch], np.asarray(pil_m, dtype=np.uint8))
                painted = True

        # fallback bbox
        if not painted and "bbox" in ann:
            x, y, bw, bh = ann["bbox"]
            x1 = max(0, int(round(x)))
            y1 = max(0, int(round(y)))
            x2 = min(w, int(round(x + bw)))
            y2 = min(h, int(round(y + bh)))
            if x2 > x1 and y2 > y1:
                mask[y1:y2, x1:x2, ch] = 1

    if out_hw is not None:
        oh, ow = out_hw
        resized = []
        for c in range(C):
            resized.append(cv2.resize(mask[:, :, c], (ow, oh), interpolation=cv2.INTER_NEAREST))
        mask = np.stack(resized, axis=-1)

    return mask.astype(np.float32)


def load_image(path, img_size, norm="imagenet"):
    img = Image.open(path).convert("RGB")
    img = img.resize((img_size, img_size), Image.BILINEAR)
    arr = np.asarray(img).astype(np.float32) / 255.0

    if norm == "imagenet":
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std

    arr = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(arr).float()


class UziDataset(Dataset):
    def __init__(self, records, anns_by_img, meta, img_size=512, norm="imagenet", cache_dir=None, augment=False):
        self.records = list(records)
        self.anns_by_img = anns_by_img
        self.meta = meta
        self.img_size = int(img_size)
        self.norm = norm
        self.augment = augment
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self):
        return len(self.records)

    def get_mask(self, record):
        if self.cache_dir:
            key = f"{record['image_id']}_{self.img_size}_{len(self.meta['class_names'])}_{abs(hash(tuple(self.meta['class_names']))) % 100000}.npz"
            p = self.cache_dir / key
            if p.exists():
                return np.load(p)["mask"].astype(np.float32)
            mask = rasterize_mask_for_record(record, self.anns_by_img, self.meta, out_hw=(self.img_size, self.img_size))
            np.savez_compressed(p, mask=mask.astype(np.uint8))
            return mask.astype(np.float32)

        return rasterize_mask_for_record(record, self.anns_by_img, self.meta, out_hw=(self.img_size, self.img_size))

    def __getitem__(self, idx):
        r = self.records[idx]
        x = load_image(r["path"], self.img_size, norm=self.norm)
        y_np = self.get_mask(r)
        y = torch.from_numpy(np.transpose(y_np, (2, 0, 1))).float()

        if self.augment:
            # safe simple augmentation, no external albumentations dependency
            if random.random() < 0.5:
                x = torch.flip(x, dims=[2])
                y = torch.flip(y, dims=[2])
            if random.random() < 0.25:
                # mild brightness on normalized tensor approximate
                x = x + torch.randn_like(x) * 0.015

        return {
            "image": x,
            "mask": y,
            "image_id": r["image_id"],
            "file_name": r["file_name"],
            "path": r["path"],
            "series_id": r.get("series_id", ""),
            "pseudo_person": r.get("pseudo_person", ""),
            "frame_idx": int(r.get("frame_idx", idx)),
        }


class TemporalPairDataset(Dataset):
    def __init__(self, base_ds):
        self.base = base_ds
        groups = defaultdict(list)
        for i, r in enumerate(base_ds.records):
            groups[r.get("series_id", "series")].append((int(r.get("frame_idx", i)), i))
        pairs = []
        for sid, items in groups.items():
            items = sorted(items)
            for (_, i1), (_, i2) in zip(items[:-1], items[1:]):
                pairs.append((i1, i2))
        if not pairs:
            pairs = [(i, min(i + 1, len(base_ds) - 1)) for i in range(max(1, len(base_ds) - 1))]
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        i, j = self.pairs[idx]
        a = self.base[i]
        b = self.base[j]
        return {
            "image1": a["image"], "mask1": a["mask"],
            "image2": b["image"], "mask2": b["mask"],
        }


# ============================================================
# Split
# ============================================================

def split_records(records, split="series", val_frac=0.15, test_frac=0.15, seed=42, max_images=0):
    recs = list(records)
    rng = random.Random(seed)

    if max_images and max_images > 0:
        rng.shuffle(recs)
        recs = recs[:max_images]

    if split == "random":
        rng.shuffle(recs)
        n = len(recs)
        n_test = int(round(n * test_frac))
        n_val = int(round(n * val_frac))
        test = recs[:n_test]
        val = recs[n_test:n_test + n_val]
        train = recs[n_test + n_val:]
        return train, val, test

    key = "series_id" if split == "series" else "pseudo_person"
    groups = defaultdict(list)
    for r in recs:
        groups[r.get(key, "unknown")].append(r)

    keys = sorted(groups.keys())
    rng.shuffle(keys)

    n = len(keys)
    n_test = max(1, int(round(n * test_frac))) if n >= 3 else 1
    n_val = max(1, int(round(n * val_frac))) if n >= 3 else 1

    test_keys = set(keys[:n_test])
    val_keys = set(keys[n_test:n_test + n_val])
    train_keys = set(keys[n_test + n_val:])

    if not train_keys:
        train_keys = set(keys[max(n_test + n_val - 1, 0):])

    train, val, test = [], [], []
    for k, items in groups.items():
        if k in test_keys:
            test.extend(items)
        elif k in val_keys:
            val.extend(items)
        else:
            train.extend(items)

    return train, val, test


# ============================================================
# Models
# ============================================================

class DoubleConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class TinyUNet(nn.Module):
    def __init__(self, out_ch, in_ch=3, base=32):
        super().__init__()
        self.d1 = DoubleConv(in_ch, base)
        self.d2 = DoubleConv(base, base * 2)
        self.d3 = DoubleConv(base * 2, base * 4)
        self.d4 = DoubleConv(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)
        self.u3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.c3 = DoubleConv(base * 8, base * 4)
        self.u2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.c2 = DoubleConv(base * 4, base * 2)
        self.u1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.c1 = DoubleConv(base * 2, base)
        self.out = nn.Conv2d(base, out_ch, 1)

    def forward(self, x):
        x1 = self.d1(x)
        x2 = self.d2(self.pool(x1))
        x3 = self.d3(self.pool(x2))
        x4 = self.d4(self.pool(x3))
        y = self.u3(x4)
        y = self.c3(torch.cat([y, x3], dim=1))
        y = self.u2(y)
        y = self.c2(torch.cat([y, x2], dim=1))
        y = self.u1(y)
        y = self.c1(torch.cat([y, x1], dim=1))
        return self.out(y)


class ResNetUNet(nn.Module):
    def __init__(self, out_ch):
        super().__init__()
        try:
            from torchvision.models import resnet34
        except Exception as e:
            raise RuntimeError(f"torchvision unavailable for resnet34: {e}")

        m = resnet34(weights=None)
        self.in0 = nn.Sequential(m.conv1, m.bn1, m.relu)
        self.pool = m.maxpool
        self.e1 = m.layer1
        self.e2 = m.layer2
        self.e3 = m.layer3
        self.e4 = m.layer4

        self.up4 = nn.ConvTranspose2d(512, 256, 2, 2)
        self.c4 = DoubleConv(512, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.c3 = DoubleConv(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.c2 = DoubleConv(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 64, 2, 2)
        self.c1 = DoubleConv(128, 64)
        self.up0 = nn.ConvTranspose2d(64, 32, 2, 2)
        self.c0 = DoubleConv(32, 32)
        self.out = nn.Conv2d(32, out_ch, 1)

    def forward(self, x):
        x0 = self.in0(x)          # /2,64
        x1 = self.e1(self.pool(x0)) # /4,64
        x2 = self.e2(x1)          # /8,128
        x3 = self.e3(x2)          # /16,256
        x4 = self.e4(x3)          # /32,512

        y = self.up4(x4)
        y = self.c4(torch.cat([y, x3], dim=1))
        y = self.up3(y)
        y = self.c3(torch.cat([y, x2], dim=1))
        y = self.up2(y)
        y = self.c2(torch.cat([y, x1], dim=1))
        y = self.up1(y)
        y = self.c1(torch.cat([y, x0], dim=1))
        y = self.up0(y)
        y = self.c0(y)
        return self.out(y)


class HFSegFormer(nn.Module):
    def __init__(self, local_dir, out_ch):
        super().__init__()
        from transformers import SegformerForSemanticSegmentation
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            local_dir,
            num_labels=out_ch,
            ignore_mismatched_sizes=True,
            local_files_only=True,
        )

    def forward(self, x):
        out = self.model(pixel_values=x)
        logits = out.logits
        logits = F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return logits


class DINODecoder(nn.Module):
    def __init__(self, local_dir, out_ch, freeze=True, decoder_ch=256):
        super().__init__()
        from transformers import AutoModel
        self.backbone = AutoModel.from_pretrained(local_dir, local_files_only=True)
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False

        hidden = int(getattr(self.backbone.config, "hidden_size", 768))
        self.proj = nn.Sequential(
            nn.Conv2d(hidden, decoder_ch, 1),
            nn.BatchNorm2d(decoder_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(decoder_ch, decoder_ch, 3, padding=1),
            nn.BatchNorm2d(decoder_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(decoder_ch, out_ch, 1),
        )

    def forward(self, x):
        try:
            out = self.backbone(pixel_values=x, interpolate_pos_encoding=True)
        except TypeError:
            out = self.backbone(pixel_values=x)

        tokens = out.last_hidden_state
        if tokens.shape[1] > 1:
            tokens = tokens[:, 1:, :]

        b, n, c = tokens.shape
        s = int(math.sqrt(n))
        if s * s != n:
            # fallback: crop to square
            n2 = s * s
            tokens = tokens[:, :n2, :]
        feat = tokens.transpose(1, 2).reshape(b, c, s, s)
        logits = self.proj(feat)
        logits = F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return logits


class PatchDiscriminator(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        ch = 32
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, ch, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ch, ch * 2, 4, 2, 1), nn.BatchNorm2d(ch * 2), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ch * 2, ch * 4, 4, 2, 1), nn.BatchNorm2d(ch * 4), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ch * 4, 1, 3, 1, 1),
        )

    def forward(self, x):
        return self.net(x)


class MaskRefiner(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.net = TinyUNet(out_ch=n_classes, in_ch=3 + n_classes, base=32)

    def forward(self, image, rough_mask):
        return self.net(torch.cat([image, rough_mask], dim=1))


def build_model(name, n_classes, args):
    root = Path(args.work)
    hf = root / "models" / "hf"

    if name == "tinyunet":
        return TinyUNet(n_classes, base=32)
    if name == "tinyunet_big":
        return TinyUNet(n_classes, base=48)
    if name == "unet_resnet34":
        return ResNetUNet(n_classes)
    if name == "segformer_b0":
        return HFSegFormer(str(hf / "segformer_b0"), n_classes)
    if name == "segformer_b1":
        return HFSegFormer(str(hf / "segformer_b1"), n_classes)
    if name == "dinov2_small":
        return DINODecoder(str(hf / "dinov2_small"), n_classes, freeze=args.freeze_backbone)
    if name == "dinov2_base":
        return DINODecoder(str(hf / "dinov2_base"), n_classes, freeze=args.freeze_backbone)
    if name == "adv_tinyunet":
        return TinyUNet(n_classes, base=32)
    if name == "temporal_tinyunet":
        return TinyUNet(n_classes, base=32)
    if name == "mask_refiner":
        return MaskRefiner(n_classes)

    raise ValueError(f"Unknown trainable model: {name}")


# ============================================================
# Losses and metrics
# ============================================================

def dice_loss_logits(logits, targets, eps=1e-6):
    probs = torch.sigmoid(logits)
    dims = (0, 2, 3)
    inter = (probs * targets).sum(dims)
    denom = probs.sum(dims) + targets.sum(dims)
    dice = (2 * inter + eps) / (denom + eps)
    return 1 - dice.mean()


def focal_loss_logits(logits, targets, alpha=0.25, gamma=2.0):
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = torch.sigmoid(logits)
    pt = p * targets + (1 - p) * (1 - targets)
    loss = alpha * (1 - pt).pow(gamma) * bce
    return loss.mean()


def boundary_map(x):
    # x B,C,H,W binary/prob
    dil = F.max_pool2d(x, 3, stride=1, padding=1)
    ero = -F.max_pool2d(-x, 3, stride=1, padding=1)
    return (dil - ero).clamp(0, 1)


def boundary_loss_logits(logits, targets):
    probs = torch.sigmoid(logits)
    bp = boundary_map(probs)
    bt = boundary_map(targets)
    return F.l1_loss(bp, bt)


def seg_loss(logits, targets, mode="bce_dice"):
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    dl = dice_loss_logits(logits, targets)
    loss = bce + dl

    if "focal" in mode:
        loss = loss + 0.5 * focal_loss_logits(logits, targets)

    if "boundary" in mode:
        loss = loss + 0.25 * boundary_loss_logits(logits, targets)

    return loss


def centroid_xy(prob, eps=1e-6):
    b, c, h, w = prob.shape
    yy = torch.linspace(0, 1, h, device=prob.device).view(1, 1, h, 1)
    xx = torch.linspace(0, 1, w, device=prob.device).view(1, 1, 1, w)
    mass = prob.sum(dim=(2, 3), keepdim=True) + eps
    cx = (prob * xx).sum(dim=(2, 3), keepdim=True) / mass
    cy = (prob * yy).sum(dim=(2, 3), keepdim=True) / mass
    return cx, cy


def temporal_consistency_loss(logits1, logits2):
    p1 = torch.sigmoid(logits1)
    p2 = torch.sigmoid(logits2)
    area = (p1.mean(dim=(2, 3)) - p2.mean(dim=(2, 3))).abs().mean()
    cx1, cy1 = centroid_xy(p1)
    cx2, cy2 = centroid_xy(p2)
    cen = (cx1 - cx2).abs().mean() + (cy1 - cy2).abs().mean()
    return area + 0.5 * cen


@torch.no_grad()
def compute_metrics_from_logits(logits, targets, class_names, thr=0.5):
    probs = torch.sigmoid(logits)
    pred = (probs > thr).float()
    targ = targets.float()

    out = {}
    dices = []
    ious = []

    for i, name in enumerate(class_names):
        p = pred[:, i]
        t = targ[:, i]
        inter = (p * t).sum().item()
        ps = p.sum().item()
        ts = t.sum().item()
        union = ((p + t) > 0).float().sum().item()

        dice = (2 * inter + 1e-6) / (ps + ts + 1e-6)
        iou = (inter + 1e-6) / (union + 1e-6)

        out[f"dice_{name}"] = dice
        out[f"iou_{name}"] = iou
        dices.append(dice)
        ious.append(iou)

    out["dice_macro"] = float(np.mean(dices)) if dices else 0.0
    out["iou_macro"] = float(np.mean(ious)) if ious else 0.0
    return out


def average_metric_dicts(ds):
    if not ds:
        return {}
    keys = sorted(ds[0].keys())
    out = {}
    for k in keys:
        vals = [d[k] for d in ds if k in d and isinstance(d[k], (int, float, np.floating))]
        out[k] = float(np.mean(vals)) if vals else 0.0
    return out


def make_noisy_mask(mask):
    # mask B,C,H,W
    x = mask.clone()
    noise = torch.randn_like(x) * 0.25
    x = (x + noise).clamp(0, 1)
    if random.random() < 0.5:
        k = random.choice([3, 5])
        x = F.avg_pool2d(x, k, stride=1, padding=k // 2)
    return x


# ============================================================
# Training/eval
# ============================================================

def save_overlay(batch, logits, out_dir, class_names, max_save=6):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    probs = torch.sigmoid(logits).detach().cpu().numpy()
    imgs = batch["image"].detach().cpu().numpy()
    masks = batch["mask"].detach().cpu().numpy()

    for b in range(min(len(imgs), max_save)):
        img = imgs[b].transpose(1, 2, 0)
        # unnormalize approximate
        img = img - img.min()
        img = img / (img.max() + 1e-6)
        img = (img * 255).astype(np.uint8).copy()

        pred_union = (probs[b].max(axis=0) > 0.5).astype(np.uint8)
        gt_union = (masks[b].max(axis=0) > 0.5).astype(np.uint8)

        overlay = img.copy()
        overlay[gt_union > 0] = (0.65 * overlay[gt_union > 0] + 0.35 * np.array([0, 255, 0])).astype(np.uint8)
        overlay[pred_union > 0] = (0.65 * overlay[pred_union > 0] + 0.35 * np.array([255, 0, 0])).astype(np.uint8)

        fname = str(batch["file_name"][b]).replace("/", "_")
        cv2.imwrite(str(out_dir / f"{b:03d}_{fname}_overlay.jpg"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))


def train_standard_model(model_name, train_ds, val_ds, test_ds, meta, args, run_dir):
    device = torch.device(args.device)
    n_classes = len(meta["class_names"])

    model = build_model(model_name, n_classes, args).to(device)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")

    best_dice = -1
    best_path = Path(run_dir) / "best.pt"
    rows = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        t0 = time.time()

        for batch in train_loader:
            x = batch["image"].to(device, non_blocking=True)
            y = batch["mask"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=args.amp and device.type == "cuda"):
                if model_name == "mask_refiner":
                    rough = make_noisy_mask(y)
                    logits = model(x, rough)
                else:
                    logits = model(x)
                loss = seg_loss(logits, y, mode=args.loss)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.detach().cpu()))

        val_metrics = evaluate_model(model, val_loader, meta, args, save_dir=Path(run_dir) / "val_preview" if epoch == args.epochs else None)
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)) if losses else 0.0,
            **{f"val_{k}": v for k, v in val_metrics.items()},
            "time": human_time(time.time() - t0),
        }
        rows.append(row)

        print(f"[{model_name}] epoch {epoch}/{args.epochs} loss={row['train_loss']:.4f} val_dice={val_metrics.get('dice_macro', 0):.4f} time={row['time']}", flush=True)

        if val_metrics.get("dice_macro", 0) > best_dice:
            best_dice = val_metrics.get("dice_macro", 0)
            torch.save({"model": model.state_dict(), "meta": meta, "args": vars(args), "model_name": model_name}, best_path)

        pd.DataFrame(rows).to_csv(Path(run_dir) / "history.csv", index=False)

    # load best and test
    if best_path.exists():
        ckpt = torch.load(best_path, map_location=device)
        model.load_state_dict(ckpt["model"], strict=False)

    test_metrics = evaluate_model(model, test_loader, meta, args, save_dir=Path(run_dir) / "test_preview")
    pd.DataFrame([{**test_metrics, "model": model_name, "split": args.split, "label_mode": args.label_mode}]).to_csv(Path(run_dir) / "test_metrics.csv", index=False)

    return test_metrics


def train_adv_model(model_name, train_ds, val_ds, test_ds, meta, args, run_dir):
    device = torch.device(args.device)
    n_classes = len(meta["class_names"])

    gen = TinyUNet(n_classes, base=32).to(device)
    disc = PatchDiscriminator(3 + n_classes).to(device)

    loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )

    opt_g = torch.optim.AdamW(gen.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    bce = nn.BCEWithLogitsLoss()
    best = -1.0
    best_path = Path(run_dir) / "best.pt"
    rows = []

    for epoch in range(1, args.epochs + 1):
        gen.train()
        disc.train()
        lg, ld = [], []

        for batch in loader:
            x = batch["image"].to(device, non_blocking=True)
            y = batch["mask"].to(device, non_blocking=True)

            with torch.no_grad():
                fake_logits = gen(x)
                fake_mask = torch.sigmoid(fake_logits)

            real_in = torch.cat([x, y], dim=1)
            fake_in = torch.cat([x, fake_mask.detach()], dim=1)

            d_real = disc(real_in)
            d_fake = disc(fake_in)

            loss_d = bce(d_real, torch.ones_like(d_real)) + bce(d_fake, torch.zeros_like(d_fake))

            opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            opt_d.step()

            fake_logits = gen(x)
            fake_mask = torch.sigmoid(fake_logits)
            d_fake_for_g = disc(torch.cat([x, fake_mask], dim=1))

            loss_seg = seg_loss(fake_logits, y, mode=args.loss)
            loss_adv = bce(d_fake_for_g, torch.ones_like(d_fake_for_g))
            loss_g = loss_seg + args.adv_lambda * loss_adv

            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            opt_g.step()

            lg.append(float(loss_g.detach().cpu()))
            ld.append(float(loss_d.detach().cpu()))

        val_metrics = evaluate_model(gen, val_loader, meta, args, save_dir=None)

        row = {
            "epoch": epoch,
            "loss_g": float(np.mean(lg)) if lg else 0.0,
            "loss_d": float(np.mean(ld)) if ld else 0.0,
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        rows.append(row)
        pd.DataFrame(rows).to_csv(Path(run_dir) / "history.csv", index=False)

        print(
            f"[adv_tinyunet] epoch {epoch}/{args.epochs} "
            f"G={row['loss_g']:.4f} D={row['loss_d']:.4f} "
            f"val_dice={val_metrics.get('dice_macro', 0):.4f}",
            flush=True,
        )

        if val_metrics.get("dice_macro", 0) > best:
            best = val_metrics.get("dice_macro", 0)
            torch.save(
                {
                    "model": gen.state_dict(),
                    "disc": disc.state_dict(),
                    "meta": meta,
                    "args": vars(args),
                    "model_name": model_name,
                },
                best_path,
            )

    if best_path.exists():
        ckpt = torch.load(best_path, map_location=device)
        gen.load_state_dict(ckpt["model"], strict=False)

    test_metrics = evaluate_model(
        gen,
        test_loader,
        meta,
        args,
        save_dir=Path(run_dir) / "test_preview",
    )

    pd.DataFrame([
        {
            **test_metrics,
            "model": model_name,
            "split": args.split,
            "label_mode": args.label_mode,
        }
    ]).to_csv(Path(run_dir) / "test_metrics.csv", index=False)

    return test_metrics

def train_temporal_model(model_name, train_ds, val_ds, test_ds, meta, args, run_dir):
    device = torch.device(args.device)
    n_classes = len(meta["class_names"])
    model = TinyUNet(n_classes, base=32).to(device)

    pair_ds = TemporalPairDataset(train_ds)
    loader = DataLoader(pair_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best = -1
    best_path = Path(run_dir) / "best.pt"
    rows = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []

        for batch in loader:
            x1 = batch["image1"].to(device, non_blocking=True)
            y1 = batch["mask1"].to(device, non_blocking=True)
            x2 = batch["image2"].to(device, non_blocking=True)
            y2 = batch["mask2"].to(device, non_blocking=True)

            p1 = model(x1)
            p2 = model(x2)

            loss = seg_loss(p1, y1, mode=args.loss) + seg_loss(p2, y2, mode=args.loss)
            loss = loss + args.temporal_lambda * temporal_consistency_loss(p1, p2)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))

        val_metrics = evaluate_model(model, val_loader, meta, args, save_dir=None)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), **{f"val_{k}": v for k, v in val_metrics.items()}}
        rows.append(row)
        pd.DataFrame(rows).to_csv(Path(run_dir) / "history.csv", index=False)

        print(f"[temporal_tinyunet] epoch {epoch}/{args.epochs} loss={row['train_loss']:.4f} val_dice={val_metrics.get('dice_macro',0):.4f}", flush=True)

        if val_metrics.get("dice_macro", 0) > best:
            best = val_metrics.get("dice_macro", 0)
            torch.save({"model": model.state_dict(), "meta": meta, "args": vars(args)}, best_path)

    if best_path.exists():
        ckpt = torch.load(best_path, map_location=device)
        model.load_state_dict(ckpt["model"], strict=False)

    test_metrics = evaluate_model(model, test_loader, meta, args, save_dir=Path(run_dir) / "test_preview")
    pd.DataFrame([{**test_metrics, "model": model_name, "split": args.split, "label_mode": args.label_mode}]).to_csv(Path(run_dir) / "test_metrics.csv", index=False)
    return test_metrics


@torch.no_grad()
def evaluate_model(model, loader, meta, args, save_dir=None):
    device = torch.device(args.device)
    model.eval()
    all_metrics = []
    saved = False

    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["mask"].to(device, non_blocking=True)

        if isinstance(model, MaskRefiner):
            rough = y.clone()
            logits = model(x, rough)
        else:
            logits = model(x)

        metrics = compute_metrics_from_logits(logits, y, meta["class_names"], thr=args.thr)
        all_metrics.append(metrics)

        if save_dir is not None and not saved:
            save_overlay(batch, logits, save_dir, meta["class_names"], max_save=args.preview_n)
            saved = True

    return average_metric_dicts(all_metrics)


# ============================================================
# Zero-shot / oracle baselines
# ============================================================

def eval_bbox_oracle(test_ds, meta, args, run_dir):
    """
    Not fair model baseline: fills GT bounding boxes.
    Useful as prompt/oracle-ish upper/lower sanity for box-based promptable methods.
    """
    class_names = meta["class_names"]
    all_metrics = []

    for item in DataLoader(test_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers):
        y = item["mask"]
        # bbox mask from GT connected class extent
        pred = torch.zeros_like(y)
        for b in range(y.shape[0]):
            for c in range(y.shape[1]):
                coords = torch.nonzero(y[b, c] > 0.5)
                if coords.numel() == 0:
                    continue
                y1 = coords[:, 0].min()
                y2 = coords[:, 0].max()
                x1 = coords[:, 1].min()
                x2 = coords[:, 1].max()
                pred[b, c, y1:y2 + 1, x1:x2 + 1] = 1.0

        logits = torch.logit(pred.clamp(1e-4, 1 - 1e-4))
        metrics = compute_metrics_from_logits(logits, y, class_names, thr=0.5)
        all_metrics.append(metrics)

    m = average_metric_dicts(all_metrics)
    pd.DataFrame([{**m, "model": "bbox_oracle", "split": args.split, "label_mode": args.label_mode}]).to_csv(Path(run_dir) / "test_metrics.csv", index=False)
    return m


@torch.no_grad()
def eval_clipseg_zero(test_ds, meta, args, run_dir):
    try:
        from transformers import CLIPSegProcessor, CLIPSegForImageSegmentation
    except Exception as e:
        raise RuntimeError(f"CLIPSeg import failed: {e}")

    device = torch.device(args.device)
    local = Path(args.work) / "models" / "hf" / "clipseg_rd64_refined"

    processor = CLIPSegProcessor.from_pretrained(str(local), local_files_only=True)
    model = CLIPSegForImageSegmentation.from_pretrained(str(local), local_files_only=True).to(device)
    model.eval()

    prompts = []
    for name in meta["class_names"]:
        low = name.lower()
        if "кожа" in low:
            prompts.append("skin layer in ultrasound")
        elif "жир" in low:
            prompts.append("fat tissue in ultrasound")
        elif "кость" in low:
            prompts.append("bone in ultrasound")
        elif "мышц" in low:
            prompts.append("forearm muscle in ultrasound")
        elif "muscle" in low:
            prompts.append("forearm muscle in ultrasound")
        else:
            prompts.append(str(name))

    all_metrics = []
    preview_dir = Path(run_dir) / "test_preview"
    preview_dir.mkdir(parents=True, exist_ok=True)
    saved = 0

    for i in range(len(test_ds)):
        item = test_ds[i]
        image_pil = Image.open(item["path"]).convert("RGB").resize((args.img_size, args.img_size))
        inputs = processor(text=prompts, images=[image_pil] * len(prompts), padding=True, return_tensors="pt").to(device)

        # CLIPSeg checkpoint expects 224x224 visual tokens in this env.
        # Processor may produce 352x352, so force the vision tensor to 224.
        if "pixel_values" in inputs and tuple(inputs["pixel_values"].shape[-2:]) != (224, 224):
            inputs["pixel_values"] = F.interpolate(
                inputs["pixel_values"].float(),
                size=(224, 224),
                mode="bilinear",
                align_corners=False,
            )

        try:
            out = model(**inputs, interpolate_pos_encoding=True)
        except TypeError:
            out = model(**inputs)
        logits = out.logits

        if logits.ndim == 2:
            logits = logits.unsqueeze(0)
        if logits.ndim == 3:
            logits = logits.unsqueeze(0)

        # expected C,H,W or 1,C,H,W
        if logits.shape[0] == len(prompts):
            logits = logits.unsqueeze(0)
        logits = F.interpolate(logits.float(), size=(args.img_size, args.img_size), mode="bilinear", align_corners=False)

        y = item["mask"].unsqueeze(0)
        metrics = compute_metrics_from_logits(logits.cpu(), y.cpu(), meta["class_names"], thr=args.thr)
        all_metrics.append(metrics)

        if saved < args.preview_n:
            batch = {
                "image": item["image"].unsqueeze(0),
                "mask": y,
                "file_name": [item["file_name"]],
            }
            save_overlay(batch, logits.cpu(), preview_dir, meta["class_names"], max_save=1)
            saved += 1

    m = average_metric_dicts(all_metrics)
    pd.DataFrame([{**m, "model": "clipseg_zero", "split": args.split, "label_mode": args.label_mode}]).to_csv(Path(run_dir) / "test_metrics.csv", index=False)
    return m


# ============================================================
# YOLO export/train
# ============================================================

def export_yolo_dataset(records_split, anns_by_img, meta, args, out_dir):
    """
    YO    return m


# ============================================================
# YOLO export/train
# ============================================================

def export_yolo_datasetLO segmentation labels: class x1 y1 x2 y2 ...
    Uses polygons from COCO. Respects label_mode mapping.
    """
    out_dir = Path(out_dir)
    for split_name in ["train", "val", "test"]:
        (out_dir / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split_name).mkdir(parents=True, exist_ok=True)

    cat_to_channel = meta["cat_to_channel"]

    def write_split(split_name, recs):
        for r in recs:
            src = Path(r["path"])
            dst_img = out_dir / "images" / split_name / src.name
            if not dst_img.exists():
                try:
                    os.symlink(str(src.resolve()), str(dst_img))
                except Exception:
                    shutil.copy2(src, dst_img)

            with Image.open(src) as im:
                w, h = im.size

            lines = []
            for ann in anns_by_img.get(int(r["image_id"]), []):
                cid = int(ann.get("category_id", -999))
                if cid not in cat_to_channel:
                    continue
                cls = int(cat_to_channel[cid])
                seg = ann.get("segmentation", None)

                if isinstance(seg, list):
                    for poly in seg:
                        if not poly or len(poly) < 6:
                            continue
                        arr = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
                        arr[:, 0] = np.clip(arr[:, 0] / max(w, 1), 0, 1)
                        arr[:, 1] = np.clip(arr[:, 1] / max(h, 1), 0, 1)
                        flat = " ".join(f"{v:.6f}" for v in arr.reshape(-1))
                        lines.append(f"{cls} {flat}")

            label_path = out_dir / "labels" / split_name / (src.stem + ".txt")
            label_path.write_text("\n".join(lines), encoding="utf-8")

    train, val, test = records_split
    write_split("train", train)
    write_split("val", val)
    write_split("test", test)

    names = {i: name for i, name in enumerate(meta["class_names"])}
    yaml_text = f"""path: {out_dir}
train: images/train
val: images/val
test: images/test
names:
"""
    for i, name in names.items():
        yaml_text += f"  {i}: {name}\n"

    yaml_path = out_dir / "uzi_yolo.yaml"
    yaml_path.write_text(yaml_text, encoding="utf-8")
    return yaml_path


def run_yolo(model_name, records_split, anns_by_img, meta, args, run_dir):
    try:
        from ultralytics import YOLO
    except Exception as e:
        raise RuntimeError(f"ultralytics import failed: {e}")

    yolo_data = Path(args.out) / "_yolo_dataset" / args.label_mode / args.split
    yaml_path = export_yolo_dataset(records_split, anns_by_img, meta, args, yolo_data)

    weights_map = {
        "yolo11n": Path(args.work) / "models" / "yolo" / "yolo11n-seg.pt",
        "yolo11s": Path(args.work) / "models" / "yolo" / "yolo11s-seg.pt",
        "yolov8n": Path(args.work) / "models" / "yolo" / "yolov8n-seg.pt",
        "yolov8s": Path(args.work) / "models" / "yolo" / "yolov8s-seg.pt",
    }
    weights = weights_map[model_name]

    model = YOLO(str(weights))
    project = str(Path(run_dir).parent)
    name = Path(run_dir).name

    model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=args.img_size,
        batch=args.batch,
        device=0 if args.device == "cuda" else "cpu",
        workers=args.workers,
        project=project,
        name=name,
        exist_ok=True,
        patience=max(2, args.epochs),
        verbose=True,

        # safer on old/virtual CPUs; avoid extra native checks/plots/aug paths
        amp=False,
        plots=False,
        cache=False,
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        erasing=0.0,
        fliplr=0.0,
        flipud=0.0,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
    )

    # Ultralytics metrics are in its own results.csv
    result_csv = Path(project) / name / "results.csv"
    out_metrics = {"dice_macro": 0.0, "iou_macro": 0.0}
    if result_csv.exists():
        try:
            df = pd.read_csv(result_csv)
            last = df.iloc[-1].to_dict()
            pd.DataFrame([{**last, "model": model_name, "split": args.split, "label_mode": args.label_mode}]).to_csv(Path(run_dir) / "test_metrics.csv", index=False)
        except Exception:
            pass
    return out_metrics


# ============================================================
# Suite expansion
# ============================================================

def expand_suite(args):
    if args.models:
        return [m.strip() for m in args.models.split(",") if m.strip()]

    if args.suite == "smoke":
        return [
            "tinyunet",
            "segformer_b0",
            "dinov2_small",
            "clipseg_zero",
            "bbox_oracle",
        ]

    if args.suite == "baselines":
        return [
            "bbox_oracle",
            "tinyunet",
            "unet_resnet34",
            "segformer_b0",
            "segformer_b1",
            "yolo11n",
            "yolo11s",
        ]

    if args.suite == "tokens":
        return [
            "dinov2_small",
            "dinov2_base",
            "clipseg_zero",
        ]

    if args.suite == "generative":
        return [
            "adv_tinyunet",
            "temporal_tinyunet",
            "mask_refiner",
        ]

    if args.suite == "full":
        return [
            "bbox_oracle",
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
            "mask_refiner",
            "yolo11n",
            "yolo11s",
        ]

    raise ValueError(f"Unknown suite: {args.suite}")


# ============================================================
# Main
# ============================================================

def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--work", default="/home/tahiti/uzi")
    ap.add_argument("--images", default="/home/tahiti/uzi/coco_data/images")
    ap.add_argument("--coco", default="/home/tahiti/uzi/coco_data/result.json")
    ap.add_argument("--out", default="/home/tahiti/uzi/runs_seg")

    ap.add_argument("--suite", default="smoke", choices=["smoke", "baselines", "tokens", "generative", "full"])
    ap.add_argument("--models", default="")
    ap.add_argument("--label-mode", default="all7", choices=["all7", "muscles4", "muscle_union"])
    ap.add_argument("--split", default="series", choices=["random", "series", "pseudo_person"])

    ap.add_argument("--img-size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-images", type=int, default=0)

    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--loss", default="bce_dice", choices=["bce_dice", "bce_dice_focal", "bce_dice_boundary", "bce_dice_focal_boundary"])

    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=DEVICE_DEFAULT)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--freeze-backbone", action="store_true")

    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--adv-lambda", type=float, default=0.02)
    ap.add_argument("--temporal-lambda", type=float, default=0.2)
    ap.add_argument("--preview-n", type=int, default=6)

    ap.add_argument("--prepare-only", action="store_true")

    args = ap.parse_args()

    seed_everything(args.seed)

    work = Path(args.work)
    out_root = Path(args.out)
    images_root = Path(args.images)
    coco_json = Path(args.coco)

    assert images_root.exists(), f"Images folder not found: {images_root}"
    assert coco_json.exists(), f"COCO json not found: {coco_json}"

    safe_mkdir(out_root)

    print("=" * 80)
    print("UZI BENCHMARK")
    print("time:", now())
    print("torch:", torch.__version__)
    print("cuda:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("gpu:", torch.cuda.get_device_name(0))
    print("work:", work)
    print("images:", images_root)
    print("coco:", coco_json)
    print("out:", out_root)
    print("=" * 80)

    records, anns_by_img, meta = load_coco(coco_json, images_root, work, args.label_mode)

    print("COCO images:", meta["n_images_coco"])
    print("Resolved records:", meta["n_records"])
    print("Annotations:", meta["n_annotations"])
    print("Missing images:", len(meta["missing_images"]))
    print("Classes:", meta["class_names"])

    train, val, test = split_records(
        records,
        split=args.split,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        seed=args.seed,
        max_images=args.max_images,
    )

    print("Split:", args.split)
    print("Train/Val/Test:", len(train), len(val), len(test))

    manifest_dir = out_root / "_manifests"
    safe_mkdir(manifest_dir)

    pd.DataFrame(records).to_csv(manifest_dir / f"records_{args.label_mode}.csv", index=False)
    pd.DataFrame(train).to_csv(manifest_dir / f"train_{args.label_mode}_{args.split}.csv", index=False)
    pd.DataFrame(val).to_csv(manifest_dir / f"val_{args.label_mode}_{args.split}.csv", index=False)
    pd.DataFrame(test).to_csv(manifest_dir / f"test_{args.label_mode}_{args.split}.csv", index=False)

    with open(manifest_dir / f"meta_{args.label_mode}.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    if args.prepare_only:
        print("prepare-only done")
        return

    cache_dir = out_root / "_mask_cache" / args.label_mode / f"size_{args.img_size}"

    train_ds = UziDataset(train, anns_by_img, meta, img_size=args.img_size, norm="imagenet", cache_dir=cache_dir, augment=True)
    val_ds = UziDataset(val, anns_by_img, meta, img_size=args.img_size, norm="imagenet", cache_dir=cache_dir, augment=False)
    test_ds = UziDataset(test, anns_by_img, meta, img_size=args.img_size, norm="imagenet", cache_dir=cache_dir, augment=False)

    model_names = expand_suite(args)
    print("Models:", model_names)

    summary_rows = []

    for model_name in model_names:
        run_name = f"{model_name}__labels-{args.label_mode}__split-{args.split}__size-{args.img_size}__seed-{args.seed}"
        run_dir = safe_mkdir(out_root / run_name)

        print("\n" + "=" * 80)
        print("RUN:", model_name)
        print("RUN_DIR:", run_dir)
        print("=" * 80)

        t0 = time.time()

        try:
            if model_name == "clipseg_zero":
                metrics = eval_clipseg_zero(test_ds, meta, args, run_dir)

            elif model_name == "bbox_oracle":
                metrics = eval_bbox_oracle(test_ds, meta, args, run_dir)

            elif model_name in {"yolo11n", "yolo11s", "yolov8n", "yolov8s"}:
                metrics = run_yolo(model_name, (train, val, test), anns_by_img, meta, args, run_dir)

            elif model_name == "adv_tinyunet":
                metrics = train_adv_model(model_name, train_ds, val_ds, test_ds, meta, args, run_dir)

            elif model_name == "temporal_tinyunet":
                metrics = train_temporal_model(model_name, train_ds, val_ds, test_ds, meta, args, run_dir)

            else:
                metrics = train_standard_model(model_name, train_ds, val_ds, test_ds, meta, args, run_dir)

            status = "ok"
            error = ""

        except Exception as e:
            status = "failed"
            error = repr(e)
            metrics = {}
            print("FAILED:", model_name)
            import traceback
            traceback.print_exc()

        elapsed = time.time() - t0

        row = {
            "model": model_name,
            "status": status,
            "error": error,
            "label_mode": args.label_mode,
            "split": args.split,
            "img_size": args.img_size,
            "epochs": args.epochs,
            "batch": args.batch,
            "seed": args.seed,
            "elapsed": human_time(elapsed),
            **metrics,
        }
        summary_rows.append(row)

        pd.DataFrame(summary_rows).to_csv(out_root / "summary_running.csv", index=False)

    summary = pd.DataFrame(summary_rows)
    summary_path = out_root / f"summary_{args.suite}_{args.label_mode}_{args.split}_seed{args.seed}.csv"
    summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 80)
    print("DONE")
    print("Summary:", summary_path)
    print(summary)
    print("=" * 80)


if __name__ == "__main__":
    main()
