#!/usr/bin/env bash
set -euo pipefail

YOLO_DIR="/home/tahiti/uzi/models/yolo"
LOG_DIR="/home/tahiti/uzi/logs_download"
mkdir -p "$YOLO_DIR" "$LOG_DIR"

echo "=== SAFE YOLO-SEG DOWNLOAD ==="
echo "NO pip. NO venv. Only wget/curl."
echo "YOLO_DIR=$YOLO_DIR"
echo

download_one () {
  local name="$1"
  local url1="$2"
  local url2="$3"
  local out="$YOLO_DIR/$name"
  local tmp="$out.tmp"

  if [ -s "$out" ]; then
    size=$(stat -c%s "$out")
    if [ "$size" -gt 1000000 ]; then
      echo "OK exists: $name ($(du -h "$out" | cut -f1))"
      return 0
    fi
  fi

  echo
  echo "Downloading: $name"
  echo "Primary:   $url1"
  echo "Fallback:  $url2"

  rm -f "$tmp"

  if command -v curl >/dev/null 2>&1; then
    curl -L --fail --retry 5 --retry-delay 3 -o "$tmp" "$url1" || \
    curl -L --fail --retry 5 --retry-delay 3 -o "$tmp" "$url2"
  elif command -v wget >/dev/null 2>&1; then
    wget -O "$tmp" "$url1" || \
    wget -O "$tmp" "$url2"
  else
    echo "ERROR: neither curl nor wget found"
    exit 1
  fi

  size=$(stat -c%s "$tmp" 2>/dev/null || echo 0)

  if [ "$size" -lt 1000000 ]; then
    echo "ERROR: downloaded file too small: $tmp size=$size"
    exit 2
  fi

  mv "$tmp" "$out"
  echo "DONE: $out ($(du -h "$out" | cut -f1))"
}

download_one \
  "yolo11n-seg.pt" \
  "https://huggingface.co/Ultralytics/YOLO11/resolve/main/yolo11n-seg.pt" \
  "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-seg.pt"

download_one \
  "yolo11s-seg.pt" \
  "https://huggingface.co/Ultralytics/YOLO11/resolve/main/yolo11s-seg.pt" \
  "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s-seg.pt"

download_one \
  "yolov8n-seg.pt" \
  "https://huggingface.co/Ultralytics/YOLOv8/resolve/main/yolov8n-seg.pt" \
  "https://github.com/ultralytics/assets/releases/download/v8.1.0/yolov8n-seg.pt"

download_one \
  "yolov8s-seg.pt" \
  "https://huggingface.co/Ultralytics/YOLOv8/resolve/main/yolov8s-seg.pt" \
  "https://github.com/ultralytics/assets/releases/download/v8.1.0/yolov8s-seg.pt"

echo
echo "=== FINAL YOLO FILES ==="
ls -lh "$YOLO_DIR"/*.pt

echo
echo "=== SHA256 ==="
sha256sum "$YOLO_DIR"/*.pt | tee "$LOG_DIR/yolo_seg_sha256.txt"

echo
echo "DONE."
