#!/usr/bin/env bash

set -u

# Thư mục đích: đối số 1, hoặc mặc định /workspace/data. Tự tạo rồi cd vào.
DEST="${1:-/workspace/data}"
mkdir -p "$DEST"
cd "$DEST" || { echo "Không vào được $DEST"; exit 1; }
echo "Tải vào: $(pwd)"

URLS=(
  "https://mvtec-datasets.com/datasets/mvtec_ad2/can.tar.gz"
  "https://mvtec-datasets.com/datasets/mvtec_ad2/fabric.tar.gz"
  "https://mvtec-datasets.com/datasets/mvtec_ad2/fruit_jelly.tar.gz"
  "https://mvtec-datasets.com/datasets/mvtec_ad2/rice.tar.gz"
  "https://mvtec-datasets.com/datasets/mvtec_ad2/sheet_metal.tar.gz"
  "https://mvtec-datasets.com/datasets/mvtec_ad2/vial.tar.gz"
  "https://mvtec-datasets.com/datasets/mvtec_ad2/wallplugs.tar.gz"
  "https://mvtec-datasets.com/datasets/mvtec_ad2/walnuts.tar.gz"
)

LOGDIR="./_dl_logs"
mkdir -p "$LOGDIR"

fetch_one() {
  url="$1"
  fname="$(basename "$url")"      # can.tar.gz ...
  cat="${fname%.tar.gz}"
  log="$LOGDIR/$cat.log"
  {
    echo "[$(date +%T)] START $cat"
    # -c: resume; --tries: retry; --timeout tránh treo vô hạn
    wget -c --tries=5 --timeout=60 --retry-connrefused -O "$fname" "$url"
    if [ $? -ne 0 ]; then
      echo "[$(date +%T)] ✗ DOWNLOAD FAIL $cat -> giữ lại $fname để chạy lại (-c resume)"
      exit 1
    fi
    # kiểm tra gzip toàn vẹn trước khi giải nén
    if ! gzip -t "$fname" 2>/dev/null; then
      echo "[$(date +%T)] ✗ GZIP CORRUPT $cat -> tải chưa xong, giữ lại $fname"
      exit 1
    fi
    echo "[$(date +%T)] extracting $cat ..."
    if tar -xf "$fname"; then
      rm -f "$fname"
      echo "[$(date +%T)] ✓ DONE $cat (đã giải nén + xóa zip)"
    else
      echo "[$(date +%T)] ✗ TAR FAIL $cat -> giữ lại $fname"
      exit 1
    fi
  } >>"$log" 2>&1
}

echo "Bắt đầu tải song song ${#URLS[@]} category vào: $(pwd)"
echo "Xem tiến độ: tail -f $LOGDIR/*.log"

pids=()
for url in "${URLS[@]}"; do
  fetch_one "$url" &
  pids+=("$!")
done

# chờ tất cả, đếm fail
fail=0
for pid in "${pids[@]}"; do
  wait "$pid" || fail=$((fail+1))
done

echo "-------------------------------------------"
if [ "$fail" -eq 0 ]; then
  echo "✓ TẤT CẢ XONG. Kiểm tra: ls -d */"
else
  echo "✗ $fail category LỖI. Xem log trong $LOGDIR/ rồi CHẠY LẠI script (wget -c sẽ resume)."
fi
