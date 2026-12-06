#!/usr/bin/env bash
# Reproduce every table in the paper, in dependency order.
#
#   DATA_AD2=/data/mvtec_ad_2 DATA_VISA=/data/visa_ad2 DATA_AD=/data/mvtec_ad \
#       bash scripts/run_all.sh
#
# Expect days of GPU time for the full set. Each block is independent apart
# from the one dependency noted below, so run them separately if you only need
# one table.
set -euo pipefail

DATA_AD2="${DATA_AD2:-../data}"
DATA_VISA="${DATA_VISA:-/workspace/visa_ad2}"
DATA_AD="${DATA_AD:-/workspace/mvtec_ad}"
OUT="${OUT:-./runs}"

mkdir -p "$OUT"
cd "$(dirname "$0")/.."

echo "=== Table I — defect area statistics (CPU, seconds) ==="
python -m diagnostics.defect_area_stats "$DATA_AD2" --out "$OUT/defect_area"

echo "=== Tables IV, V, VII(SegF1) — main evaluation on test_public ==="
# Also writes maps256_<cat>.npz, which Table VII depends on.
python -m experiments.main_eval --data "$DATA_AD2" --out "$OUT/paper_eval"

echo "=== Table VII — AUPRO by capture condition (CPU, reads the cache above) ==="
python -m experiments.condition_aupro --maps "$OUT/paper_eval"

echo "=== Table VI — sensitivity to bank size / n_train / tiling (fp16) ==="
python -m experiments.sensitivity --data_path "$DATA_AD2" --out_dir "$OUT/sensitivity"

echo "=== Table VIII — backbone swap, windowing held fixed ==="
python -m experiments.backbone_swap --data_path "$DATA_AD2" --out_dir "$OUT/backbone"

echo "=== Table IX — matched input budget on MVTec AD 2 ==="
python -m experiments.transfer --data "$DATA_AD2" --scales 1:28 --overlap 1 \
    --out "$OUT/ad2_budget"

echo "=== Table X — transfer, no hyper-parameter changed ==="
python -m experiments.transfer --data "$DATA_VISA" --out "$OUT/transfer_visa"
python -m experiments.transfer --data "$DATA_VISA" --scales 1:28 \
    --out "$OUT/transfer_visa_fair"
python -m experiments.transfer --data "$DATA_VISA" --scales 1:28 --bank 2000 \
    --out "$OUT/transfer_visa_fair2k"
python -m experiments.transfer --data "$DATA_AD" --out "$OUT/transfer_mvtec"
python -m experiments.transfer --data "$DATA_AD" --scales 1:28 \
    --out "$OUT/transfer_mvtec_fair"

echo "=== Seed variance (paper §VI) — three coreset seeds, four categories ==="
for s in 0 1 2; do
    python -m experiments.transfer --data "$DATA_AD2" --seed "$s" \
        --cats can fabric vial walnuts --out "$OUT/seedvar_s$s"
done

echo "=== Metric check — AUPRO normalisation (paper §IV-A) ==="
python -m diagnostics.aupro_normalisation "$OUT/paper_eval" "$OUT/transfer_visa"

echo
echo "Table III is NOT run here: it needs the private splits and is scored by"
echo "the server. See scripts/table03_submission.sh."
