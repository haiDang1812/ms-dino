#!/usr/bin/env bash
# Stage 2 — score test images with banks already fitted.
#
# Refuses any bank that was not built for this configuration. Writes the float16
# TIFF map and the thresholded PNG mask the MVTec AD 2 server expects.
#
#   DATA_AD2=/data/mvtec_ad_2 bash scripts/infer.sh
#   DATA_AD2=... SPLITS="test_private test_private_mixed" bash scripts/infer.sh
set -euo pipefail

DATA="${DATA_AD2:?set DATA_AD2 to the MVTec AD 2 root}"
BANKS="${BANKS:-./banks}"
OUT="${OUT:-./out}"

python -m msdinosam infer --data "$DATA" --banks "$BANKS" --out "$OUT" \
    ${SPLITS:+--splits $SPLITS} "$@"
