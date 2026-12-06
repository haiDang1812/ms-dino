#!/usr/bin/env bash
# Stage 1 — build the memory banks and calibrate the threshold.
#
# Reads train/good only. SAM is not loaded. Writes one <category>.pt per
# category plus a readable <category>.json of the same provenance.
#
#   DATA_AD2=/data/mvtec_ad_2 bash scripts/fit.sh
set -euo pipefail

DATA="${DATA_AD2:?set DATA_AD2 to the MVTec AD 2 root}"
BANKS="${BANKS:-./banks}"

python -m msdinosam fit --data "$DATA" --banks "$BANKS" "$@"
