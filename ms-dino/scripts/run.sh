#!/usr/bin/env bash
# Both stages in one process — the encoder is loaded once.
#
# Reuses a bank already on disk if it matches this configuration, so re-running
# after an interruption does not rebuild what is already there.
#
#   DATA_AD2=/data/mvtec_ad_2 bash scripts/run.sh
#   DATA_AD2=... CATS="can vial" bash scripts/run.sh
set -euo pipefail

DATA="${DATA_AD2:?set DATA_AD2 to the MVTec AD 2 root}"
BANKS="${BANKS:-./banks}"
OUT="${OUT:-./out}"

python -m msdinosam run --data "$DATA" --banks "$BANKS" --out "$OUT" \
    ${SPLITS:+--splits $SPLITS} ${CATS:+--cats $CATS} "$@"
