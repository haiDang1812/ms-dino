#!/usr/bin/env bash
# Table III — generate the masks for the MVTec AD 2 server.
#
#   DATA_AD2=/data/mvtec_ad_2 bash scripts/table03_submission.sh
#
# The numbers in Table III come back from benchmark.mvtec.com. Nothing here
# computes them: test_private and test_private_mixed have no public ground
# truth. This script only produces the files to upload.
#
# Output layout the server expects:
#   <out>/anomaly_images/<category>/<split>/<name>.tiff              float16 map
#   <out>/anomaly_images_thresholded/<category>/<split>/<name>.png   binary mask
set -euo pipefail

DATA_AD2="${DATA_AD2:-../data}"
OUT="${OUT:-./submission}"

cd "$(dirname "$0")/.."

python -m experiments.submit_private \
    --data_path "$DATA_AD2" \
    --out_dir "$OUT" \
    --splits test_private test_private_mixed

# Disk fills fast at native resolution. To stream each (category, split) block
# to a HuggingFace dataset repo and delete it locally afterwards, add:
#
#   --hf_repo <user>/<repo> --hf_private 1 --hf_delete 1
#
# Uploading per image would hit HF rate limits (one commit each); per block it
# is 16 commits and only one split's worth of files on disk at a time.

echo
echo "Now validate before uploading:"
echo "  cd MVTecAD2_public_code_utils"
echo "  python check_and_prepare_data_for_upload.py $OUT"
