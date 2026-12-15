#!/usr/bin/env bash
# One-shot setup + launch of MS-DINO-SAM on a Triton Inference Server instance
# (image nvcr.io/nvidia/tritonserver:<ver>-py3 or -pyt-python-py3).
#
# Run from anywhere inside the cloned repo:
#     bash triton/setup.sh            # install, download, then start tritonserver
#     bash triton/setup.sh --no-serve # install and download only
#
# Hugging Face token (DINOv3 is gated), first one found wins:
#   1. $HF_TOKEN in the environment
#   2. the file triton/.hf_token   (git-ignored, never commit it)
#   3. typed at the prompt
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE="${WORKSPACE:-/workspace}"
export HF_HOME="${HF_HOME:-$WORKSPACE/.hf_home}"
BANK_REPO="lhd181204/memory_bank"
DINO="facebook/dinov3-vitl16-pretrain-lvd1689m"
SAM="facebook/sam-vit-base"
MODEL_REPO="$REPO/triton/model_repository"
SERVE=1
[[ "${1:-}" == "--no-serve" ]] && SERVE=0

step() { echo; echo "==> $*"; }

# ------------------------------------------------------------------ token
step "Hugging Face token"
if [[ -z "${HF_TOKEN:-}" && -f "$REPO/triton/.hf_token" ]]; then
    HF_TOKEN="$(tr -d '[:space:]' < "$REPO/triton/.hf_token")"
fi
if [[ -z "${HF_TOKEN:-}" ]]; then
    read -rsp "Paste your HF token (input hidden): " HF_TOKEN; echo
fi
[[ -n "$HF_TOKEN" ]] || { echo "No HF token, cannot download DINOv3."; exit 1; }
# Accept the usual paste mistakes: HF_TOKEN=..., export HF_TOKEN=..., quotes, CR.
HF_TOKEN="$(printf '%s' "$HF_TOKEN" | tr -d '\r\n\t "'"'" | sed -E 's/^(export)?HF_TOKEN=//')"
if [[ ! "$HF_TOKEN" =~ ^hf_[A-Za-z0-9]{20,}$ ]]; then
    echo "The HF token does not look like hf_XXXX (got ${#HF_TOKEN} chars starting '${HF_TOKEN:0:3}')."
    echo "Put only the token itself in triton/.hf_token, nothing else."
    exit 1
fi
export HF_TOKEN
mkdir -p "$HF_HOME"
printf '%s' "$HF_TOKEN" > "$HF_HOME/token"      # huggingface_hub reads this file
chmod 600 "$HF_HOME/token"
echo "token stored in $HF_HOME/token"

# ------------------------------------------------------------ python deps
step "Python packages"
PY=python3
PIP=("$PY" -m pip install --no-cache-dir)
# Ubuntu 24.04 based images mark the system Python as externally managed.
if "$PY" -m pip install --help 2>/dev/null | grep -q -- --break-system-packages; then
    PIP+=(--break-system-packages)
fi
if ! "$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    "${PIP[@]}" torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
fi
"${PIP[@]}" "transformers==4.57.1" "accelerate" "safetensors" "huggingface_hub>=0.34" \
    numpy scipy scikit-image scikit-learn tifffile pillow opencv-python-headless \
    "tritonclient[http]"
"$PY" - <<'EOF'
import torch, transformers
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
print("transformers", transformers.__version__)
EOF

step "Checking the HF token"
"$PY" - <<'EOF'
import sys
from huggingface_hub import whoami
try:
    print("logged in to Hugging Face as", whoami()["name"])
except Exception as exc:
    sys.exit(f"HF token rejected ({type(exc).__name__}). Create a new read token at "
             "https://huggingface.co/settings/tokens and accept the DINOv3 licence.")
EOF

# ---------------------------------------------------------- memory banks
step "Memory banks -> $REPO/banks"
"$PY" - "$BANK_REPO" "$REPO/banks" <<'EOF'
import sys
from huggingface_hub import snapshot_download
repo, out = sys.argv[1], sys.argv[2]
# Public dataset: download anonymously, so a token problem cannot block it.
snapshot_download(repo_id=repo, repo_type="dataset", local_dir=out, token=False)
EOF
# The banks must sit directly in banks/<category>.pt.
if ! ls "$REPO"/banks/*.pt >/dev/null 2>&1; then
    found="$(find "$REPO/banks" -name '*.pt' | head -1)"
    [[ -n "$found" ]] && mv "$(dirname "$found")"/* "$REPO/banks/"
fi
n=$(ls "$REPO"/banks/*.pt 2>/dev/null | wc -l)
echo "$n memory banks: $(cd "$REPO/banks" && ls *.pt | tr '\n' ' ')"
[[ "$n" -eq 8 ]] || echo "WARNING: expected 8 banks"

# --------------------------------------------------- DINOv3 + SAM weights
step "Model weights (DINOv3, SAM) -> $HF_HOME"
"$PY" - "$DINO" "$SAM" <<'EOF'
import sys
from huggingface_hub import snapshot_download
for repo in sys.argv[1:]:
    print("  ", repo, "->", snapshot_download(repo_id=repo))
EOF

# ------------------------------------------------------------ dry run
step "Loading the model once outside Triton (catches errors early)"
( cd "$REPO" && "$PY" - <<'EOF'
from msdinosam.pipeline import Pipeline, CategoryModel
p = Pipeline(device="cuda:0", load_sam_model=True)
m = CategoryModel.load("banks/fabric.pt", "cuda:0")
print("pipeline OK, fabric tau =", round(m.threshold, 3))
EOF
)

# --------------------------------------------------------------- serve
if [[ "$SERVE" -eq 0 ]]; then
    echo; echo "Done. Start the server with:"
    echo "  HF_HOME=$HF_HOME tritonserver --model-repository=$MODEL_REPO"
    exit 0
fi
step "Starting tritonserver (HTTP 8000, gRPC 8001, metrics 8002)"
echo "Test from another shell:"
echo "  python3 $REPO/triton/client.py --image <image.png> --category fabric"
export HF_HUB_OFFLINE=1          # everything is cached now
exec tritonserver --model-repository="$MODEL_REPO"
