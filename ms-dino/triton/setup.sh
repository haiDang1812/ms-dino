#!/usr/bin/env bash
# Setup + launch of MS-DINO-SAM on a Triton Inference Server instance
# (image nvcr.io/nvidia/tritonserver:<ver>-py3 or -pyt-python-py3).
#
#     bash triton/setup.sh             # set up what is missing, then (re)start the server
#     bash triton/setup.sh --no-serve  # set up only
#
# Safe to run again and again: every step checks first and is skipped when it
# is already done (packages, token, banks, weights, test images), and any
# tritonserver still running is stopped before the new one starts.
#
# HF token (only needed the first time, to download the gated DINOv3 weights):
# $HF_TOKEN, else triton/.hf_token (git-ignored), else asked once. It is then
# kept in $HF_HOME/token and never asked again.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE="${WORKSPACE:-/workspace}"
export HF_HOME="${HF_HOME:-$WORKSPACE/.hf_home}"
BANK_REPO="lhd181204/memory_bank"
DINO="facebook/dinov3-vitl16-pretrain-lvd1689m"
DINO_B="facebook/dinov3-vitb16-pretrain-lvd1689m"
SAM="facebook/sam-vit-base"
MODEL_REPO="$REPO/triton/model_repository"
SAMPLE_CATEGORY="${SAMPLE_CATEGORY:-vial}"      # smallest MVTec AD 2 category, ~0.8 GB
DATA_DIR="${DATA_DIR:-$WORKSPACE/data}"
# Which models to load. The ensemble pulls in preprocess, dinov3_768,
# dinov3_576 and postprocess. MODELS=ms_dino_sam loads the plain PyTorch model
# instead (both at once is tight on a 12 GB card).
MODELS="${MODELS:-ms_dino_sam_ensemble}"
# MODELS="ms_dino_sam_ensemble ms_dino_sam_vitb_ensemble" also serves the
# ViT-B/16 version; its banks are fitted here for $SAMPLE_CATEGORY (~10 min, once).
WANT_VITB=0; [[ " $MODELS " == *" ms_dino_sam_vitb_ensemble "* ]] && WANT_VITB=1
# GPU tensors between ensemble steps go through Triton's CUDA memory pool
# (default 64 MB). One request needs ~0.5 GB (windows 212 MB + features 289 MB),
# so 2 GB leaves room for ~4 requests in flight.
CUDA_POOL_MB="${CUDA_POOL_MB:-2048}"
HTTP_PORT="${HTTP_PORT:-8000}"; GRPC_PORT="${GRPC_PORT:-8001}"; METRICS_PORT="${METRICS_PORT:-8002}"
PY=python3
SERVE=1
case "${1:-}" in
    --no-serve) SERVE=0 ;;
    ""|--serve-only) ;;          # --serve-only kept for old habits; checks are cheap
    *) echo "usage: bash triton/setup.sh [--no-serve]"; exit 2 ;;
esac

step() { printf '\n==> %s\n' "$*"; }
ok()   { printf '    %s\n' "$*"; }

# ------------------------------------------------------------ python packages
step "Python packages"
deps_ok() {
    "$PY" - <<'EOF' 2>/dev/null
import sys, numpy, torch, transformers, huggingface_hub, scipy, skimage, sklearn, tifffile, PIL
import tritonclient.http, tritonclient.grpc
sys.exit(0 if numpy.__version__.startswith("1.") and torch.cuda.is_available()
         and transformers.__version__ == "4.57.1" else 1)
EOF
}
if deps_ok; then
    ok "already installed"
else
    PIP=("$PY" -m pip install --no-cache-dir -q)
    "$PY" -m pip install --help 2>/dev/null | grep -q -- --break-system-packages \
        && PIP+=(--break-system-packages)
    "$PY" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null \
        || "${PIP[@]}" torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
    # numpy must stay 1.x: the Triton Python backend is built against numpy 1 and
    # mis-decodes string (BYTES) inputs under numpy 2, killing the model process.
    "${PIP[@]}" "transformers==4.57.1" accelerate safetensors "huggingface_hub>=0.34" \
        "numpy<2" "scipy<1.15" "scikit-image<0.25" "scikit-learn<1.6" tifffile pillow \
        "tritonclient[http,grpc]"
    deps_ok || { echo "package install failed"; exit 1; }
    ok "installed"
fi
"$PY" -c "import numpy,torch; print('    numpy', numpy.__version__, '| torch', torch.__version__, '|', torch.cuda.get_device_name(0))"

# --------------------------------------------------------------- memory banks
step "Memory banks -> $REPO/banks"
n_banks() { ls "$REPO"/banks/*.pt 2>/dev/null | wc -l; }
if [[ "$(n_banks)" -ge 8 ]]; then
    ok "already there"
else
    "$PY" - "$BANK_REPO" "$REPO/banks" <<'EOF'
import sys
from huggingface_hub import snapshot_download
# Public dataset: anonymous download, so a token problem cannot block it.
snapshot_download(repo_id=sys.argv[1], repo_type="dataset", local_dir=sys.argv[2], token=False)
EOF
    if [[ "$(n_banks)" -eq 0 ]]; then              # files landed in a sub-folder
        found="$(find "$REPO/banks" -name '*.pt' | head -1)"
        [[ -n "$found" ]] && mv "$(dirname "$found")"/* "$REPO/banks/"
    fi
fi
ok "$(n_banks) banks: $(cd "$REPO/banks" && ls *.pt | tr '\n' ' ')"

# ------------------------------------------------- model weights (+ HF token)
step "Model weights (DINOv3, SAM) in $HF_HOME"
cached() {
    "$PY" - "$@" <<'EOF' 2>/dev/null
import sys
from huggingface_hub import snapshot_download
for repo in sys.argv[1:]:
    snapshot_download(repo_id=repo, local_files_only=True)
EOF
}
WEIGHTS=("$DINO" "$SAM"); [[ "$WANT_VITB" -eq 1 ]] && WEIGHTS+=("$DINO_B")
if cached "${WEIGHTS[@]}"; then
    ok "already cached"
else
    # The token is only needed here, and only once.
    if [[ -z "${HF_TOKEN:-}" && -s "$HF_HOME/token" ]]; then HF_TOKEN="$(cat "$HF_HOME/token")"; fi
    if [[ -z "${HF_TOKEN:-}" && -f "$REPO/triton/.hf_token" ]]; then HF_TOKEN="$(cat "$REPO/triton/.hf_token")"; fi
    if [[ -z "${HF_TOKEN:-}" ]]; then read -rsp "    HF token (input hidden): " HF_TOKEN; echo; fi
    # Accept the usual paste mistakes: HF_TOKEN=..., export ..., quotes, CR.
    HF_TOKEN="$(printf '%s' "$HF_TOKEN" | tr -d '\r\n\t "'"'" | sed -E 's/^(export)?HF_TOKEN=//')"
    [[ "$HF_TOKEN" =~ ^hf_[A-Za-z0-9]{20,}$ ]] || { echo "    HF token must look like hf_XXXX"; exit 1; }
    mkdir -p "$HF_HOME"; printf '%s' "$HF_TOKEN" > "$HF_HOME/token"; chmod 600 "$HF_HOME/token"
    export HF_TOKEN
    "$PY" - "${WEIGHTS[@]}" <<'EOF'
import sys
from huggingface_hub import snapshot_download, whoami
try:
    print("    HF user:", whoami()["name"])
except Exception as exc:
    sys.exit(f"    HF token rejected ({type(exc).__name__}); make a new read token and "
             "accept the DINOv3 licence on its model page")
for repo in sys.argv[1:]:
    snapshot_download(repo_id=repo)
    print("    downloaded", repo)
EOF
fi

# -------------------------------------------- TensorRT engines for the ensembles
# dinov3_768 / dinov3_576 (ViT-L) and dinov3b_768 / dinov3b_576 (ViT-B) need
# model.plan files built on this GPU with the TensorRT version of this Triton
# image. Built once (~5 min per backbone), then skipped.
build_engines() {   # <model dir prefix> <msdinosam model name> <onnx tag>
    local prefix="$1" model="$2" tag="$3"
    local p768="$MODEL_REPO/${prefix}_768/1/model.plan" p576="$MODEL_REPO/${prefix}_576/1/model.plan"
    step "TensorRT engines ${prefix}_768 / ${prefix}_576 ($model)"
    if [[ -s "$p768" && -s "$p576" ]]; then ok "already built"; return; fi
    local lib TRT_VER
    lib="$(ls /usr/lib/x86_64-linux-gnu/libnvinfer.so.10.* 2>/dev/null | head -1 || true)"
    TRT_VER="$(basename "${lib:-libnvinfer.so.10.5.0}" | sed 's/libnvinfer.so.//' | cut -d. -f1-3)"
    ok "Triton image TensorRT: $TRT_VER"
    local PIP=("$PY" -m pip install --no-cache-dir -q)
    "$PY" -m pip install --help 2>/dev/null | grep -q -- --break-system-packages \
        && PIP+=(--break-system-packages)
    "$PY" -c "import tensorrt,sys; sys.exit(0 if tensorrt.__version__.startswith('$TRT_VER') else 1)" 2>/dev/null \
        || "${PIP[@]}" "tensorrt-cu12==$TRT_VER" "onnx==1.17.0" "numpy<2"
    local ONNX_DIR="$WORKSPACE/msds_onnx"
    ( cd "$REPO" && HF_HUB_OFFLINE=1 "$PY" triton/trt/export_onnx.py --model "$model" --res 768 576 --out "$ONNX_DIR" )
    "$PY" "$REPO/triton/trt/build_engine.py" "$ONNX_DIR/dinov3_${tag}_768.onnx" \
        --out "$p768" --min-batch 1 --opt-batch 25 --max-batch 25
    "$PY" "$REPO/triton/trt/build_engine.py" "$ONNX_DIR/dinov3_${tag}_576.onnx" \
        --out "$p576" --min-batch 1 --opt-batch 9 --max-batch 9
    rm -rf "$ONNX_DIR"
}
build_engines dinov3 v3_large vitl16
[[ "$WANT_VITB" -eq 1 ]] && build_engines dinov3b v3_base vitb16

# ---------------------------------------------------------------- test images
step "Test images: MVTec AD 2 $SAMPLE_CATEGORY -> $DATA_DIR/$SAMPLE_CATEGORY"
if [[ -d "$DATA_DIR/$SAMPLE_CATEGORY/test_public" ]]; then
    ok "already there"
else
    mkdir -p "$DATA_DIR"
    curl -fL --retry 5 -C - -o "$DATA_DIR/$SAMPLE_CATEGORY.tar.gz" \
        "https://mvtec-datasets.com/datasets/mvtec_ad2/$SAMPLE_CATEGORY.tar.gz"
    tar -xzf "$DATA_DIR/$SAMPLE_CATEGORY.tar.gz" -C "$DATA_DIR"
    rm -f "$DATA_DIR/$SAMPLE_CATEGORY.tar.gz"
    ok "$(find "$DATA_DIR/$SAMPLE_CATEGORY" -name '*.png' | wc -l) images"
fi

# ------------------------------------------- ViT-B/16 memory banks (if wanted)
# The published banks are ViT-L only; ViT-B banks are fitted here from
# train/good of the sample category, same settings as the paper (Table 4.8).
if [[ "$WANT_VITB" -eq 1 ]]; then
    step "ViT-B/16 memory bank for $SAMPLE_CATEGORY -> $REPO/banks_vitb"
    if [[ -s "$REPO/banks_vitb/$SAMPLE_CATEGORY.pt" ]]; then
        ok "already fitted"
    else
        ( cd "$REPO" && HF_HUB_OFFLINE=1 "$PY" -m msdinosam fit --data "$DATA_DIR" \
            --banks "$REPO/banks_vitb" --cats "$SAMPLE_CATEGORY" --model v3_base )
        ok "fitted $(ls "$REPO"/banks_vitb/*.pt | wc -l) bank(s)"
    fi
fi

[[ "$SERVE" -eq 1 ]] || { step "Setup done (server not started)"; exit 0; }

# ---------------------------------------------------------------------- serve
step "Stopping old tritonserver (if any)"
if pgrep -x tritonserver >/dev/null; then
    ps -o pid=,lstart=,args= -p "$(pgrep -x tritonserver | paste -sd,)" | sed 's/^/    /'
    pkill -x tritonserver || true
    for _ in $(seq 30); do pgrep -x tritonserver >/dev/null || break; sleep 1; done
    pkill -9 -x tritonserver 2>/dev/null || true
    ok "stopped"
else
    ok "none running"
fi
pkill -9 -f triton_python_backend_stub 2>/dev/null || true   # orphaned model processes

port_busy() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }
for p in "$HTTP_PORT" "$GRPC_PORT" "$METRICS_PORT"; do
    for _ in $(seq 15); do port_busy "$p" || break; sleep 1; done
    if port_busy "$p"; then
        echo "    port $p is still held by another program; use other ports, e.g."
        echo "    HTTP_PORT=8010 GRPC_PORT=8011 METRICS_PORT=8012 bash triton/setup.sh"
        exit 1
    fi
done

step "Starting tritonserver: $MODELS (HTTP $HTTP_PORT, gRPC $GRPC_PORT, metrics $METRICS_PORT)"
sample="$(ls "$DATA_DIR/$SAMPLE_CATEGORY"/test_public/bad/*.png 2>/dev/null | head -1 || true)"
ok "when READY, test from another shell:"
ok "python3 $REPO/triton/client.py --url localhost:$GRPC_PORT --model ${MODELS%% *} --category $SAMPLE_CATEGORY --image ${sample:-<image.png>}"
export HF_HUB_OFFLINE=1
load=(); for m in $MODELS; do load+=(--load-model "$m"); done
exec tritonserver --model-repository="$MODEL_REPO" \
    --model-control-mode=explicit "${load[@]}" \
    --cuda-memory-pool-byte-size=0:$((CUDA_POOL_MB * 1024 * 1024)) \
    --pinned-memory-pool-byte-size=$((1024 * 1024 * 1024)) \
    --http-port "$HTTP_PORT" --grpc-port "$GRPC_PORT" --metrics-port "$METRICS_PORT"
