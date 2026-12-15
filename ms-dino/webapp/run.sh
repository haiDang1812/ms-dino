#!/bin/bash
# Launch the inspection web app. Override any MSDS_* variable before calling.
cd "$(dirname "$0")/.."
export MSDS_BANKS="${MSDS_BANKS:-$PWD/banks}"
export MSDS_DATA="${MSDS_DATA:-/workspace/data}"
export HF_HOME="${HF_HOME:-/workspace/.hf_home}"
# MSDS_TRITON=localhost:8001 sends inference to the Triton server instead of
# loading the models in this process (MSDS_TRITON_MODEL picks the ensemble).
UVICORN=uvicorn; [ -x .venv/bin/uvicorn ] && UVICORN=.venv/bin/uvicorn   # Triton container has no .venv
exec $UVICORN webapp.server:app --host 127.0.0.1 --port "${MSDS_PORT:-20100}" "$@"
