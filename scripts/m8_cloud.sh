#!/usr/bin/env bash
# M8 7B cloud helper (AutoDL-friendly).
#
#   upload   push the repo (without .venv/runs/node_modules) to the instance
#   bootstrap  upload + run env on the instance
#   env      prepare/check the instance (CUDA, .venv, deps, HF cache)
#   run      run one 7B phase (baseline|rtn|gptq|compare)
#   fetch    pull evidence from the instance into local runs/m8-cloud/
#
# The instance is reached over SSH. Set these locally (not in the repo):
#   M8_HOST   instance host, e.g. region-xx.autodl.com
#   M8_PORT   ssh port from the AutoDL login command (default 22)
#   M8_USER   ssh user, usually root
#   M8_KEY    private key path in WSL; omit only for interactive password auth
# Optional:
#   M8_CODE_DIR    remote repo dir, default autodl-tmp/crucible
#   M8_REMOTE_DIR  remote evidence dir, default <code dir>/runs/m8-cloud
#
# AutoDL: put the repo and caches on the data disk (autodl-tmp), not /root.
# A 4090 24 GiB image with Python >= 3.10 is required.
# Set M8_NO_GPU=1 to prepare deps in AutoDL no-GPU mode; run phases only on GPU.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${M8_VENV:-$REPO_ROOT/.venv}"
WORKDIR="${M8_WORKDIR:-$REPO_ROOT/runs/m8-cloud}"
LOCAL_DIR="${M8_LOCAL_DIR:-$REPO_ROOT/runs/m8-cloud}"
CODE_DIR="${M8_CODE_DIR:-autodl-tmp/crucible}"
REMOTE_DIR="${M8_REMOTE_DIR:-$CODE_DIR/runs/m8-cloud}"
MODEL_ID="${M8_MODEL_ID:-Qwen/Qwen2.5-7B-Instruct}"
REVISION="${M8_REVISION:-a09a35458c702b33eeacc393d103063234e8bc28}"
GPU_MEMORY="${M8_GPU_MEMORY:-22GiB}"
CPU_MEMORY="${M8_CPU_MEMORY:-4GiB}"
RECIPE_PREFIX="${M8_RECIPE_PREFIX:-qwen2.5-7b}"
PORT="${M8_PORT:-22}"
KEY="${M8_KEY:-}"
PYTHON="${M8_PYTHON:-}"
PIP_INDEX="${M8_PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
TORCH_INDEX="${M8_TORCH_INDEX_URL:-https://mirror.sjtu.edu.cn/pytorch-wheels/cu128}"

if [ -z "$PYTHON" ]; then
    if command -v python3 >/dev/null 2>&1; then
        PYTHON="$(command -v python3)"
    elif [ -x /root/miniconda3/bin/python3 ]; then
        PYTHON=/root/miniconda3/bin/python3
    elif [ -x /opt/conda/bin/python3 ]; then
        PYTHON=/opt/conda/bin/python3
    fi
fi

if [ -z "${HF_HOME:-}" ] && [ -d "$HOME/autodl-tmp" ]; then
    HF_HOME="$HOME/autodl-tmp/hf-cache"
else
    HF_HOME="${HF_HOME:-$REPO_ROOT/runs/.hf-cache}"
fi
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DISABLE_XET=1
export HF_HOME

SSH_OPTS=(-p "$PORT" -o StrictHostKeyChecking=accept-new)
if [ -n "$KEY" ]; then
    SSH_OPTS+=(-i "$KEY" -o IdentitiesOnly=yes)
fi

usage() {
    sed -n '2,21p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

die() {
    echo "[m8] ERROR: $*" >&2
    exit 1
}

require_ssh() {
    : "${M8_HOST:?set M8_HOST to the instance address}"
    : "${M8_USER:?set M8_USER to the ssh user}"
}

install_deps() {
    # Split the install: torch +cu128 is only on the torch index, everything
    # else comes from the PyPI mirror. Pip's default single-connection download
    # from download.pytorch.org times out on AutoDL.
    echo "[m8] installing torch 2.11.0+cu128 from $TORCH_INDEX"
    "$VENV/bin/pip" install -q "torch==2.11.0+cu128" \
        --index-url "$PIP_INDEX" --extra-index-url "$TORCH_INDEX" \
        --timeout 180 --retries 10
    local req="$WORKDIR/requirements-m8.txt"
    mkdir -p "$WORKDIR"
    grep -vE '^(--extra-index-url|torch==)' "$REPO_ROOT/requirements-m1.txt" > "$req"
    echo "[m8] installing remaining deps from $PIP_INDEX"
    "$VENV/bin/pip" install -q -r "$req" --index-url "$PIP_INDEX" \
        --timeout 180 --retries 10
}

cmd_upload() {
    require_ssh
    echo "[m8] uploading $REPO_ROOT -> $M8_USER@$M8_HOST:$CODE_DIR"
    ssh "${SSH_OPTS[@]}" "$M8_USER@$M8_HOST" "mkdir -p '$CODE_DIR'"
    tar -C "$REPO_ROOT" -czf - \
        --exclude='.venv' --exclude='runs' --exclude='web/node_modules' \
        --exclude='__pycache__' --exclude='*.pyc' --exclude='.pytest_cache' \
        --exclude='tmp' . \
        | ssh "${SSH_OPTS[@]}" "$M8_USER@$M8_HOST" "tar -xzf - -C '$CODE_DIR'"
    echo "[m8] upload done"
}

cmd_bootstrap() {
    cmd_upload
    ssh "${SSH_OPTS[@]}" "$M8_USER@$M8_HOST" \
        "cd '$CODE_DIR' && scripts/m8_cloud.sh env"
}

cmd_env() {
    if [ "${M8_NO_GPU:-0}" = "1" ]; then
        echo "[m8] no-GPU mode: skipping nvidia-smi / CUDA probe"
    else
        command -v nvidia-smi >/dev/null || die "nvidia-smi not found"
        nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

        local mem_mib
        mem_mib="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')"
        if [ "${mem_mib:-0}" -lt 20000 ]; then
            die "GPU memory ${mem_mib} MiB < 20000 MiB; M8 needs a 24 GiB card"
        fi
    fi

    [ -n "$PYTHON" ] || die "python3 not found; set M8_PYTHON to an absolute path"
    "$PYTHON" -c 'import sys; assert sys.version_info >= (3, 10), sys.version'
    "$PYTHON" --version

    if [ ! -x "$VENV/bin/python" ]; then
        echo "[m8] creating venv at $VENV with $PYTHON"
        "$PYTHON" -m venv "$VENV"
        install_deps
    elif [ "${M8_INSTALL:-0}" = "1" ]; then
        install_deps
    else
        echo "[m8] venv exists; set M8_INSTALL=1 to reinstall deps"
    fi

    mkdir -p "$HF_HOME" "$WORKDIR"

    "$VENV/bin/python" - <<'PY'
import torch

print("torch", torch.__version__, "cuda", torch.version.cuda)
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0),
          "capability", torch.cuda.get_device_capability(0),
          "total_GiB", round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2))
else:
    print("[m8] CUDA not available (expected in no-GPU mode)")
if torch.version.cuda != "12.8":
    print("[m8] WARNING: wheels are cu128 but torch reports", torch.version.cuda)
PY

    git -C "$REPO_ROOT" describe --tags --always --dirty
    df -h "$HF_HOME" | tail -1
    echo "[m8] env ready: HF_ENDPOINT=$HF_ENDPOINT HF_HOME=$HF_HOME WORKDIR=$WORKDIR"
}

cmd_run() {
    if [ "${M8_NO_GPU:-0}" = "1" ]; then
        die "M8_NO_GPU=1: phases need a GPU; switch the instance back to GPU mode"
    fi
    local method="${1:-}"
    shift || true
    case "$method" in
        baseline|rtn|gptq|awq|compare) ;;
        *) usage; exit 2 ;;
    esac

    [ -x "$VENV/bin/python" ] || die "missing $VENV; run: scripts/m8_cloud.sh env"
    mkdir -p "$WORKDIR"
    cd "$REPO_ROOT"

    local -a args=(
        --method "$method"
        --workdir "$WORKDIR"
        --model-id "$MODEL_ID"
        --revision "$REVISION"
        --gpu-memory "$GPU_MEMORY"
        --cpu-memory "$CPU_MEMORY"
        --recipe-prefix "$RECIPE_PREFIX"
    )
    echo "[m8] $VENV/bin/python -m ci.m2_methods ${args[*]} $*"
    "$VENV/bin/python" -m ci.m2_methods "${args[@]}" "$@"

    echo "[m8] phase done; evidence under $WORKDIR"
    echo "[m8] pull it now from the local machine: scripts/m8_cloud.sh fetch"
}

cmd_fetch() {
    require_ssh
    mkdir -p "$LOCAL_DIR"
    echo "[m8] fetching $M8_USER@$M8_HOST:$REMOTE_DIR -> $LOCAL_DIR"

    # Evidence only: db, state/matrix/phase json, logs. Weights are large and
    # reproducible from phase_quantize_*.json, so keep them on the instance.
    ssh "${SSH_OPTS[@]}" "$M8_USER@$M8_HOST" \
        "tar -C '$REMOTE_DIR' -czf - \
            --exclude='artifacts' --exclude='.cache' \
            --exclude='*.safetensors' --exclude='*.bin' \
            --exclude='*.pt' --exclude='*.gguf' ." \
        | tar -xzf - -C "$LOCAL_DIR"

    test -s "$LOCAL_DIR/crucible.db" || die "fetch produced no crucible.db"
    du -sh "$LOCAL_DIR"
    find "$LOCAL_DIR" -maxdepth 1 -type f -printf '%f %s bytes\n' | sort
}

case "${1:-}" in
    upload) shift; cmd_upload "$@" ;;
    bootstrap) shift; cmd_bootstrap "$@" ;;
    env) shift; cmd_env "$@" ;;
    run) shift; cmd_run "$@" ;;
    fetch) shift; cmd_fetch "$@" ;;
    -h|--help|help|"") usage ;;
    *) usage; exit 2 ;;
esac
