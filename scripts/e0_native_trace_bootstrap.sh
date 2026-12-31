#!/usr/bin/env bash
# Trace one native training step of a frozen PE on rented GPUs.
#   PE=PE_moe   bash scripts/e0_native_trace_bootstrap.sh            (one node, 8 GPUs)
#   PE=PE_dense NNODES=8 NODE_RANK=<k> MASTER_ADDR=<node 0> bash ...  (32 GPUs in total)
# Run the dense command on every node, node 0 first. Then copy every node's
# TRACE_DIR into one folder and run: e0_native_trace.py --audit <folder>
set -euo pipefail

REFERENCE_SHA="9a711521ac2973fe230a3f38efc6aedfc7d1f9c6"
PE="${PE:?PE must be PE_moe or PE_dense}"
PLANLOCK_REPO="${PLANLOCK_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_PORT="${MASTER_PORT:-29500}"
NETWORK_INTERFACE="${NETWORK_INTERFACE:-}"
WORK_ROOT="${WORK_ROOT:-$HOME/planlock-e0-trace-node-$NODE_RANK}"
REFERENCE_REPO="${REFERENCE_REPO:-$WORK_ROOT/torchtitan}"
VENV="${VENV:-$WORK_ROOT/.venv}"
# A new folder per attempt, so a retry never collides with a failed run.
TRACE_DIR="${TRACE_DIR:-$HOME/planlock-e0-trace-$PE-$(date -u +%Y%m%dT%H%M%SZ)}"
# The release the tracer was rehearsed with. Override both for another CUDA build.
TORCH_SPEC="${TORCH_SPEC:-torch==2.16.0}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://pypi.org/simple}"

command -v git >/dev/null
command -v python3 >/dev/null
command -v nvidia-smi >/dev/null
mkdir -p "$WORK_ROOT"
nvidia-smi -L

if [[ ! -d "$REFERENCE_REPO/.git" ]]; then
  git clone https://github.com/pytorch/torchtitan.git "$REFERENCE_REPO"
  git -C "$REFERENCE_REPO" checkout --detach "$REFERENCE_SHA"
fi
test "$(git -C "$REFERENCE_REPO" rev-parse HEAD)" = "$REFERENCE_SHA"
test -z "$(git -C "$REFERENCE_REPO" status --porcelain)"

if [[ ! -x "$VENV/bin/python" ]]; then
  python3 -m venv "$VENV"
fi
"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/python" -m pip install "$TORCH_SPEC" --index-url "$TORCH_INDEX_URL"
"$VENV/bin/python" -m pip install -e "$REFERENCE_REPO"
# The pinned tokenizer code needs the 0.x API.
"$VENV/bin/python" -m pip install "tokenizers>=0.15,<1"

# Fail before the run if this PyTorch build cannot use the installed driver.
"$VENV/bin/python" - <<'PY'
import torch
assert torch.cuda.is_available(), "PyTorch cannot use the GPUs: check the driver against the CUDA build"
assert torch.distributed.is_nccl_available(), "PyTorch has no NCCL support"
print("torch", torch.__version__, "CUDA", torch.version.cuda, "GPUs", torch.cuda.device_count())
PY

args=(--reference-repo "$REFERENCE_REPO" --pe "$PE" --output "$TRACE_DIR"
      --nnodes "$NNODES" --node-rank "$NODE_RANK")
if [[ "$NNODES" != 1 ]]; then
  args+=(--rdzv-endpoint "${MASTER_ADDR:?MASTER_ADDR must be the private address of node 0}:$MASTER_PORT")
fi
if [[ -n "${NPROC_PER_NODE:-}" ]]; then
  args+=(--nproc-per-node "$NPROC_PER_NODE")
fi
if [[ -n "$NETWORK_INTERFACE" ]]; then
  args+=(--network-interface "$NETWORK_INTERFACE")
fi

set +e
"$VENV/bin/python" "$PLANLOCK_REPO/scripts/e0_native_trace.py" "${args[@]}"
status=$?
set -e
if [[ -d "$TRACE_DIR" ]]; then
  ls -l "$TRACE_DIR"
  tar -czf "$TRACE_DIR-node$NODE_RANK.tar.gz" -C "$(dirname "$TRACE_DIR")" "$(basename "$TRACE_DIR")"
  echo "Copy this file before releasing the machine: $TRACE_DIR-node$NODE_RANK.tar.gz"
fi
exit "$status"
