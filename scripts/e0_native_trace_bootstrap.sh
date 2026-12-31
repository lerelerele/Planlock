#!/usr/bin/env bash
# Trace one native training step of a frozen PE on rented GPUs.
#   PE=PE_moe   bash scripts/e0_native_trace_bootstrap.sh            (one node, 8 GPUs)
#   PE=PE_dense RUN_ID=<same-id> NNODES=8 NODE_RANK=<k> MASTER_ADDR=<node 0> bash ...  (32 GPUs in total)
# Run the dense command on every node, node 0 first. Then copy every node's
# TRACE_DIR into one folder and run: e0_native_trace.py --audit <folder>
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1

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
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-0}"
TRACE_TIMEOUT="${TRACE_TIMEOUT:-1800}"
RUN_ID="${RUN_ID:-}"
# The release the tracer was rehearsed with. Override both for another CUDA build.
TORCH_SPEC="${TORCH_SPEC:-torch==2.16.0}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://pypi.org/simple}"

die() { echo "ERROR: $*" >&2; exit 1; }
case "$PE" in
  PE_moe) world=8 ;;
  PE_dense) world=32 ;;
  *) die "unknown PE" ;;
esac
[[ "$NNODES" =~ ^[1-9][0-9]?$ && "$NODE_RANK" =~ ^(0|[1-9][0-9]?)$ ]] || die "invalid node count or index"
[[ "$TRACE_TIMEOUT" =~ ^[1-9][0-9]*$ && "$PREFLIGHT_ONLY" =~ ^[01]$ ]] || die "invalid timeout or flag"
(( NODE_RANK < NNODES && world % NNODES == 0 )) || die "invalid topology"
[[ "$PE" != PE_moe || "$NNODES" == 1 ]] || die "PE_moe requires one node"
NPROC_PER_NODE="${NPROC_PER_NODE:-$((world / NNODES))}"
[[ "$NPROC_PER_NODE" == $((world / NNODES)) ]] || die "wrong number of GPUs per node"
[[ -z "$RUN_ID" || "$RUN_ID" =~ ^[a-zA-Z0-9_-]{1,80}$ ]] || die "invalid RUN_ID"
if (( NNODES > 1 )); then
  [[ -n "${MASTER_ADDR:-}" && -n "$RUN_ID" ]] || die "provide MASTER_ADDR and a shared fresh RUN_ID"
  [[ "$MASTER_PORT" =~ ^[1-9][0-9]{0,4}$ ]] && (( MASTER_PORT < 65536 )) || die "invalid port"
fi
for tool in git python3 nvidia-smi tar mktemp; do
  command -v "$tool" >/dev/null || die "missing $tool"
done
git -C "$PLANLOCK_REPO" rev-parse --verify HEAD >/dev/null
test -z "$(git -C "$PLANLOCK_REPO" status --porcelain)" || die "Planlock checkout is dirty"
gpu_list=$(nvidia-smi --query-gpu=index --format=csv,noheader)
gpu_count=$(printf '%s\n' "$gpu_list" | grep -c '[0-9]' || true)
(( gpu_count >= NPROC_PER_NODE )) || die "need $NPROC_PER_NODE NVIDIA GPUs, found $gpu_count"
mkdir -p -- "$WORK_ROOT"
if [[ -n "${TRACE_DIR:-}" ]]; then
  TRACE_DIR="${TRACE_DIR%/}"
  [[ ! -e "$TRACE_DIR-node$NODE_RANK.tar.gz" ]] || die "archive already exists"
  mkdir -- "$TRACE_DIR" || die "TRACE_DIR must be new"
else
  TRACE_DIR=$(mktemp -d "$HOME/planlock-e0-trace-$PE-XXXXXXXX")
fi
TRACE_DIR=$(cd "$TRACE_DIR" && pwd -P)
archive="$TRACE_DIR-node$NODE_RANK.tar.gz"
phase=dependencies
finish() {
  local status=$?
  trap - EXIT
  printf 'phase=%s\nexit_code=%s\n' "$phase" "$status" > "$TRACE_DIR/bootstrap-status.txt"
  (set -o noclobber; tar -czf - -C "$(dirname "$TRACE_DIR")" -- "$(basename "$TRACE_DIR")" > "$archive")
  tar -tzf "$archive" >/dev/null
  echo "Copy before releasing the machine: $archive"
  exit "$status"
}
trap finish EXIT
printf 'Attempt directory: %s\n' "$TRACE_DIR"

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
constraints=$(mktemp "$WORK_ROOT/constraints-XXXXXXXX")
printf '%s\n' "$TORCH_SPEC" 'tokenizers>=0.15,<1' > "$constraints"
"$VENV/bin/python" -m pip install -c "$constraints" -e "$REFERENCE_REPO"
"$VENV/bin/python" -m pip check
"$VENV/bin/python" -c 'import torch, tokenizers, torchtitan; print("torch",torch.__version__,"tokenizers",tokenizers.__version__)'

args=(--reference-repo "$REFERENCE_REPO" --pe "$PE" --output "$TRACE_DIR"
      --nnodes "$NNODES" --node-rank "$NODE_RANK" --nproc-per-node "$NPROC_PER_NODE"
      --timeout "$TRACE_TIMEOUT")
if (( NNODES > 1 )); then
  args+=(--rdzv-endpoint "$MASTER_ADDR:$MASTER_PORT")
fi
if [[ -n "$RUN_ID" ]]; then args+=(--run-id "$RUN_ID"); fi
if [[ -n "$NETWORK_INTERFACE" ]]; then args+=(--network-interface "$NETWORK_INTERFACE"); fi
if [[ "$PREFLIGHT_ONLY" == 1 ]]; then args+=(--preflight-only); fi
phase=launcher
"$VENV/bin/python" "$PLANLOCK_REPO/scripts/e0_native_trace.py" "${args[@]}"
phase=finished
