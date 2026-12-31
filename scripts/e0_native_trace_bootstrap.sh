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
PLANLOCK_E0_IMAGE_ROOT="${PLANLOCK_E0_IMAGE_ROOT:-/opt/planlock-e0}"
PLANLOCK_E0_PREBUILT="${PLANLOCK_E0_PREBUILT:-}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-0}"
TRACE_TIMEOUT="${TRACE_TIMEOUT:-1800}"
RUN_ID="${RUN_ID:-}"
# The release the tracer was rehearsed with. Override both for another CUDA build.
TORCH_SPEC="${TORCH_SPEC:-torch==2.16.0}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://pypi.org/simple}"

die() { echo "ERROR: $*" >&2; exit 1; }

image_prebuilt=0
if [[ -f "$PLANLOCK_E0_IMAGE_ROOT/prebuilt.env" && -x "$PLANLOCK_E0_IMAGE_ROOT/.venv/bin/python" ]]; then
  image_prebuilt=1
fi
[[ "$PLANLOCK_E0_PREBUILT" =~ ^(|0|1)$ ]] || die "invalid PLANLOCK_E0_PREBUILT"
if [[ "$PLANLOCK_E0_PREBUILT" == 1 && "$image_prebuilt" != 1 ]]; then
  die "prebuilt environment requested but $PLANLOCK_E0_IMAGE_ROOT is missing"
fi
if [[ "$PLANLOCK_E0_PREBUILT" == 0 ]]; then
  image_prebuilt=0
fi
if (( image_prebuilt )); then
  REFERENCE_REPO="${REFERENCE_REPO:-$PLANLOCK_E0_IMAGE_ROOT/torchtitan}"
  VENV="${VENV:-$PLANLOCK_E0_IMAGE_ROOT/.venv}"
else
  REFERENCE_REPO="${REFERENCE_REPO:-$WORK_ROOT/torchtitan}"
  VENV="${VENV:-$WORK_ROOT/.venv}"
fi
using_prebuilt=0
if (( image_prebuilt )) && [[ "$VENV" == "$PLANLOCK_E0_IMAGE_ROOT/.venv" ]]; then
  using_prebuilt=1
fi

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

if (( using_prebuilt )); then
  [[ -f "$PLANLOCK_E0_IMAGE_ROOT/prebuilt.env" ]] || die "prebuilt marker is missing"
  baked_torch_spec="" baked_torch_index="" baked_torch_version="" baked_python="" baked_sha=""
  while IFS= read -r line || [[ -n "$line" ]]; do
    case "$line" in
      TORCH_SPEC=*) baked_torch_spec="${line#TORCH_SPEC=}" ;;
      TORCH_INDEX_URL=*) baked_torch_index="${line#TORCH_INDEX_URL=}" ;;
      TORCH_VERSION=*) baked_torch_version="${line#TORCH_VERSION=}" ;;
      PYTHON_VERSION=*) baked_python="${line#PYTHON_VERSION=}" ;;
      REFERENCE_SHA=*) baked_sha="${line#REFERENCE_SHA=}" ;;
    esac
  done < "$PLANLOCK_E0_IMAGE_ROOT/prebuilt.env"
  [[ -n "$baked_torch_spec" && -n "$baked_torch_index" && -n "$baked_torch_version" && -n "$baked_sha" ]] \
    || die "prebuilt marker is incomplete"
  [[ "$baked_sha" == "$REFERENCE_SHA" ]] || die "prebuilt TorchTitan pin does not match this bootstrap"
  [[ "$TORCH_SPEC" == "$baked_torch_spec" && "$TORCH_INDEX_URL" == "$baked_torch_index" ]] \
    || die "prebuilt environment was built for $baked_torch_spec from $baked_torch_index"
  [[ -x "$VENV/bin/python" ]] || die "prebuilt virtual environment is missing"
  [[ -d "$REFERENCE_REPO/.git" ]] || die "prebuilt TorchTitan checkout is missing"
  test "$(git -C "$REFERENCE_REPO" rev-parse HEAD)" = "$REFERENCE_SHA" \
    || die "prebuilt TorchTitan commit does not match $REFERENCE_SHA"
  test -z "$(git -C "$REFERENCE_REPO" status --porcelain)" || die "prebuilt TorchTitan checkout is dirty"
  live_python="$("$VENV/bin/python" -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])')"
  if [[ -n "$baked_python" && "$live_python" != "$baked_python" ]]; then
    die "prebuilt Python is $live_python, expected $baked_python"
  fi
  live_torch="$("$VENV/bin/python" -c 'import torch; print(torch.__version__)')"
  [[ "$live_torch" == "$baked_torch_version" ]] \
    || die "prebuilt torch is $live_torch, expected $baked_torch_version"
  case "$TORCH_SPEC" in
    torch==*)
      expected_torch="${TORCH_SPEC#torch==}"
      [[ "$live_torch" == "$expected_torch" || "$live_torch" == "$expected_torch"+* ]] \
        || die "prebuilt torch is $live_torch, expected $TORCH_SPEC"
      ;;
  esac
  "$VENV/bin/python" -c 'import tokenizers, torchtitan; v=tokenizers.__version__; assert v.split(".")[0]=="0", v'
  "$VENV/bin/python" -m pip check
  "$VENV/bin/python" -c 'import torch, tokenizers, torchtitan; print("torch",torch.__version__,"tokenizers",tokenizers.__version__)'
else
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
fi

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
