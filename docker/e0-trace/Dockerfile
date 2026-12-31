# Prebuilt environment for scripts/e0_native_trace_bootstrap.sh.
# The Planlock checkout is intentionally absent: clone the reviewed branch at run time.
# Do not override ENTRYPOINT or CMD; Vast Jupyter, SSH and the instance portal depend on them.
FROM vastai/pytorch:cuda-13.2.1-auto

ARG TORCH_SPEC=torch==2.16.0
ARG TORCH_INDEX_URL=https://pypi.org/simple
ARG REFERENCE_SHA=9a711521ac2973fe230a3f38efc6aedfc7d1f9c6

ENV PLANLOCK_E0_IMAGE_ROOT=/opt/planlock-e0 \
    PIP_CACHE_DIR=/opt/planlock-e0/pip-cache \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# Same interpreter the bootstrap uses on this image: /usr/bin/python3 (3.12).
# Same pins as the bootstrap: torch spec/index, tokenizers 0.x, editable TorchTitan.
RUN set -euo pipefail \
    && command -v git >/dev/null \
    && command -v python3 >/dev/null \
    && mkdir -p "$PLANLOCK_E0_IMAGE_ROOT" "$PIP_CACHE_DIR" "$PLANLOCK_E0_IMAGE_ROOT/wheels" \
    && git clone https://github.com/pytorch/torchtitan.git "$PLANLOCK_E0_IMAGE_ROOT/torchtitan" \
    && git -C "$PLANLOCK_E0_IMAGE_ROOT/torchtitan" checkout --detach "$REFERENCE_SHA" \
    && test "$(git -C "$PLANLOCK_E0_IMAGE_ROOT/torchtitan" rev-parse HEAD)" = "$REFERENCE_SHA" \
    && test -z "$(git -C "$PLANLOCK_E0_IMAGE_ROOT/torchtitan" status --porcelain)" \
    && python3 -m venv "$PLANLOCK_E0_IMAGE_ROOT/.venv" \
    && "$PLANLOCK_E0_IMAGE_ROOT/.venv/bin/python" -m pip install --upgrade pip \
    && "$PLANLOCK_E0_IMAGE_ROOT/.venv/bin/python" -m pip install "$TORCH_SPEC" --index-url "$TORCH_INDEX_URL" \
    && printf '%s\n' "$TORCH_SPEC" 'tokenizers>=0.15,<1' > "$PLANLOCK_E0_IMAGE_ROOT/constraints.txt" \
    && "$PLANLOCK_E0_IMAGE_ROOT/.venv/bin/python" -m pip install -c "$PLANLOCK_E0_IMAGE_ROOT/constraints.txt" \
        -e "$PLANLOCK_E0_IMAGE_ROOT/torchtitan" \
    && "$PLANLOCK_E0_IMAGE_ROOT/.venv/bin/python" -m pip check \
    && "$PLANLOCK_E0_IMAGE_ROOT/.venv/bin/python" -c \
        'import torch, tokenizers, torchtitan; print("torch", torch.__version__, "tokenizers", tokenizers.__version__)' \
    && torch_version="$("$PLANLOCK_E0_IMAGE_ROOT/.venv/bin/python" -c 'import torch; print(torch.__version__)')" \
    && python_version="$("$PLANLOCK_E0_IMAGE_ROOT/.venv/bin/python" -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])')" \
    && case "$TORCH_SPEC" in \
         torch==*) expected="${TORCH_SPEC#torch==}" ;; \
         *) echo "TORCH_SPEC must be torch==VERSION" >&2; exit 1 ;; \
       esac \
    && case "$torch_version" in \
         "$expected"|"$expected"+*) ;; \
         *) echo "unexpected torch version: $torch_version" >&2; exit 1 ;; \
       esac \
    && "$PLANLOCK_E0_IMAGE_ROOT/.venv/bin/python" -m pip freeze --exclude-editable \
        > "$PLANLOCK_E0_IMAGE_ROOT/requirements.lock" \
    && "$PLANLOCK_E0_IMAGE_ROOT/.venv/bin/python" -m pip download \
        -d "$PLANLOCK_E0_IMAGE_ROOT/wheels" \
        -c "$PLANLOCK_E0_IMAGE_ROOT/constraints.txt" \
        --index-url "$TORCH_INDEX_URL" \
        "$TORCH_SPEC" \
    && "$PLANLOCK_E0_IMAGE_ROOT/.venv/bin/python" -m pip download \
        -d "$PLANLOCK_E0_IMAGE_ROOT/wheels" \
        -c "$PLANLOCK_E0_IMAGE_ROOT/constraints.txt" \
        -r "$PLANLOCK_E0_IMAGE_ROOT/requirements.lock" \
    && printf '%s\n' \
        "TORCH_SPEC=$TORCH_SPEC" \
        "TORCH_INDEX_URL=$TORCH_INDEX_URL" \
        "TORCH_VERSION=$torch_version" \
        "PYTHON_VERSION=$python_version" \
        "REFERENCE_SHA=$REFERENCE_SHA" \
        > "$PLANLOCK_E0_IMAGE_ROOT/prebuilt.env" \
    && git config --system --add safe.directory "$PLANLOCK_E0_IMAGE_ROOT/torchtitan" \
    && rm -rf "$PIP_CACHE_DIR" \
    && chmod -R a+rX "$PLANLOCK_E0_IMAGE_ROOT"

LABEL org.opencontainers.image.title="planlock-e0-trace" \
      org.opencontainers.image.description="Vast PyTorch image with the Planlock E0 native-trace venv preinstalled. Planlock itself is cloned at run time." \
      org.opencontainers.image.source="https://github.com/lerelerele/Planlock"
