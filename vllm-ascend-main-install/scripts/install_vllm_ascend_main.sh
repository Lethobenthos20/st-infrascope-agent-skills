#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
  cat <<'EOF'
Usage: install_vllm_ascend.sh

Environment inputs (no version is hard-coded):
  WORK_ROOT=/mnt/share/vllm-build
  VLLM_ASCEND_REF=main                 branch, tag, commit, or PR URL
  VLLM_REF=                             vLLM branch/tag/commit; if empty, use verified.commit
  VLLM_ASCEND_PR=                       optional PR URL/number (overrides REF)
  VLLM_PR=                              optional vLLM PR URL/number (overrides REF)
  PYTHON_BIN=python3
  CANN_HOME=                            CANN root; auto-detected when empty
  SOC_VERSION=                          optional hardware target from npu-smi
  PROXY_URL=                            optional HTTP proxy
  GIT_SSL_VERIFY=true                   set false only for a controlled proxy without CA
  COMPILE_CUSTOM_KERNELS=1
  MAX_JOBS=                              optional compiler parallelism
  INSTALL=1                             set 0 for sync/preflight only
EOF
}
[[ "${1:-}" =~ ^(-h|--help)$ ]] && { usage; exit 0; }

WORK_ROOT="${WORK_ROOT:-/mnt/share/vllm-build}"
VLLM_DIR="${VLLM_DIR:-$WORK_ROOT/vllm}"
VLLM_ASCEND_DIR="${VLLM_ASCEND_DIR:-$WORK_ROOT/vllm-ascend}"
VLLM_REPO_URL="${VLLM_REPO_URL:-https://github.com/vllm-project/vllm.git}"
VLLM_ASCEND_REPO_URL="${VLLM_ASCEND_REPO_URL:-https://github.com/vllm-project/vllm-ascend.git}"
VLLM_ASCEND_REF="${VLLM_ASCEND_REF:-main}"
VLLM_REF="${VLLM_REF:-}"
VLLM_ASCEND_PR="${VLLM_ASCEND_PR:-}"
VLLM_PR="${VLLM_PR:-}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
CANN_HOME="${CANN_HOME:-}"
SOC_VERSION="${SOC_VERSION:-}"
MAX_JOBS="${MAX_JOBS:-}"
PROXY_URL="${PROXY_URL:-${HTTPS_PROXY:-${https_proxy:-}}}"
GIT_SSL_VERIFY="${GIT_SSL_VERIFY:-true}"
COMPILE_CUSTOM_KERNELS="${COMPILE_CUSTOM_KERNELS:-1}"
INSTALL="${INSTALL:-1}"

log() { printf '[vllm-ascend] %s\n' "$*"; }
die() { printf '[vllm-ascend] ERROR: %s\n' "$*" >&2; exit 1; }
run() { log "+ $*"; "$@"; }

command -v git >/dev/null || die 'git is required'
command -v "$PYTHON_BIN" >/dev/null || die "Python executable not found: $PYTHON_BIN"
if [[ -z "$CANN_HOME" ]]; then
  for candidate in /usr/local/Ascend/cann/current /usr/local/Ascend/cann-*; do
    if [[ -x "$candidate/bin/setenv.bash" ]]; then CANN_HOME="$candidate"; break; fi
  done
fi
[[ -x "$CANN_HOME/bin/setenv.bash" ]] || die "Set CANN_HOME to a directory containing bin/setenv.bash"

# shellcheck disable=SC1091
source "$CANN_HOME/bin/setenv.bash"
export ASCEND_TOOLKIT_HOME="${ASCEND_TOOLKIT_HOME:-$CANN_HOME}"
export ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-$CANN_HOME}"
export COMPILE_CUSTOM_KERNELS TORCH_DEVICE_BACKEND_AUTOLOAD="${TORCH_DEVICE_BACKEND_AUTOLOAD:-0}"
[[ -n "$SOC_VERSION" ]] && export SOC_VERSION
[[ -n "$MAX_JOBS" ]] && export MAX_JOBS

if [[ -n "$PROXY_URL" ]]; then
  export HTTP_PROXY="$PROXY_URL" HTTPS_PROXY="$PROXY_URL" http_proxy="$PROXY_URL" https_proxy="$PROXY_URL"
fi
if [[ "$GIT_SSL_VERIFY" == false ]]; then export GIT_SSL_NO_VERIFY=true; fi

log "Python: $($PYTHON_BIN --version 2>&1)"
log "CANN_HOME: $CANN_HOME"
grep -E '^(Version|version)=' "$CANN_HOME/opp/version.info" 2>/dev/null | head -1 || true
"$PYTHON_BIN" -c 'import torch; print("torch:", torch.__version__)'
"$PYTHON_BIN" -c 'import torch_npu; print("torch_npu:", torch_npu.__version__)'
mkdir -p "$WORK_ROOT"

clone_or_fetch() {
  local url="$1" dir="$2"
  if [[ -d "$dir/.git" ]]; then run git -C "$dir" fetch --all --tags --prune; else run git clone "$url" "$dir"; fi
}

fetch_target() {
  local dir="$1" requested="$2" label="$3" number target
  if [[ "$requested" =~ ^https?://[^/]+/[^/]+/[^/]+/pull/([0-9]+) ]]; then
    number="${BASH_REMATCH[1]}"
  elif [[ "$requested" =~ ^[0-9]+$ ]]; then
    number="$requested"
  elif [[ "$requested" =~ ^refs/pull/([0-9]+)/head$ ]]; then
    number="${BASH_REMATCH[1]}"
  elif [[ "$requested" =~ ^[0-9a-fA-F]{40}$ ]]; then
    run git -C "$dir" fetch origin "$requested"
    printf '%s\n' "$requested"
    return
  else
    run git -C "$dir" fetch origin "$requested"
    printf '%s\n' "origin/$requested"
    return
  fi
  target="refs/remotes/origin/pr-$number"
  run git -C "$dir" fetch origin "pull/$number/head:$target"
  log "$label PR #$number fetched"
  printf '%s\n' "$target"
}

clone_or_fetch "$VLLM_ASCEND_REPO_URL" "$VLLM_ASCEND_DIR"
ASCEND_REQUEST="$VLLM_ASCEND_REF"; [[ -z "$VLLM_ASCEND_PR" ]] || ASCEND_REQUEST="$VLLM_ASCEND_PR"
ASCEND_TARGET="$(fetch_target "$VLLM_ASCEND_DIR" "$ASCEND_REQUEST" vllm-ascend)"
run git -C "$VLLM_ASCEND_DIR" checkout --detach "$ASCEND_TARGET"
run git -C "$VLLM_ASCEND_DIR" submodule sync --recursive
run git -C "$VLLM_ASCEND_DIR" submodule update --init --recursive

if [[ -n "$VLLM_PR" ]]; then
  VLLM_REQUEST="$VLLM_PR"
elif [[ -n "$VLLM_REF" ]]; then
  VLLM_REQUEST="$VLLM_REF"
else
  VERIFIED_FILE="$VLLM_ASCEND_DIR/.github/vllm-main-verified.commit"
  [[ -s "$VERIFIED_FILE" ]] || die 'Set VLLM_REF/VLLM_PR when this vLLM-Ascend ref has no verified.commit'
  VLLM_REQUEST="$(tr -d '[:space:]' < "$VERIFIED_FILE")"
fi
log "vLLM selector: $VLLM_REQUEST"
clone_or_fetch "$VLLM_REPO_URL" "$VLLM_DIR"
VLLM_TARGET="$(fetch_target "$VLLM_DIR" "$VLLM_REQUEST" vllm)"
run git -C "$VLLM_DIR" checkout --detach "$VLLM_TARGET"

if [[ "$INSTALL" != 0 ]]; then
  (cd "$VLLM_DIR" && VLLM_TARGET_DEVICE="${VLLM_TARGET_DEVICE:-empty}" "$PYTHON_BIN" -m pip install -v -e . --no-deps --no-build-isolation)
  (cd "$VLLM_ASCEND_DIR" && COMPILE_CUSTOM_KERNELS="$COMPILE_CUSTOM_KERNELS" "$PYTHON_BIN" -m pip install -v -e . --no-deps --no-build-isolation)
fi

"$PYTHON_BIN" -c 'import vllm, vllm_ascend, torch, torch_npu; print("vllm:", vllm.__version__, vllm.__file__); print("vllm_ascend:", vllm_ascend.__file__); print("torch:", torch.__version__); print("torch_npu:", torch_npu.__version__)'
log "vLLM commit: $(git -C "$VLLM_DIR" rev-parse HEAD)"
log "vLLM-Ascend commit: $(git -C "$VLLM_ASCEND_DIR" rev-parse HEAD)"
log 'Workflow completed'
