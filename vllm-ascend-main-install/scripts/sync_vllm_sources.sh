#!/usr/bin/env bash
set -Eeuo pipefail

usage() { cat <<'EOF'
Usage: sync_vllm_sources.sh
Required: VLLM_ASCEND_REF (branch/tag/commit/PR URL)
Optional: VLLM_REF, VLLM_ASCEND_PR, VLLM_PR, WORK_ROOT, VLLM_DIR,
VLLM_ASCEND_DIR, VLLM_REPO_URL, VLLM_ASCEND_REPO_URL.
If VLLM_REF/VLLM_PR is empty, .github/vllm-main-verified.commit is used.
EOF
}
[[ "${1:-}" =~ ^(-h|--help)$ ]] && { usage; exit 0; }
: "${VLLM_ASCEND_REF:?Set VLLM_ASCEND_REF to a branch, tag, commit, or PR URL}"
WORK_ROOT="${WORK_ROOT:-/mnt/share/vllm-build}"
VLLM_DIR="${VLLM_DIR:-$WORK_ROOT/vllm}"
VLLM_ASCEND_DIR="${VLLM_ASCEND_DIR:-$WORK_ROOT/vllm-ascend}"
VLLM_REPO_URL="${VLLM_REPO_URL:-https://github.com/vllm-project/vllm.git}"
VLLM_ASCEND_REPO_URL="${VLLM_ASCEND_REPO_URL:-https://github.com/vllm-project/vllm-ascend.git}"
VLLM_REF="${VLLM_REF:-}"; VLLM_ASCEND_PR="${VLLM_ASCEND_PR:-}"; VLLM_PR="${VLLM_PR:-}"
log(){ printf '[source-sync] %s\n' "$*"; }; run(){ log "+ $*"; "$@"; }
clone_or_fetch(){ local url="$1" dir="$2"; if [[ -d "$dir/.git" ]]; then run git -C "$dir" fetch --all --tags --prune; else run git clone "$url" "$dir"; fi; }
fetch_target(){
  local dir="$1" requested="$2" number
  if [[ "$requested" =~ ^https?://[^/]+/[^/]+/[^/]+/pull/([0-9]+) ]]; then number="${BASH_REMATCH[1]}"
  elif [[ "$requested" =~ ^[0-9]+$ ]]; then number="$requested"
  elif [[ "$requested" =~ ^[0-9a-fA-F]{40}$ ]]; then run git -C "$dir" fetch origin "$requested"; printf '%s\n' "$requested"; return
  else run git -C "$dir" fetch origin "$requested"; printf 'origin/%s\n' "$requested"; return; fi
  run git -C "$dir" fetch origin "pull/$number/head:refs/remotes/origin/pr-$number"
  printf 'refs/remotes/origin/pr-%s\n' "$number"
}
mkdir -p "$WORK_ROOT"
clone_or_fetch "$VLLM_ASCEND_REPO_URL" "$VLLM_ASCEND_DIR"
ascend_request="${VLLM_ASCEND_PR:-$VLLM_ASCEND_REF}"
ascend_target="$(fetch_target "$VLLM_ASCEND_DIR" "$ascend_request")"
run git -C "$VLLM_ASCEND_DIR" checkout --detach "$ascend_target"
run git -C "$VLLM_ASCEND_DIR" submodule sync --recursive
run git -C "$VLLM_ASCEND_DIR" submodule update --init --recursive
if [[ -n "$VLLM_PR" ]]; then vllm_request="$VLLM_PR"
elif [[ -n "$VLLM_REF" ]]; then vllm_request="$VLLM_REF"
else vllm_request="$(tr -d '[:space:]' < "$VLLM_ASCEND_DIR/.github/vllm-main-verified.commit")"; fi
[[ -n "$vllm_request" ]] || { echo 'No vLLM selector available' >&2; exit 2; }
clone_or_fetch "$VLLM_REPO_URL" "$VLLM_DIR"
vllm_target="$(fetch_target "$VLLM_DIR" "$vllm_request")"
run git -C "$VLLM_DIR" checkout --detach "$vllm_target"
log "vLLM: $(git -C "$VLLM_DIR" rev-parse HEAD)"
log "vLLM-Ascend: $(git -C "$VLLM_ASCEND_DIR" rev-parse HEAD)"
