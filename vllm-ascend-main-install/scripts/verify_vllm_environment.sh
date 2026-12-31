#!/usr/bin/env bash
set -Eeuo pipefail
: "${VLLM_DIR:?Set VLLM_DIR}"; : "${VLLM_ASCEND_DIR:?Set VLLM_ASCEND_DIR}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

"$PYTHON_BIN" -c 'import vllm, vllm_ascend, torch, torch_npu; print("vllm:", vllm.__version__, vllm.__file__); print("vllm_ascend:", vllm_ascend.__file__); print("torch:", torch.__version__); print("torch_npu:", torch_npu.__version__)'
"$PYTHON_BIN" -m pip show vllm vllm-ascend torch torch-npu triton-ascend || true

printf 'vLLM HEAD: '; git -C "$VLLM_DIR" rev-parse HEAD
printf 'vLLM-Ascend HEAD: '; git -C "$VLLM_ASCEND_DIR" rev-parse HEAD
printf '\nWorking tree changes:\n'; git -C "$VLLM_DIR" status --short; git -C "$VLLM_ASCEND_DIR" status --short

printf '\nCANN & compile cache isolation:\n'
for v in ASCEND_TOOLKIT_HOME ASCEND_CUSTOM_OPP_PATH TORCHINDUCTOR_CACHE_DIR ASCEND_CACHE_PATH TRITON_CACHE_DIR VLLM_CACHE_ROOT; do
  printf '  %s=%s\n' "$v" "${!v:-<unset>}"
done
if [[ -n "${ASCEND_TOOLKIT_HOME:-}" && -f "$ASCEND_TOOLKIT_HOME/opp/version.info" ]]; then
  grep -E '^(Version|version)=' "$ASCEND_TOOLKIT_HOME/opp/version.info" | head -1 || true
fi

if [[ -n "${ASCEND_CUSTOM_OPP_PATH:-}" ]] && command -v readelf >/dev/null 2>&1; then
  printf '\nCustom OPP DT_NEEDED audit:\n'
  IFS=':' read -r -a opp_dirs <<< "$ASCEND_CUSTOM_OPP_PATH"
  for d in "${opp_dirs[@]}"; do
    so="$d/op_api/lib/libcust_opapi.so"
    if [[ -f "$so" ]]; then
      printf '  %s\n' "$so"
      if readelf -d "$so" 2>/dev/null | grep -q '\[libopapi\.so\]'; then
        printf '  [WARN] %s links base libopapi.so in DT_NEEDED (risk of dlsym hijacking native ops!)\n' "$so" >&2
      fi
    fi
  done
fi

printf '\npip check (diagnostic only, do NOT upgrade torch to silence):\n'
"$PYTHON_BIN" -m pip check || true
