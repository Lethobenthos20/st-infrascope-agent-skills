#!/usr/bin/env bash
# Source this file: source configure_proxy_env.sh
set -Eeuo pipefail
: "${PROXY_URL:?Set PROXY_URL before sourcing this file}"
export HTTP_PROXY="$PROXY_URL" HTTPS_PROXY="$PROXY_URL"
export http_proxy="$PROXY_URL" https_proxy="$PROXY_URL"
export NO_PROXY="${NO_PROXY:-localhost,127.0.0.1,::1}" no_proxy="$NO_PROXY"
if [[ "${GIT_SSL_VERIFY:-true}" == false ]]; then export GIT_SSL_NO_VERIFY=true; fi
printf 'Proxy environment configured for this shell.\n'
