#!/usr/bin/env bash
set -euo pipefail

local_ip="192.168.45.90"

unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY

export no_proxy="localhost,127.0.0.1,${local_ip}"
export NO_PROXY="${no_proxy}"

cd /vllm-workspace/vllm-ascend

exec python \
  examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
  --host "${local_ip}" \
  --port 8087 \
  --prefiller-hosts "${local_ip}" \
  --prefiller-ports 18347 \
  --decoder-hosts "${local_ip}" \
  --decoder-ports 18348