#!/usr/bin/env bash
# Run inside the existing ty_test_r228 container on 192.168.45.90.
set -eo pipefail

# 纯 D 测试的 D 端：设备 4–7，DP2 / TP2 / EP4 / PP1
export RUN_DIR=/workspace/runs/pd-v2
export MODEL_DIR=/home/weights/Qwen3.8-Flash-Next-w4a8-mxfp
export MODEL_NAME=qwen38-a5-pipeline
export LOCAL_IP=192.168.45.90
export NIC_NAME=enp34s0f1
export POOLING=false WORKLOAD_ONLY=performance
export TMPDIR=/tmp/qwen38-pd-v2
export TZ=Asia/Shanghai

unset CPLUS_INCLUDE_PATH CPATH C_INCLUDE_PATH
unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY all_proxy ALL_PROXY

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/cann/share/info/ascendnpu-ir/bin/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi="${ATB_CXX_ABI:-1}"

PYTHON_HOME=/usr/local/python3.12.13
PYTHON_SITE="$PYTHON_HOME/lib/python3.12/site-packages"
export PATH="$PYTHON_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$PYTHON_HOME/lib:$PYTHON_SITE/torch/lib:$PYTHON_SITE/torch_npu/lib:$PYTHON_SITE/memcache_hybrid/lib:$PYTHON_SITE/memfabric_hybrid/lib:$PYTHON_SITE/mooncake:${LD_LIBRARY_PATH:-}"

export VLLM_SERVER_DEV_MODE=1
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export VLLM_ENGINE_READY_TIMEOUT_S=4800
export VLLM_RPC_TIMEOUT=3600000
export VLLM_LOGGING_LEVEL=INFO
export PYTHONHASHSEED=0

unset HCCL_INTRA_ROCE_ENABLE HCCL_BUFFSIZE_EP
unset HIXL_FULLMESH_CONFIG_DIR MC_ASCEND_LOCAL_COMM_RES ASCEND_LOCAL_COMM_RES
unset MC_ASCEND_GLOBAL_RESOURCE_CONFIG
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.link_priority":"PEER2PEER"}'
export MC_TRANSFER_TIMEOUT=120
export ACL_OP_INIT_MODE=1 ASCEND_ENABLE_USE_FABRIC_MEM=1
export VLLM_HOST_IP="$LOCAL_IP" HCCL_IF_IP="$LOCAL_IP"
export GLOO_SOCKET_IFNAME="$NIC_NAME" TP_SOCKET_IFNAME="$NIC_NAME" HCCL_SOCKET_IFNAME="$NIC_NAME"
export no_proxy="localhost,127.0.0.1,$LOCAL_IP" NO_PROXY="localhost,127.0.0.1,$LOCAL_IP"
export HCCL_EXEC_TIMEOUT=204 HCCL_CONNECT_TIMEOUT=120
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_PROC_BIND=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE=AIV ASCEND_BUFFER_POOL=0:0

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="$RUN_DIR/cache/huggingface"
export TORCH_EXTENSIONS_DIR="$RUN_DIR/cache/torch"
export ASCEND_CACHE_PATH="$RUN_DIR/cache/ascend"
export XDG_CACHE_HOME="$RUN_DIR/cache"

custom_env="/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/bin/set_env.bash"
if [[ -f "$custom_env" ]]; then source "$custom_env"; fi

# D 端专用环境。昨晚 D 未启用 FastTokens。
unset VLLM_USE_FASTOKENS
export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7
export HCCL_BUFFSIZE=8192
export HCCL_NPU_SOCKET_PORT_RANGE=61500-61599
export HCCL_IF_BASE_PORT=63000

mkdir -p "$TMPDIR" "$HF_HOME" "$TORCH_EXTENSIONS_DIR" "$ASCEND_CACHE_PATH" \
  "$RUN_DIR/service" "$RUN_DIR/profiling/d/raw"
cd "$RUN_DIR"
exec > >(tee -a "$RUN_DIR/service/d-$(date +%Y%m%d-%H%M%S)-$$.log") 2>&1

exec /usr/local/python3.12.13/bin/python3.12 /usr/local/python3.12.13/bin/vllm serve "$MODEL_DIR" \
  --host 0.0.0.0 \
  --port 18348 \
  --served-model-name "$MODEL_NAME" \
  --generation-config auto \
  --trust-remote-code \
  --quantization ascend \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 2 \
  --data-parallel-address "$LOCAL_IP" \
  --data-parallel-rpc-port 19346 \
  --master-addr "$LOCAL_IP" \
  --master-port 29460 \
  --max-model-len 143360 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.9 \
  --no-enable-prefix-caching \
  --async-scheduling \
  --enable-expert-parallel \
  --mamba-cache-mode align \
  --mamba-ssm-cache-dtype bfloat16 \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{"enable_cpu_binding":true,"enable_shared_expert_dp":true,"enable_fused_mc2":0,"enable_flashcomm1":true,"multistream_overlap_shared_expert":true,"ascend_compilation_config":{"fuse_norm_quant":false,"enable_npugraph_ex":true,"enable_static_kernel":true,"enable_super_kernel":false},"scheduler_config":{"recompute_scheduler_enable":true}}' \
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3,"enforce_eager":false}' \
  --profiler-config.profiler=torch \
  "--profiler-config.torch_profiler_dir=$RUN_DIR/profiling/d/raw" \
  --profiler-config.torch_profiler_with_stack=false \
  --profiler-config.ignore_frontend=true \
  --api-server-count 1 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnectorV2","kv_role":"kv_consumer","kv_port":"33480","kv_connector_extra_config":{"ascend_local_comm_res_path":"/workspace/configs/hixl_fullmesh","prefill":{"dp_size":2,"tp_size":2,"pp_size":1},"decode":{"dp_size":2,"tp_size":2,"pp_size":1}}}'