# Qwen3.8-Flash-Next W4A8 MXFP：A5 单机 P/D 分离启动记录

整理日期：2026-12-08。目标服务器：`192.168.45.35`；现有容器：`ty_test_r218`。

本文基于该服务器实际的 `scripts/start_p.sh`、`scripts/start_d.sh` 和 `scripts/start_proxy.sh` 整理。
按使用要求，下面 P 脚本显式开启 FastTokens；D 显式关闭。
本文整理和上传不代表已经修改服务器脚本或启动服务。

服务器用户名已替换为 YOUR_USER。使用前请将文中所有 YOUR_USER 替换为实际目录所属用户名；IP、端口及其余配置保留本次部署值。本文不包含 SSH 登录密码。

## 验证状态与 FastTokens 已知问题

HIXL 显式资源配置已在本机通过 P/D 流式短请求验证，两个 DP 域均参与过请求。
该成功验证使用的是 P FastTokens 关闭的配置。

当前容器曾在启用 `VLLM_USE_FASTOKENS=1`、FastTokens 0.3.5 后，首个短请求触发：

```text
AttributeError: 'tokenizers.Tokenizer' object has no attribute '_fast'
```

异常位置在 P 的流式反分词路径，随后 P API 服务退出。
虽然 0.3.5 满足当时安装的 vLLM 代码声明的最低版本要求，实际流式兼容性仍未通过。
因此，下面的 FastTokens 开启版用于保留目标配置，不能当作当前环境已验证可用的配方。
使用前需解决兼容性并验证 token ID 一致性和真实流式请求。
如需恢复已验证的非 FastTokens 路径，将 P 中这一行改为 `unset VLLM_USE_FASTOKENS`。
不要用随意添加 `_fast` 属性的方式绕过异常。

## 运行环境与目录

本机容器镜像记录：

```text
swr.cn-north-12.myhuaweicloud.com/atlas_inference/vllm-ascend:nightly-ci-releases-v0.34.0-a5-openeuler-cann9.3.0_20261128161700-20261202-r218
```

镜像标签不替代容器内实际源码和依赖版本检查。下列命令在宿主机执行：

```bash
docker inspect -f '{{.Config.Image}}' ty_test_r218
docker inspect -f '{{.HostConfig.ShmSize}}' ty_test_r218
docker exec ty_test_r218 df -h /dev/shm
docker exec ty_test_r218 python3 -m pip show fastokens transformers tokenizers
```

当前部署使用 `--shm-size=256g`。P/D 同容器的 PLE 共享表曾实际占用约 191 GiB；
16 GiB 的 `/dev/shm` 会导致约 47.68 GiB 的单块主机内存注册失败。
不要只看宿主机空闲内存判断容器共享内存是否充足。

| 内容 | 宿主机路径 | 容器路径 |
| --- | --- | --- |
| 项目目录 | `/home/YOUR_USER/work/Qwen3.8-Flash-Next-w4a8-mxfp/profiling-1p1d` | `/workspace` |
| 模型目录 | `/home/YOUR_USER/weights/Qwen3.8-Flash-Next-w4a8-mxfp` | 同宿主机路径 |
| 启动脚本 | 项目下 `scripts/` | `/workspace/scripts/` |
| HIXL 端点配置 | 项目下 `configs/hixl_fullmesh/` | `/workspace/configs/hixl_fullmesh/` |

脚本沿用当前环境的 Python 和包搜索路径，没有引入 `union-a5/python`，也没有额外加载
`gbsa_union_transformer`。环境已有的自定义算子设置由其原始环境初始化机制处理。

## 设备、并行和端口

| 配置 | P | D |
| --- | --- | --- |
| 可见物理 NPU | 0、1、2、3 | 4、5、6、7 |
| 并行 | TP2 / DP2 / EP 开启，PP 默认 1 | TP2 / DP2 / EP 开启，PP 默认 1 |
| HTTP 端口 | 8088 | 8092 |
| DP RPC 端口 | 13388 | 13389 |
| KV 配置端口 | 30000 | 30100 |
| HCCL 基础端口 | 62000 | 63000 |
| HCCL NPU socket 范围 | 61400–61499 | 61500–61599 |
| 最大长度 / 序列数 / 批次 token | 143360 / 64 / 4096 | 143360 / 64 / 4096 |
| 前缀缓存 | 开启 | 开启 |
| 图模式 | `NONE` | `FULL_DECODE_ONLY` |
| static kernel / super kernel | false / false | false / false |
| MTP | `qwen3_5_mtp`，3 tokens | 同左，`enforce_eager=false` |
| FastTokens | 开启，兼容性问题见上文 | 关闭 |

代理监听 `192.168.45.35:8087`。模型名为 `qwen38-flash-next-950-dt-pd`。
显式设置 `--generation-config auto`，会读取模型目录的生成配置；具体请求参数仍需按实际接口核对。

## HIXL 显式资源配置：启动前必须具备

目录中必须存在本机对应的八个文件：

```text
/workspace/configs/hixl_fullmesh/ub_endpoint_npu_0.json
...
/workspace/configs/hixl_fullmesh/ub_endpoint_npu_7.json
```

当前这台八卡单机配置中，每个文件包含七个 `ub_ctp` endpoint。
每条连接的 `comm_id` / `dst_eid` 必须与对端反向配对。
这些文件依据本机 `/etc/hccl_rootinfo.json` 和其中 `topo_file_path` 指向的拓扑生成，
不应直接复制其他服务器的 EID，也不应复用本机 `/etc/hixlep` 中已发现与运行时 EID 不符的旧文件。

下面两份模型脚本通过真实支持的配置入口加载它们：

```json
"kv_connector_extra_config": {
  "ascend_local_comm_res_path": "/workspace/configs/hixl_fullmesh",
  "prefill": {"dp_size": 2, "tp_size": 2},
  "decode": {"dp_size": 2, "tp_size": 2}
}
```

当时安装的 `setup_ascend_local_comm_res()` 会在 worker 绑定设备后，
将其可见逻辑编号映射回物理 NPU 编号，再读取 `ub_endpoint_npu_<物理编号>.json`，
并设置该 worker 的 `ASCEND_LOCAL_COMM_RES`。
因此 P/D 仍可分别只看见四张卡，同时为通信提供跨组所需的完整端点。

`PEER2PEER` 是链路选择优先级，不能替代资源描述。
仅设置 `HIXL_FULLMESH_CONFIG_DIR` 未确认会被当前版本消费，本文不使用该赋值作为配置入口。

宿主机检查已有文件：

```bash
docker exec ty_test_r218 bash -c \
  'ls -l /workspace/configs/hixl_fullmesh/ub_endpoint_npu_*.json'
```

若迁移到其他机器，需重新按目标机器拓扑准备资源文件并验证实际链路。
本记录不把静态 JSON 配对通过等同于物理端口或 KV 传输通过。

## P 脚本：`/workspace/scripts/start_p.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail

set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u

cd /workspace

MODEL_PATH="/home/YOUR_USER/weights/Qwen3.8-Flash-Next-w4a8-mxfp"
local_ip="192.168.45.35"
nic_name="enp34s0f1"

PROFILE_DIR="/workspace/profiling/p/p_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${PROFILE_DIR}"

unset CPLUS_INCLUDE_PATH CPATH C_INCLUDE_PATH
unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY
unset all_proxy ALL_PROXY

# Prefer peer-to-peer links and explicitly select per-device FullMesh endpoints.
unset HIXL_FULLMESH_CONFIG_DIR MC_ASCEND_LOCAL_COMM_RES ASCEND_LOCAL_COMM_RES
unset MC_ASCEND_GLOBAL_RESOURCE_CONFIG
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.link_priority":"PEER2PEER"}'
export MC_TRANSFER_TIMEOUT=120

export VLLM_USE_FASTOKENS=1
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export ACL_OP_INIT_MODE=1
export PYTHONHASHSEED=0

export VLLM_HOST_IP="${local_ip}"
export HCCL_IF_IP="${local_ip}"
export GLOO_SOCKET_IFNAME="${nic_name}"
export TP_SOCKET_IFNAME="${nic_name}"
export HCCL_SOCKET_IFNAME="${nic_name}"

# 超时配置
export VLLM_RPC_TIMEOUT=3600000
export HCCL_EXEC_TIMEOUT=204
export HCCL_CONNECT_TIMEOUT=1200
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export VLLM_ENGINE_READY_TIMEOUT_S=4800

export VLLM_ASCEND_ENABLE_MLAPO=1
export VLLM_USE_V1=1
export VLLM_USE_MODELSCOPE=True
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export VLLM_USE_V2_MODEL_RUNNER=1

export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TASK_QUEUE_ENABLE=1

export HCCL_BUFFSIZE=8192
export HCCL_OP_EXPANSION_MODE=AIV
export ASCEND_BUFFER_POOL=0:0
export HCCL_IF_BASE_PORT=62000
export HCCL_NPU_SOCKET_PORT_RANGE=61400-61499

export no_proxy="localhost,127.0.0.1,${local_ip}"
export NO_PROXY="${no_proxy}"

export LD_LIBRARY_PATH="$(python -c \
  'import mooncake; print(next(iter(mooncake.__path__)))'):${LD_LIBRARY_PATH:-}"

exec vllm serve "${MODEL_PATH}" \
  --api-server-count 1 \
  --host 0.0.0.0 \
  --port 8088 \
  --served-model-name qwen38-flash-next-950-dt-pd \
  --generation-config auto \
  --trust-remote-code \
  --quantization ascend \
  --tensor-parallel-size 2 \
  --data-parallel-size 2 \
  --data-parallel-address "${local_ip}" \
  --data-parallel-rpc-port 13388 \
  --max-model-len 143360 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.90 \
  --profiler-config "{
    \"profiler\":\"torch\",
    \"torch_profiler_dir\":\"${PROFILE_DIR}\",
    \"torch_profiler_with_memory\":true,
    \"torch_profiler_with_stack\":false
  }" \
  --engram-config '{
    "cpu_offload":true,
    "dp_shared_memory":true
  }' \
  --enable-prefix-caching \
  --mamba-cache-mode align \
  --mamba-ssm-cache-dtype bfloat16 \
  --async-scheduling \
  --enable-expert-parallel \
  --compilation-config '{
    "cudagraph_mode":"NONE"
  }' \
  --additional-config '{
    "enable_cpu_binding":true,
    "enable_shared_expert_dp":true,
    "enable_fused_mc2":0,
    "enable_flashcomm1":true,
    "multistream_overlap_shared_expert":true,
    "ascend_compilation_config":{
      "fuse_norm_quant":false,
      "enable_npugraph_ex":true,
      "enable_static_kernel":false,
      "enable_super_kernel":false
    }
  }' \
  --speculative-config '{
    "method":"qwen3_5_mtp",
    "num_speculative_tokens":3
  }' \
  --kv-transfer-config '{
    "kv_connector":"MooncakeConnectorV2",
    "kv_role":"kv_producer",
    "kv_port":30000,
    "kv_connector_extra_config":{
      "ascend_local_comm_res_path":"/workspace/configs/hixl_fullmesh",
      "prefill":{"dp_size":2,"tp_size":2},
      "decode":{"dp_size":2,"tp_size":2}
    }
  }'
```

## D 脚本：`/workspace/scripts/start_d.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail

set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u

cd /workspace

MODEL_PATH="/home/YOUR_USER/weights/Qwen3.8-Flash-Next-w4a8-mxfp"
local_ip="192.168.45.35"
nic_name="enp34s0f1"

PROFILE_DIR="/workspace/profiling/d/d_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${PROFILE_DIR}"

unset CPLUS_INCLUDE_PATH CPATH C_INCLUDE_PATH
unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY
unset all_proxy ALL_PROXY

# Prefer peer-to-peer links and explicitly select per-device FullMesh endpoints.
unset HIXL_FULLMESH_CONFIG_DIR MC_ASCEND_LOCAL_COMM_RES ASCEND_LOCAL_COMM_RES
unset MC_ASCEND_GLOBAL_RESOURCE_CONFIG
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.link_priority":"PEER2PEER"}'
export MC_TRANSFER_TIMEOUT=120

unset VLLM_USE_FASTOKENS
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export ACL_OP_INIT_MODE=1
export PYTHONHASHSEED=0

export VLLM_HOST_IP="${local_ip}"
export HCCL_IF_IP="${local_ip}"
export GLOO_SOCKET_IFNAME="${nic_name}"
export TP_SOCKET_IFNAME="${nic_name}"
export HCCL_SOCKET_IFNAME="${nic_name}"

# 超时配置
export VLLM_RPC_TIMEOUT=3600000
export HCCL_CONNECT_TIMEOUT=1200
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export HCCL_EXEC_TIMEOUT=204
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000

export VLLM_ASCEND_ENABLE_MLAPO=1
export VLLM_USE_V1=1
export VLLM_USE_MODELSCOPE=True
export VLLM_USE_V2_MODEL_RUNNER=1

export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7

export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TASK_QUEUE_ENABLE=1

export HCCL_BUFFSIZE=8192
export HCCL_OP_EXPANSION_MODE=AIV
export ASCEND_BUFFER_POOL=0:0
export HCCL_IF_BASE_PORT=63000
export HCCL_NPU_SOCKET_PORT_RANGE=61500-61599

export no_proxy="localhost,127.0.0.1,${local_ip}"
export NO_PROXY="${no_proxy}"

export LD_LIBRARY_PATH="$(python -c \
  'import mooncake; print(next(iter(mooncake.__path__)))'):${LD_LIBRARY_PATH:-}"

exec vllm serve "${MODEL_PATH}" \
  --api-server-count 1 \
  --host 0.0.0.0 \
  --port 8092 \
  --served-model-name qwen38-flash-next-950-dt-pd \
  --generation-config auto \
  --trust-remote-code \
  --quantization ascend \
  --tensor-parallel-size 2 \
  --data-parallel-size 2 \
  --data-parallel-address "${local_ip}" \
  --data-parallel-rpc-port 13389 \
  --max-model-len 143360 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.90 \
  --profiler-config "{
    \"profiler\":\"torch\",
    \"torch_profiler_dir\":\"${PROFILE_DIR}\",
    \"torch_profiler_with_memory\":true,
    \"torch_profiler_with_stack\":false
  }" \
  --engram-config '{
    "cpu_offload":true,
    "dp_shared_memory":true
  }' \
  --enable-prefix-caching \
  --mamba-cache-mode align \
  --mamba-ssm-cache-dtype bfloat16 \
  --async-scheduling \
  --enable-expert-parallel \
  --compilation-config '{
    "cudagraph_mode":"FULL_DECODE_ONLY"
  }' \
  --additional-config '{
    "enable_cpu_binding":true,
    "enable_shared_expert_dp":true,
    "enable_fused_mc2":0,
    "enable_flashcomm1":true,
    "multistream_overlap_shared_expert":true,
    "ascend_compilation_config":{
      "fuse_norm_quant":false,
      "enable_npugraph_ex":true,
      "enable_static_kernel":false,
      "enable_super_kernel":false
    },
    "scheduler_config":{
      "recompute_scheduler_enable":true
    }
  }' \
  --speculative-config '{
    "method":"qwen3_5_mtp",
    "num_speculative_tokens":3,
    "enforce_eager":false
  }' \
  --kv-transfer-config '{
    "kv_connector":"MooncakeConnectorV2",
    "kv_role":"kv_consumer",
    "kv_port":30100,
    "kv_connector_extra_config":{
      "ascend_local_comm_res_path":"/workspace/configs/hixl_fullmesh",
      "prefill":{"dp_size":2,"tp_size":2},
      "decode":{"dp_size":2,"tp_size":2}
    }
  }'
```

## Proxy 脚本：`/workspace/scripts/start_proxy.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail

local_ip="192.168.45.35"

unset ftp_proxy FTP_PROXY https_proxy HTTPS_PROXY http_proxy HTTP_PROXY

export no_proxy="localhost,127.0.0.1,${local_ip}"
export NO_PROXY="${no_proxy}"

cd /vllm-workspace/vllm-ascend

exec python \
  examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
  --host "${local_ip}" \
  --port 8087 \
  --prefiller-hosts "${local_ip}" \
  --prefiller-ports 8088 \
  --decoder-hosts "${local_ip}" \
  --decoder-ports 8092
```

## 启动步骤

先将上面三个代码块分别保存为对应脚本。操作前备份已有文件。
P 开启 FastTokens 的版本需先通过兼容性检查，不能只凭健康接口返回 200 判断可用。

以下命令均在宿主机执行。先检查服务是否已经存在，避免重复加载模型：

```bash
ss -lntp | grep -E ':(8087|8088|8092|13388|13389)\b' || true
docker exec ty_test_r218 bash -c \
  'ps -eo pid,ppid,stat,lstart,args | grep -E "vllm serve|EngineCore|Worker|load_balance_proxy" | grep -v grep'
docker exec ty_test_r218 bash -n /workspace/scripts/start_p.sh
docker exec ty_test_r218 bash -n /workspace/scripts/start_d.sh
docker exec ty_test_r218 bash -n /workspace/scripts/start_proxy.sh
```

`<defunct>` 表示僵尸进程，不代表仍在计算。检查当前有无有效服务和压测任务后再启动。
存在有效服务时不要再次执行相同启动命令。

每次启动使用独立日志目录。以下三条启动命令共享同一终端中的 `RUN_TAG`：

```bash
RUN_TAG=$(date +%Y%m%d_%H%M%S)
docker exec ty_test_r218 mkdir -p "/workspace/logs/$RUN_TAG"

docker exec -d ty_test_r218 bash -c \
  "exec bash /workspace/scripts/start_p.sh > /workspace/logs/$RUN_TAG/p.log 2>&1"

docker exec -d ty_test_r218 bash -c \
  "exec bash /workspace/scripts/start_d.sh > /workspace/logs/$RUN_TAG/d.log 2>&1"
```

观察日志，等待权重加载、编译和预热完成：

```bash
docker exec ty_test_r218 tail -n 40 "/workspace/logs/$RUN_TAG/p.log"
docker exec ty_test_r218 tail -n 40 "/workspace/logs/$RUN_TAG/d.log"

docker exec ty_test_r218 curl --noproxy '*' -fsS \
  --connect-timeout 3 --max-time 10 http://127.0.0.1:8088/health
docker exec ty_test_r218 curl --noproxy '*' -fsS \
  --connect-timeout 3 --max-time 10 http://127.0.0.1:8092/health
```

只有 P/D 均就绪，且 8087 没有现存代理监听时，再启动代理：

```bash
docker exec -d ty_test_r218 bash -c \
  "exec bash /workspace/scripts/start_proxy.sh > /workspace/logs/$RUN_TAG/proxy.log 2>&1"
```

`docker exec -d` 返回成功只表示命令已提交，不代表模型服务启动成功。

## 完整链路验证

在宿主机或可访问服务的环境执行：

```bash
curl --noproxy '*' -N --connect-timeout 3 --max-time 120 \
  http://192.168.45.35:8087/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model":"qwen38-flash-next-950-dt-pd",
    "messages":[{"role":"user","content":"你好，请简单介绍自己。"}],
    "max_tokens":64,
    "temperature":0,
    "stream":true
  }'
```

通过条件：返回实际生成内容、正常结束，流中不含 `error`；P/D 日志没有新增致命异常，
并有 KV 传输成功证据。HTTP 200、第一条空 delta 或单独出现 `[DONE]` 都不足以证明成功。

检查资源配置是否真正被消费：

```bash
docker exec ty_test_r218 bash -c \
  "grep 'Set LocalCommRes to:' /workspace/logs/$RUN_TAG/p.log"
docker exec ty_test_r218 bash -c \
  "grep 'Set LocalCommRes to:' /workspace/logs/$RUN_TAG/d.log"
```

当前环境期望 P/D 各四个 worker 的日志均包含七条 endpoint，而非自动枚举时的三条。

## 128K + 1K 前缀缓存压测命令

仅在完整短请求通过后运行。容器内工具路径：
`/home/YOUR_USER/aisbench_auto_tools_prefix`。
先检查 `config.py`：

```python
HOST_IP = "192.168.45.35"
HOST_PORT = "8087"
MODEL_NAME = "qwen38-flash-next-950-dt-pd"
MODEL_PATH = "/home/YOUR_USER/weights/Qwen3.8-Flash-Next-w4a8-mxfp"
DEFAULT_PERFORMANCE_TEST = "stable_stage"
POD_INFO = ["192.168.45.35:8088"]
```

`DATASET_PATH`、`OUTPUT_DIR` 使用独立、可写的目录；`WORK_PATH` 对应本机 ais_bench benchmark 根目录。
在容器内工具目录执行：

```bash
python3 aisbench_test.py \
  --input_len 131072 \
  --output_len 1024 \
  --dataset_type prefix_cache \
  --repeat_rate 0.9 \
  --prefix_num 1 \
  --prefix_test \
  --dp 2 \
  --data_num 160 \
  --concurrency 40 \
  --request_rate 0 \
  --test_type stream \
  --npu_num 8 \
  --seed 1
```

这里 `--prefix_test` 先运行前缀预热，`--dp 2` 让工具生成相应预热请求；
仍需从 P 两个 DP 域的 metrics 确认覆盖情况。当前工具把 `request_rate=0` 作为不限速发送，
并发上限为 40。稳态统计由 `stable_stage` 配置选择，不是额外的 `--stable` 参数。

记录初始缓存状态和 seed；相同数据多次重放可能复用独有后缀，不能仅凭 `repeat_rate=0.9`
假定每次实测命中率恰好为 90%。当前工具还会维护语料挑选记录，seed 不一定独自决定全部文本。
本文件中的压测命令是操作步骤，不表示 FastTokens 开启版已完成该项测试。

## 故障定位速查

| 现象 | 优先检查 |
| --- | --- |
| 8087 连接失败 | 代理进程、监听地址和端口 |
| 200 后流中返回 500 | P/D 请求日志和 KV 传输日志，不能仅凭 HTTP 状态判断 |
| `MatchEndpoints failed` | 本机显式 endpoint 是否加载、EID 双向配对及必要物理链路 |
| `aclrtHostRegisterV2 rc=107000` | 本机曾因 `/dev/shm` 16 GiB 不足而失败；结合底层日志判断 |
| tokenizer 没有 `_fast` | FastTokens 与流式反分词兼容性；当前已知问题尚未修复 |
| 压测结果为 `99999` / `9999` | 可能是无效数据占位；检查失败数、退出码和原始结果 |
| 命中计数 `0/0` | 没有有效查询或指标采集失败，不能视为测得命中率 0% |

需要停止服务时，先按容器、模型、端口参数和启动时间确认主进程及其子进程归属，
再对准确目标发送停止信号并复查残留；不要使用 `pkill -f vllm` 或 `killall`。
只读检查或整理本文不会自动停止、启动或恢复任何服务。

