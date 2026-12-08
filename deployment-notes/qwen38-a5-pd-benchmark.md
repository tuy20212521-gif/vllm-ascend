# Qwen3.8 A5 P/D 压测操作

本文配合 [服务启动文档](qwen38-a5-pd-startup.md)，记录服务器现有
aisbench_auto_tools_prefix 的压测配置和可保存执行的 Bash 脚本。
2026-12-08 核对；整理文档不代表已执行压测。

## 测试目标

| 项目 | 设置 |
| --- | --- |
| 输入 / 输出 | 131072 / 1024 tokens，即 128K + 1K |
| 数据类型 | prefix_cache |
| 公共前缀比例 / 数量 | 0.9 / 1 |
| 统计方式 | stable_stage 稳态 |
| 正式测试并发 / 请求数 | 40 / 160 |
| 前缀预热 | 开启，DP=2 |
| 请求速率 | 0，工具约定为不限速，仍受并发上限控制 |
| 请求模式 | stream |
| 设备数 / seed | 8 / 1 |

预热阶段是额外请求，不包含在正式测试的 160 条中。
90% 是数据构造比例，实际 KV cache 命中率需以指标增量为准。

## 运行环境与配置

工具上游：[aisbench_auto_tools_prefix](https://github.com/rayn-zzz/aisbench_auto_tools_prefix)。
使用服务器已有副本，容器为 ty_test_r218；以下 YOUR_USER 是目录占位符，
使用前替换为实际目录。本文不包含服务器登录用户名、密码或 API 密钥。

在容器的工具目录核对 config.py：

```python
DATASET_PATH = "/workspace/datasets/prefix_dataset"
WORK_PATH = "/vllm-workspace/vllm-ascend/benchmark"
MODEL_NAME = "qwen38-flash-next-950-dt-pd"
MODEL_PATH = "/home/YOUR_USER/weights/Qwen3.8-Flash-Next-w4a8-mxfp"
HOST_IP = "192.168.45.35"
HOST_PORT = "8087"
URL = ""
API_KEY = ""
DEFAULT_PERFORMANCE_TEST = "stable_stage"
OUTPUT_DIR = "/workspace/aisbench-results"
POD_INFO = ["192.168.45.35:8088"]
```

URL 非空会覆盖 HOST_IP/HOST_PORT。POD_INFO 指向 P 侧 metrics，
需要确认它确实覆盖 P 的两个 DP 域。共享内存、模型可读性和服务健康参见启动文档。

## 压测脚本

将下列内容保存为容器内工具目录中的 run_prefix_128k_40c.sh。
脚本从环境变量 TOOL_DIR 读取工具目录；不配置则使用脚本所在目录。
同一工具目录会改写临时 API 和数据集配置，不要同时运行多组压测。

```bash
#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TOOL_DIR="${TOOL_DIR:-$SCRIPT_DIR}"
cd "$TOOL_DIR"
test -f aisbench_test.py
test -f config.py
command -v ais_bench >/dev/null
python3 -c 'import config; assert config.DEFAULT_PERFORMANCE_TEST == "stable_stage"'

RUN_TAG="$(date +%Y%m%d_%H%M%S)_128k_1k_prefix90_40c_160n"
RUN_DIR="/workspace/aisbench-results/manual/$RUN_TAG"
mkdir -p "$RUN_DIR"
cp config.py "$RUN_DIR/config.py"
python3 --version > "$RUN_DIR/python-version.txt" 2>&1

# 先发送短流式请求；HTTP 200 后仍可能在 SSE 中返回 error。
curl --noproxy '*' --fail --silent --show-error --no-buffer \
  --connect-timeout 3 --max-time 120 \
  http://192.168.45.35:8087/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model":"qwen38-flash-next-950-dt-pd",
    "messages":[{"role":"user","content":"你好，请简单介绍自己。"}],
    "max_tokens":32,"temperature":0,"stream":true
  }' \
  > "$RUN_DIR/smoke.sse"
if grep -Eq '"error"[[:space:]]*:' "$RUN_DIR/smoke.sse" ||
   ! grep -Fq 'data: [DONE]' "$RUN_DIR/smoke.sse"; then
  cat "$RUN_DIR/smoke.sse"
  echo "短请求未通过，停止压测。" >&2
  exit 1
fi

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
  --seed 1 \
  2>&1 | tee "$RUN_DIR/console.log"

if test -f aisbench_result.csv; then
  cp aisbench_result.csv "$RUN_DIR/"
fi
echo "本轮控制台记录：$RUN_DIR"
echo "请继续核对原始 ais_bench 结果、失败请求数和 P/D 日志。"
```

在宿主机执行，先替换目录占位符：

```bash
docker exec -it ty_test_r218 bash -lc \
  'cd /home/YOUR_USER/aisbench_auto_tools_prefix && bash run_prefix_128k_40c.sh'
```

如需后台执行：

```bash
docker exec -d ty_test_r218 bash -lc \
  'cd /home/YOUR_USER/aisbench_auto_tools_prefix &&
   bash run_prefix_128k_40c.sh > /workspace/aisbench-results-launch.log 2>&1'
```

两种方式选择一种，避免重复提交相同压测。

## 预热和稳态的实际含义

现有工具先运行公共前缀数据集，输出长度为 1；
DP=2 时预热并发设为 2，再切换到完整数据集执行 40 并发、160 条正式请求。
预热并发为 2 不保证请求一定均匀路由到两个 DP 域，需要核对实际 metrics。

stable_stage 通过 config.py 中 DEFAULT_PERFORMANCE_TEST 传给
ais_bench 的 summarizer。正式请求数为 160，稳态筛选后的统计样本数可能更少；
报告时同时保留全程和稳态统计口径，不要把 160 当作稳态有效样本数。

## 结果位置与验收

- 原始 ais_bench 运行结果位于 config.py 的 OUTPUT_DIR 下。
- 本脚本的控制台、配置快照及 CSV 副本位于
  /workspace/aisbench-results/manual/时间戳_128k_1k_prefix90_40c_160n。
- 工具目录还可能有 aisbench.log、aisbench_all.log 和 aisbench_result.csv；
  CSV 可能累计历史记录，核对时间戳以及预热、正式测试对应的行。
- 检查成功/失败请求数、实际输入输出长度、TTFT、TPOT、输出吞吐、
  E2E 延迟和缓存指标增量。保留原始单位及百分位口径。
- 99999、9999 是当前结果解析器的默认占位值，出现时不能作为有效性能结果。
- 外层退出码为零仍需核对原始结果：工具内部使用 shell 管道接 tee，
  仅凭 subprocess 的 check=True 不足以证明所有请求成功。
- 测试结束后确认 P/D/Proxy 仍健康，且日志无 EngineDead、OOM、
  KV 传输失败或 tokenizer 异常。

## 重复测试与已知限制

相同数据重复运行会再次利用已驻留缓存，甚至命中请求的独有后缀；
seed=1 不能证明两次测试缓存初态相同。当前工具还维护语料挑选状态，
seed 也不一定单独决定全部文本。对比性能时记录初始缓存和语料状态，
需要清缓存或重启时单独安排，本文脚本不自动操作服务。

P 开启 VLLM_USE_FASTOKENS=1 后曾出现
AttributeError: 'tokenizers.Tokenizer' object has no attribute '_fast'。
尚未确认修复，必须先通过脚本中的短流式请求。
如仍报错，本轮压测无有效结果，不能拿错误响应的耗时比较性能。

2026-12-08 检查发现宿主机根分区使用率 100%，仅剩约 1.5 GiB；
/workspace 映射在 /home，但容器可写层或其他系统日志仍可能占用根分区，
正式测试前需重新确认磁盘空间。
