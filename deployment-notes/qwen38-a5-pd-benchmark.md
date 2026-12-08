# Qwen3.8 A5 P/D 压测

配合 [服务启动文档](qwen38-a5-pd-startup.md) 使用。
在 ty_test_r218 容器内执行；YOUR_USER 替换为实际目录用户名。
公开文档不包含实际登录用户名、密码或 API 密钥。

## 配置

压测前核对工具目录中的 config.py：

```python
HOST_IP = "192.168.45.35"
HOST_PORT = "8087"
MODEL_NAME = "qwen38-flash-next-950-dt-pd"
MODEL_PATH = "/home/YOUR_USER/weights/Qwen3.8-Flash-Next-w4a8-mxfp"
URL = ""
API_KEY = ""
DATASET_PATH = "/workspace/datasets/prefix_dataset"
WORK_PATH = "/vllm-workspace/vllm-ascend/benchmark"
OUTPUT_DIR = "/workspace/aisbench-results"
DEFAULT_PERFORMANCE_TEST = "stable_stage"
POD_INFO = ["192.168.45.35:8088"]
```

## 128K + 1K、90% 单前缀、稳态、40 并发、160 请求

先进入工具目录并创建日志目录，再直接执行：

```bash
cd /home/YOUR_USER/aisbench_auto_tools_prefix
mkdir -p /workspace/aisbench-results/logs

python -u /home/YOUR_USER/aisbench_auto_tools_prefix/aisbench_test.py \
  --input_len 131072 \
  --output_len 1024 \
  --data_num 160 \
  --concurrency 40 \
  --request_rate 0 \
  --test_type stream \
  --dataset_type prefix_cache \
  --repeat_rate 0.9 \
  --prefix_num 1 \
  --prefix_test \
  --dp 2 \
  --seed 1 \
  --npu_num 8 \
  2>&1 | tee "/workspace/aisbench-results/logs/c40_n160_128k_1k_90prefix.log"
```

- 稳态由 config.py 的 stable_stage 设置控制。
- prefix_test 先预热，再运行 160 条正式请求；预热请求额外计算。
- repeat_rate=0.9 表示数据公共前缀比例，实际命中率以 metrics 为准。
- seed 保持此前场景的 1；重复测试可能复用已有缓存。
- 同名日志会被 tee 覆盖；需要保留历史结果时更换日志文件名。
- 原始结果位于 OUTPUT_DIR；检查失败请求数及实际输入输出长度，
  不要将 CSV 中的 99999、9999 占位值当作有效结果。
- 同一工具目录不要同时运行多组压测，工具会改写临时配置。
