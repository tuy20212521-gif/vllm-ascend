# 90 服务器 P/D 脚本快照

快照日期：2026-12-09。源服务器：192.168.45.90；容器：`ty_test_r228`。
源目录为项目的 `profiling-1p1d/scripts`，容器中对应 `/workspace/scripts`。

本目录保存从服务器读取的原始脚本，不将其描述为已验证的成功配方。
历史基线见 [35 服务器启动记录](../qwen38-a5-pd-startup.md)；
本次上传保留该文档，不覆盖历史记录。

## 文件和依赖

- [start_p_v2.sh](scripts/start_p_v2.sh)：P 服务，NPU 0–3，HTTP 18347。
- [start_d_v2.sh](scripts/start_d_v2.sh)：D 服务，NPU 4–7，HTTP 18348。
- [start_proxy.sh](scripts/start_proxy.sh)：代理 8087，后端 18347/18348。

在现有容器中运行。模型路径为
`/home/weights/Qwen3.8-Flash-Next-w4a8-mxfp`，运行目录为
`/workspace/runs/pd-v2`，Python 为 `/usr/local/python3.12.13`。
容器镜像记录为
`swr.cn-north-12.myhuaweicloud.com/atlas_inference/vllm-ascend:nightly-ci-main-a5-openeuler-cann9.3.0_20261203200000-20261205-r228`。
镜像标签不能替代实际安装版本核验。

两个服务都需要现存的
`/workspace/configs/hixl_fullmesh/ub_endpoint_npu_0.json` 至
`ub_endpoint_npu_7.json`。
资源描述必须依据目标机器实时 EID 和拓扑准备，不能照抄其他服务器。
本次只上传服务脚本，不包含现场端点 JSON、登录凭据或原始运行日志。
下载本目录本身不能替代端点配置准备。

## 与 GitHub 现有 35 版本的差异

比较基线为提交 `5fa07887c8be5fe6c63053a2611f70f216fcaf02` 中
`qwen38-a5-pd-startup.md` 内嵌的 P、D 和代理脚本。

| 项目 | 35 文档版本 | 本目录 90 快照 |
| --- | --- | --- |
| IP / 容器 | 192.168.45.35 / ty_test_r218 | 192.168.45.90 / ty_test_r228 |
| P / D HTTP | 8088 / 8092 | 18347 / 18348 |
| 代理 | 8087，后端 8088/8092 | 8087，后端 18347/18348 |
| P / D DP RPC | 13388 / 13389 | 19345 / 19346 |
| P / D KV 配置端口 | 30000 / 30100，JSON 数值 | 33470 / 33480，JSON 字符串 |
| master 地址和端口 | 未显式指定 | 本机 IP；P 29450、D 29460 |
| 服务模型名 | qwen38-flash-next-950-dt-pd | qwen38-a5-pipeline |
| 模型路径 | /home/YOUR_USER/weights/… | /home/weights/… |
| D prefix cache | 开启 | 关闭 |
| D static kernel | false | true |
| P static kernel | false | false，保持相同 |
| P / D FastTokens | P 开启、D unset | 相同；35 文档另有历史兼容性限制 |
| HIXL 策略与资源 | PEER2PEER；逐卡资源目录 | 相同策略与目录，端点须按 90 核验 |
| HCCL 连接超时 | 1200 秒 | 120 秒 |
| P / D 引擎就绪超时 | 4800 / 3600 秒 | 2400 / 4800 秒 |
| 环境初始化 | Ascend toolkit；沿用环境 Python | 加载 CANN IR、ATB、自定义算子；固定 Python 路径 |
| 额外环境开关 | MLAPO、V1、ModelScope | 移除这三项；加入开发模式、离线缓存设置 |
| profiling | 显式开启内存采集；前端未忽略 | 未显式开启内存采集；ignore_frontend=true |
| 日志和缓存 | profiling 按时间分目录 | runs/pd-v2 下集中管理，服务日志带时间戳 |
| Shell 严格模式 | set -euo pipefail | set -eo pipefail |

共同保持：TP2、DP2、EP 开启、PP1；最大长度 143360、最大序列数 64、
batch token 上限 4096、显存利用率 0.9；MTP 3 token、异步调度、
Engram CPU offload、FlashComm1 和共享专家重叠。
P 图模式均为 NONE，D 图模式均为 FULL_DECODE_ONLY。
90 显式写 PP1 和 KV 元数据 pp_size=1；35 依赖默认 PP1，不能据此认为并行度增加。

最可能改变性能口径的是 D prefix cache、D static kernel、算子/库加载环境，
以及 profiling 采集期间的开销。地址和端口变化主要影响部署连接。
本记录没有针对上述差异做受控性能 A/B，不承诺性能提升。

## 与 90 上次成功短请求配置的差异

在本聊天操作记录中，加入 PEER2PEER 和逐卡端点后、
开启 static kernel 前，P/D 曾通过两条小请求：
流式和非流式均产生 32 个输出 token，D 两个 DP 域各记录 32 个生成 token。
这只覆盖短请求链路，不是完整性能或精度验收。

此后对 D 的服务参数仅将 `enable_static_kernel` 从 false 改为 true；
P 脚本未因该操作修改，其他 D 模型参数保持原值。
旧 D 脚本备份为
`start_d_v2.sh.bak.before_static_20261209_031953`。

开启后最近一次启动未成功就绪：主模型完成 38 个图捕获，
MTP prefill 日志到 35/38 时引擎初始化异常退出。
原 P 服务也在同一时间窗口退出。
未发现 OOM 证据；同期内核有 UDMA 控制队列超时，但因果关系未确认。
不能据此认定 static kernel 不兼容，也不能将当前 true 配置标为成功配方。
该状态是本聊天最近一次启动记录，不是本次上传时的新服务健康检查。

## 本次上传验证

三份快照执行 `bash -n` 通过。
上传不启动、停止或修改服务器服务。
已尝试运行仓库的 `bash format.sh ci`，但当前本地环境缺少 pre-commit，
该完整检查未能执行；未将其标为通过。
不把语法检查等同于模型启动或性能验证。
