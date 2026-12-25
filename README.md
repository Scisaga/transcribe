# Scisaga Transcribe

基于 [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) 的自托管音视频转写服务。一个服务提供转写台、OpenAI 兼容的文件转写接口和 Streamable HTTP MCP 工具。模型在部署机器上运行。

![转写台与回听面板](img/console.png)

## 2.0 的主要变化

- **转写**　选择原文模式保留口头语，或使用精简模式减少重复。可自动识别语言，也可以指定中文、英语等 14 种语言。
- **对齐**　使用模型内置的时间戳和文稿对齐能力。支持按句、按词回听，导出 TXT、JSON、SRT 和 WebVTT。
- **长音频**　交给模型处理器原生切分和合并。去掉了旧的 180 秒切分、重叠区模糊去重和上文提示。单卡默认按每批最多 8 个片段处理。
- **接入**　内置可复制的 API 和 MCP 示例。浏览器支持多文件队列。批量 HTTP 接口按文件返回独立结果。

## 启动服务

默认部署面向 Linux x86-64、NVIDIA GPU、支持 CUDA 12.8 的驱动、NVIDIA Container Toolkit 和 Docker Compose v2。默认使用宿主机 GPU 0，服务端口为 12301。请仅在受信网络部署，普通 HTTP 上传接口没有内置鉴权。

```bash
git clone https://github.com/Scisaga/transcribe.git
cd transcribe
mkdir -p models
export TRANSCRIBE_IMAGE=ghcr.io/scisaga/transcribe:v2.0.0
docker compose pull transcribe
docker compose up -d --no-build transcribe
docker compose logs -f transcribe
```

如需从源码构建，在项目根目录执行以下命令。

```bash
unset TRANSCRIBE_IMAGE
docker compose up -d --build transcribe
```

首次运行会下载模型到 `./models`。镜像不含权重。默认固定模型版本 `e7a14c47621a0b2f905fe22e42f601ac0e218201`，包含独立的对齐词表。缓存完整后可设置 `HF_HUB_OFFLINE=1`。可在未跟踪的 `.env` 中设置 `HTTP_PROXY` 和 `NO_PROXY`。

打开 [健康检查](http://localhost:12301/health)，确认 `backend_ready` 和 `model_loaded` 都为 true。页面能打开时模型可能仍在加载。

| 入口 | 用途 |
| --- | --- |
| [转写台](http://localhost:12301/) | 上传、预听、转写、对齐和字幕导出 |
| [API 文档](http://localhost:12301/docs/api) | 参数、响应、curl 和 Python 示例 |
| [MCP 接入](http://localhost:12301/docs/mcp) | 连接检查、Claude Code 配置、SDK 示例 |
| [Swagger](http://localhost:12301/docs) / [ReDoc](http://localhost:12301/redoc) / [OpenAPI](http://localhost:12301/openapi.json) | 调试接口与生成客户端 |

## HTTP API

上传时使用 `multipart/form-data`。媒体由 FFmpeg 读取第一个音轨并转换为 16 kHz 单声道。仅在需要时间戳时指定粒度。

```bash
curl -fsS http://localhost:12301/v1/audio/transcriptions \
  -F 'file=@sample.wav' -F 'language=zh' \
  -F 'response_format=verbose_json' \
  -F 'timestamp_granularities[]=sentence' \
  -F 'timestamp_granularities[]=word'
```

| 方法和路径 | 输入与返回 |
| --- | --- |
| `POST /v1/audio/transcriptions` | `file` 必填。默认 JSON 含 `text` 和 `language`。也支持 text、verbose_json、srt 和 vtt |
| `POST /v1/audio/alignments` | `file` 和完整 `transcript` 必填。保持原稿文字，默认返回按句和词对齐的 verbose_json |
| `POST /v1/audio/transcriptions/batch` | 重复上传 `files`，共用转写选项。返回有序 `results`，逐项检查 `result` 或 `status` 和 `error` |
| `GET /health` | 就绪状态、模型、语言、队列和时间戳能力 |
| `POST /admin/reload` | 设置私有 `ADMIN_TOKEN` 后用 `X-Admin-Token` 和 JSON 对象 `{}` 在空闲时重载模型。未设置令牌时禁用 |

- `transcript_mode` 默认为 `verbatim`，可选 `clean`。对精确措辞有要求时请保留原文模式。
- `language` 省略或传 `auto` 时，由模型自动转写，语言标签由输出文字估计。短句或多语混说可能误判或返回 null。支持 ar、de、el、en、es、fr、it、ja、ko、nl、pl、pt、vi、zh。
- `prompt` 用于转写后的拼写校正。可传 `OpenAI,DeepMind` 或 `原词=>替换词`。上限为 128 项和 4096 字符。内置财经词表在 [prompts/finance_terms.txt](prompts/finance_terms.txt)。中文数字归一化可用 `NORMALIZE_ZH_NUMBERS=0` 关闭。
- `verbose_json` 中的时间单位为秒。`word` 对应原始识别词或子词，中文可能按字拆分。请求词级时间且显示文本变化时返回 `raw_text`。无法可靠匹配的句子可包含 null 时间，检查 `alignment_warnings`。对齐不完整时字幕导出返回 HTTP 422。
- 浏览器对可解码、时长不超过 10 分钟且大小不超过 24 MiB 的文件显示可拖动波形。长文件仍可使用播放器与时间戳。页面刷新后本地队列和结果会清空，请及时导出。

## MCP

工具名为 `transcribe_audio`，访问路径为 `/mcp` 或 `/mcp/`。客户端传 `audio_base64` 和可选文件名，不读取客户端路径。解码后默认上限为 32 MiB，较大的文件请使用 HTTP 上传。

MCP 按连接来源校验 `10.0.0.0/8` 和进程本机回环，保留 SDK 的 Host 和 Origin 校验。部署到内网时，在 `.env` 列出实际服务地址并重新创建容器。下例地址请替换为部署机器的地址。

```dotenv
MCP_ALLOWED_ORIGINS=http://10.1.2.3:12301
```

```bash
docker compose up -d
claude mcp add --transport http transcribe http://10.1.2.3:12301/mcp/
```

- 多个来源用逗号分隔，不含路径。此设置不会扩大客户端网段。应用不使用转发头判断对端 IP。
- Docker 桥接模式下，宿主机访问 localhost 可能显示为网关来源。优先用部署机器的 10.x 地址。兼容旧本机客户端时，可将 `MCP_LOOPBACK_GATEWAY` 配置为当前容器的单个可信网关 IP，默认留空。此例外仅接受本机回环 Host、服务端口和缺省或同源 Origin。经过同一网关代理的连接可能无法区分，请在受信环境使用。网络重建后需复核网关地址。
- 资源包括 `transcribe://health` 和 `transcribe://usage`。提供 `transcribe_audio_workflow` 与 `transcript_cleanup_workflow` 两个提示词。

## 升级与运维

1. 备份旧版部署设置和本地模型缓存。将 Git 远端更新到 `https://github.com/Scisaga/transcribe.git`。旧版代码保留在 `qwen3-asr-final` 标签。
2. 检查旧服务无运行中请求后停用旧容器，释放 GPU 和 12301 端口。新 Compose 服务名为 `transcribe`。按上方说明启动，使用新生成的管理令牌，勿复用旧示例中的值。
3. 原转写路径、默认 JSON、句级 `sentences`、`segment` 别名、MCP 工具名和旧的 `qwen3asr://` 资源可继续使用。2.0 只加载 Cohere 模型，不再加载 Qwen3-ASR 和独立对齐器。将上下文型 prompt 改为术语表，客户端可检查 `X-Transcribe-Prompt-Mode: glossary`。模型由服务端配置，兼容字段 `model` 和 `temperature` 不影响解码。
4. 用一份已知音频验证正文、时间戳和主要客户端。需要回滚时先停 2.0，再恢复旧容器及其原配置。无需删除模型缓存。

默认推理精度为 FP16，单卡同时处理一个转写请求。`MAX_BATCH` 控制同一文件的片段批量，显存偏紧时可调低。多卡部署时通过 Compose 配置可见 GPU，`AUTO_BACKEND_REPLICAS=1` 按可见设备创建工作进程。每个工作进程有独立模型。路由层有排队上限和超时，忙时可返回 HTTP 503，显存不足返回 507。

## 开发验证

Python 3.12 环境可单独运行不依赖 GPU 的接口、MCP、文本和调度测试。

```bash
python -m pip install -r requirements-api.txt
python -m unittest discover
docker compose config --quiet
```

直接运行推理服务还需安装 `requirements.txt`，设置可写的 `HF_HOME` 后启动 `python server.py`。CPU 调试可设置 `DEVICE_MAP=cpu DTYPE=float32`。代码许可见 [LICENSE](LICENSE)，模型说明见 [模型卡](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)。
