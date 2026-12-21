# 第三方组件、作者与许可证

本仓库**只包含我们自己写的文档、脚本与配置**，不包含任何模型权重、不包含第三方源码副本。
下表列出所有被引用/依赖的第三方项目、版本与许可证。使用前请以各上游仓库的 LICENSE 为准。

## 引擎与运行时

| 组件 | 作者 / 仓库 | 我们使用的版本 | 许可证 | 用途 |
|---|---|---|---|---|
| **Scream-P100** | Megla123 — https://github.com/Megla123/Scream-P100 | commit `3ff6e30`（2026-12-12） | **MIT**（Niko1221 / Strata contributors + Megla123，见其 `LICENSE` / `NOTICE.md`） | P100 上的 `strata-split-2` 引擎（MODEL=q35）与 q4e 引擎、`run.sh`/`build.sh`/`setup.sh` |
| **Strata** | Niko1221 — https://github.com/Niko1221/Strata | `serve/server.py` v0.2.9；`build-vision` 来自 0.2.25 | **MIT** | OpenAI 兼容 server、vision 编码器 `strata-vision` |
| **sFNX** | John Fink — https://github.com/johnfink8/sfnx | Strata 内置（commit `f9ba1e9`） | **MIT** | 多卡切分引擎的最早实现（`engine/` 的来源） |
| **llama.cpp / ggml** | ggml-org — https://github.com/ggml-org/llama.cpp | `3cf03257f219afbe7334045ff7c6a06ac68c627d`（`build.sh` 固定） | **MIT** | GGUF 格式、`ggml-cuda` 头文件、`gguf-py` 工具链 |
| **CUDA Toolkit** | NVIDIA | 12.9 | NVIDIA CUDA EULA | 编译 sm_60 内核 |

## 模型权重（本仓库不发行，仅说明来源）

| 权重 | 作者 / 仓库 | 我们使用的文件 | 许可证 |
|---|---|---|---|
| Qwen4-35B-A3B 基座 | Alibaba Qwen — https://huggingface.co/Qwen | — | 以 Qwen4 仓库 LICENSE 为准 |
| UD-IQ4_XS（对齐版） | Unsloth — https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF | `Qwen4-35B-A3B-UD-IQ4_XS-00001/00002-of-00002.gguf` | 随上游（见其 HF 仓库） |
| **Heretic（无审查）** | synthetic0x — https://huggingface.co/synthetic0x/Qwen4-35B-A3B-Heretic-GGUF | `Qwen4-35B-A3B-Heretic-IQ4_XS.gguf`、`mtp-Qwen4-35B-A3B-Heretic-Q8_0.gguf`、`mmproj-Qwen4-35B-A3B-Heretic-BF16.gguf` | 随上游（见其 HF 仓库） |
| UD-Q4_K_XL（q4e 用） | Unsloth | `Qwen4-35B-A3B-UD-Q4_K_XL-00001/00002-of-00002.gguf` | 随上游 |
| 无审查 UD-Q4_K_XL（q4e 可选） | SC117 — https://huggingface.co/SC117 | `--quant abliterated` 指向的权重 | 随上游 |

## 服务与客户端（docs/08 中描述，非本仓库代码）

| 组件 | 作者 / 仓库 | 许可证 | 用途 |
|---|---|---|---|
| **DeepSeek Harness (DSH)** | DeepSeek — https://github.com/deepseek-ai | 见上游 | 服务端 Web 聊天界面 |
| **Hermes Agent** | NousResearch — https://github.com/NousResearch/hermes-agent | MIT | 另一套 Agent 服务端 |
| **OpenCode** | Anomaly — https://github.com/anomalyco/opencode | MIT | 编码 Agent（本机试验后弃用，见 docs/08） |
| **lan-gateway** | 本项目自写（标准库 Python） | MIT | 本仓库 `docs/08` 描述，代码不在本仓库 |

## 本仓库的许可

- 文档与脚本：**MITNC-1.0**，Copyright (c) 2026 p100-lab contributors（见 [LICENSE](LICENSE)）。
- 引用的代码片段（例如 GGUF 解析思路）遵循其来源项目的许可证；本仓库不复制第三方源码。
