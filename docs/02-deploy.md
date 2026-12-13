# 02 · 构建与部署（Scream-P100 `strata-split-2`，MODEL=q35）

本篇对应生产形态：**Scream-P100 的 q35 构建 + 自制 41 块 Heretic GGUF + 512K + 视觉**。

## 1. 构建

```bash
cd <Scream-P100>
MODEL=q35 bash build.sh          # 产物 build-q35/split/strata-split-2
```

要点：

- `build.sh` 会拉取固定版本的 llama.cpp 头文件（`3cf03257…`），**不**编译 llama.cpp 本身；
- 需要 CUDA 12.x（CUDA 13 移除了 sm_60）；`nvcc` 与 `g++-13` 都由 `scripts/toolchain.sh` 选择；
- 构建目录名只由 `MODEL=q35` 决定（`build-q35`），**不代表**它在用 `engine-q35/` 目录里的东西——
  那是 q4e 的 Python server；真正的 C++ 源码在 `engine/` 与 `third_party/`；
- 编译约 6–10 分钟（单核），需要 ~3 GB 内存；**不要在推理引擎加载着的时候编译**（内存不够）。

## 2. 模型文件

| 文件 | 大小 | 说明 |
|---|---|---|
| `Qwen4-35B-A3B-Heretic-41-q8ple.gguf` | **42.2 GB** | 自制，见 [03](03-heretic-merged-gguf.md) |
| `mtp-Qwen4-35B-A3B-Heretic-Q8_0.gguf` | 2.0 GB | 只在合并时用，运行时不需要 |
| `mmproj-Qwen4-35B-A3B-Heretic-BF16.gguf` | 0.9 GB | 视觉投影 |
| `draft_vocab_sl.bin` | — | 引擎自带（Scream-P100 `engine/data/`） |

模型必须放 **NVMe**：42 GB 从机械盘加载要 8–10 分钟，从 NVMe 约 40–60 秒。

## 3. profile

完整文件见 [`configs/profile-iq4-512k-exact.json`](../configs/profile-iq4-512k-exact.json)。关键字段：

```json
{
  "exe": "<Scream-P100>/build-q35/split/strata-split-2",
  "cwd": "<Scream-P100>/engine",
  "args": [
    "--native", "<models>/Qwen4-35B-A3B-Heretic-41-q8ple.gguf",
    "--mtp", "nextn",
    "--draft-vocab", "<Scream-P100>/engine/data/draft_vocab_sl.bin",
    "--max-context", "524288",
    "--spec", "4", "--lookup", "15",
    "--conversation-cache-mib", "8192",
    "--batch", "1"
  ]
}
```

### 环境变量（按重要性）

| 变量 | 值 | 作用 |
|---|---|---|
| `FNX_KV_CTX_EXACT` | `1` | **512K 的关键**：KV 页按精确 int8 分配，见 [04](04-kv-context-exact.md) |
| `FNX_KV8` / `FNX_KV4` | `1` / `0` | KV 用 int8 |
| `FNX_PRECAP` / `FNX_PRECAP_GRAPHS` | `0` / `1` | 512K 下关预捕获图，否则实例化 OOM |
| `FNX_ARENA` | `0` | 不用固定 arena（内存紧） |
| `FNX_EXPERT_RAM_GIB` | `off` | 专家不落内存 |
| `FNX_PLE_RAM` | `1` | PLE 表驻内存（20.5 GB Q8_0 版本） |
| `FNX_PF_TAIL_MIB` / `FNX_PF_STAGE_MIB` / `FNX_CKPTS` | `2700` / `384` / `6` | 精简预取缓冲 |

其余常量（`FNX_FOLD_ALL`、`FNX_PF_JOBV` 等）来自上游 q35 推荐的配方，见配置文件全文。

## 4. 启动

```bash
cd <Strata 0.2.9 目录>
./.venv/bin/python serve/server.py --engine strata \
  --config /path/to/profile-iq4-512k-exact.json --port 8080 --host 0.0.0.0
```

Scream-P100 自带 `run.sh` 做同样的事（自动补 `numactl`、日志落盘）：

```bash
bash <Scream-P100>/run.sh <data-dir> --config <profile.json> --host 0.0.0.0 --port 8080
```

### systemd 单元

见 [`configs/systemd-example.service`](../configs/systemd-example.service)。两个注意点：

- `Restart=on-failure` 意味着**手动 `pkill` 引擎会被 systemd 15 秒后拉起来**；
  做实验前必须 `systemctl stop`；
- 单元里不要写死内存上限（`MemoryMax`），否则 OOM 时行为不可预测。

## 5. 实测数字（512K，3 样本中位/最高）

| 深度 | prompt tokens | 预填（中位 / 最高） | 解码（中位 / 最高） |
|---|---:|---:|---:|
| 4K | ≈4,460 | **1384 / 1390** | **151 / 155** |
| 32K | ≈35,244 | **1660 / 1665** | **152 / 156** |
| 135K | ≈149,052 | **1638 / 1638** | **131 / 135** |

加载 171.7 s（模型首次从盘读）；显存每卡剩 **311 MiB**；内存最低 **13.5 GiB** 可用。

## 6. 视觉

profile 里的 `vision` 段：

```json
"vision": {
  "exe": "<Strata 0.2.25>/build-vision/bin/strata-vision",
  "mmproj": "<models>/mmproj-Qwen4-35B-A3B-Heretic-BF16.gguf",
  "model": "<models>/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
  "gpu": false, "max_tokens": 300, "threads": 16
}
```

`gpu: false` 表示视觉编码器跑 CPU（16 线程），不占显存。验证：给一张纯红 PNG，问"什么颜色"，应回"红"。

## 7. 常见启动失败与对策

| 报错 | 原因 | 对策 |
|---|---|---|
| `geometry is not Qwen4-35B-A3B's` | GGUF 只有 40 块 / 无 nextn | 用 [03](03-heretic-merged-gguf.md) 的合并脚本 |
| `per_layer_token_embd.weight is neither IQ4_NL nor Q8_0` | PLE 是 Q5_0 | 同上（脚本会转 Q8_0） |
| `tensor ... runs past the end of ...` | 张量 offset 写成了绝对偏移，或没有尾部余量 | offset 必须相对数据段起点；尾部留 32 B |
| `cudaMalloc of ... out of memory` | 512K 的 KV 按 f16 页分配 | `FNX_KV_CTX_EXACT=1` |
| `instantiate: out of memory` | 预捕获图在 512K 下放不下 | `FNX_PRECAP=0`、`FNX_PRECAP_GRAPHS=1` |
| 加载后立刻被 systemd 重启 | 手动实验与单元抢引擎 | 先 `systemctl stop` |

## 8. 档位切换

生产机上有一个 `switch.sh` 管理多档（长文 768K / 极速 256K / 512K / 双卡 / 并发 / 3050 等）。
思路：每档一个 profile，切换 = 停旧 unit → 改 unit 的 `--config` → 启新 unit → 轮询 `/health`。
本仓库只保留 512K 档的 profile 作为示例。
