# 06 · q4e 引擎评测（作者的新主线）

## 1. 背景

Scream-P100 的作者在 2026-12-08 把 **Qwen4-35B-A3B 的默认引擎**从 `strata-split-2` 换成了自研的
**q4e**（README 首屏主推；`setup.sh --model qwen4_35b` 默认装 q4e，`--engine split` 才回到旧引擎）。
`strata-split-2` 仍然保留，继续服务 Qwen3.8-Flash-Next 等模型。

q4e 的特点：

- 从零写的 CUDA 引擎，不含 Strata/sFNX 代码；
- 支持 **一次多个会话**（4 槽配置）、图片、`abliterated` 权重；
- **必须 UD-Q4_K_XL**（36.2 GB），不支持 IQ4_XS（IQ4_XS 的 GGML type 23 不在其支持列表）；
- 文档要求"两张能互相 P2P 的 P100 + **64 GB 内存**"。

## 2. 本机的关键障碍与最新进展

| 障碍 | 状态 |
|---|---|
| P2P 不可用（见 [05](05-p2p-investigation.md)） | q4e 自带 `Q4E_P2P_PROBE`（默认开）在加载时双向各 1 MiB 实测，**发现"报告可用但拷回来全零"就自动切 host 交换** |
| 内存只有 31.17 GiB | 128K 上下文可跑；256K 勉强；512K 会吃紧；768K 必须 64 GB |
| 模型类型 | 必须 UD-Q4_K_XL；无审查可用 `--quant abliterated`（SC117，36 GB） |

2026-12-13 用 **最新源码重新编译**的 q4e 实测：加载日志直接给出了结论：

```
q4e: the cards report P2P but a test copy between them came back as zeros:
     exchanges through host memory (with an Intel IOMMU translating DMA,
     iommu=pt on the kernel command line usually fixes P2P)
```

→ 自动降级成功，**没有再出现之前的 Xid 43**。

## 3. 实测（UD-Q4_K_XL，128K，host 交换）

环境：两张 P100，`--max-context 131072`，`--spec 4`、`--lookup 15`，`Q4E_P2P_PROBE=1`，
`Q4E_PARK_MIB=0`、`Q4E_TABLES_RAM=1`、`Q4E_KV_KEEP_TIER_MIB=1870`。

| 项目 | 结果 |
|---|---|
| 加载 | **92 s**（模型放在 NVMe；放机械盘要 520–573 s） |
| 进程 RSS | 29.0 GB（含 11.8 GB token+PLE 表与 GGUF 页缓存） |
| 预填（26 token） | 157 tok/s |
| 预填（2,527 token） | **1,017 tok/s** |
| 解码（两档） | **93.1 / 92.9 tok/s** |
| Xid | **0** |

对比生产 `strata-split-2` 512K：

| | q35（512K） | q4e（host，128K） |
|---|---|---|
| 预填 2.5K | ~1,640 | **1,017**（−38%） |
| 解码 | ~82–86 | **~93**（+10%） |
| 上下文 | 512K | 128K（内存限制） |
| 视觉 | ✅ | ✅（同一套 strata-vision） |
| 并发 | 单槽 | **支持四会话** |
| 无审查 | Heretic 已合并 | 需另下 `abliterated` UD-Q4_K_XL |

## 4. 为什么没有切换生产

1. 预填 −38%，长文本（几百 K）退化明显；
2. 128K 远小于当前 512K；
3. 31 GiB 内存让 512K 非常勉强，而 64 GB 才是 q4e 文档的推荐配置；
4. 当前方案已经同时具备 512K + 视觉 + 无审查。

**保留的选项**：如果将来需要"多会话并发"或换成 64 GB 内存/PLX 平台，q4e 是明确的升级路径；
它的 `--quant abliterated` 也提供了无审查权重（36 GB）。

## 5. 早期失败记录（旧版 q4e，供对照）

旧二进制（2026-12-12 编译）在本机的表现：

- 默认 P2P 模式：首个解码窗口 **Xid 43**（两卡同时，`unspecified launch failure`）；
- `Q4E_XCHG=host`：预填有约 30 秒固定地板、2 个 chunk 的读触发 **Xid 31**（MMU Fault 读主机地址）。

新版通过 P2P 探测 + host 交换解决了这两个问题（至少 128K 下 0 Xid）。这也说明：

> 对"P2P 名义可用"的机器，**引擎必须在加载时真拷一次数据来判定**，不能只信 `topo -p2p rw`。

## 6. 复现命令（本机）

```bash
# 编译（CUDA 12.9；nvcc 不在 PATH 时要显式指定 CUDA=）
CUDA=/usr/local/cuda-12.9 bash engine-q4e/build.sh

# 用 Strata 的 server 拉起 q4e（profile 里 exe 指向 q4e、模型指向 UD-Q4_K_XL）
cd <Strata 0.2.9>
./.venv/bin/python serve/server.py --engine strata \
  --config profile-q4e-probe-128k.json --port 8090 --host 127.0.0.1
```

profile 要点：

```json
{
  "exe": "<Scream-P100>/engine-q4e/build/q4e",
  "args": ["--native", "<models>/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
           "--mtp", "nextn", "--draft-vocab", "<...>/draft_vocab_sl.bin",
           "--max-context", "131072", "--spec", "4", "--lookup", "15",
           "--conversation-cache-mib", "0"],
  "env": { "Q4E_P2P_PROBE": "1", "Q4E_TABLES_RAM": "1", "Q4E_PARK_MIB": "0",
           "Q4E_KV_KEEP_TIER_MIB": "1870", "Q4E_PF_CHUNK": "4096" }
}
```

不要设置 `Q4E_XCHG`，让探测自己决定；只有确认要强制 host 交换时才写 `"Q4E_XCHG": "host"`。

## 7. 内存账（q4e 文档口径 + 本机实测）

| 上下文 | 主机 K/V 层（两卡） | 固定表 | 读缓冲 | 合计（约） | 31 GiB 够吗 |
|---|---:|---:|---:|---:|---|
| 256K | 5.9 GB | 11.8 GB | 2.6 GB | ~20.3 GB | ✅ |
| 512K | 11.8 GB | 11.8 GB | 2.6 GB | ~26.2 GB | ⚠️ 勉强 |
| 768K | 17.7 GB | 11.8 GB | 2.6 GB | ~32 GB | ❌ 需 64 GB |

> 加内存到 64 GB 是让 q4e 完整可用的最直接办法；其次是换支持 P2P 的平台。
