# Qwen4-35B-A3B on 2× Tesla P100 — 工程笔记

> 在一台只有 31 GB 内存的消费级 B660 主板上，把 **Qwen4-35B-A3B（35B MoE / 3B 激活 / 原生 1M 上下文）**
> 跑成 **512K 上下文 + 图片输入 + 无审查权重** 的单机服务，并把路上踩到的坑、验证过的方案和失败实验
> 全部记录在这里。
>
> 所有数字都是在这台机器上实测的；仓库**不包含任何模型权重**。

关键词：`Scream-P100` · `Strata` · `strata-split-2` · `q4e` · `GGUF` · `IQ4_XS` · `KV 量化` · `P2P` · `IOMMU/ACS`

---

## 0. 结论速览

| 项目 | 结果 |
|---|---|
| 生产形态 | Scream-P100 `strata-split-2`（MODEL=q35）+ **自制 41 块 Heretic GGUF（42.2 GB）** |
| 上下文 | **512K**（524288），KV int8 精确页（`FNX_KV_CTX_EXACT=1`） |
| 实测 | 预填 **1384 / 1660 / 1638 tok/s**，解码 **151 / 152 / 131 tok/s**（4K / 32K / 135K，3 样本中位） |
| 多模态 | 图片输入可用（Strata vision，CPU 编码器） |
| 无审查 | Heretic 权重自合并，可直接给出对齐模型拒答的内容 |
| 双卡 P2P | **本机不可用**（PCH root port 之间不转发，见 [docs/05](docs/05-p2p-investigation.md)） |
| 备选引擎 q4e | 作者已主推；本机用 `Q4E_XCHG=host` 可跑，128K 下解码 ~93 tok/s、预填 ~1017 tok/s |

一句话：**这台机器能稳稳给到 512K / 视觉 / 无审查，但拿不到双卡 P2P；q4e 是作者的新主线，可跑但受 31 GB 内存限制在 128–256K。**

---

## 1. 机器

| 项 | 值 |
|---|---|
| 主板 | ASUS B660 PRO MAX PLUS OC（单 PCH） |
| CPU | 16 线程（Alder Lake-S） |
| 内存 | **31.17 GiB**（这是所有方案的第一约束） |
| 显卡 | 2× Tesla P100 16 GB（sm_60，各 x4 Gen3 链路）+ RTX 3050 8 GB（留给别的服务） |
| 系统盘 | NVMe 433 GB；`/data` 是机械 RAID1（2.7 TB，模型冷读约 60 MB/s） |
| OS | Debian 13，内核 6.12，NVIDIA 驱动 580，CUDA 12.9 |

拓扑（决定性）：

```
00:01.0 [01] ── RTX 3050            （CPU PEG）
00:1a.0 [03] ── P100                （PCH root port，x4 Gen3）
00:1c.4 [06] ── P100                （PCH root port，x4 Gen3）
```

---

## 2. 三条主线成果

### 2.1 无审查权重：把 Heretic GGUF 变成引擎能吃的 41 块格式

上游引擎要求 `block_count == 41`、`nextn_predict_layers == 1`，且 PLE 表只认 IQ4_NL/Q8_0；
而现成的 Heretic IQ4_XS 是 40 块、PLE 为 Q5_0。仓库里的
[`scripts/merge_heretic_mtp.py`](scripts/merge_heretic_mtp.py) 负责：

1. 从 MTP GGUF 取 **30 个 `blk.40.*` 张量**追加进基座（另外 2 个同名张量必须排除）；
2. `block_count → 41`、补 `nextn_predict_layers = 1`；
3. `per_layer_token_embd.weight` **Q5_0 → Q8_0**（20.5 GB）；
4. 重写文件：张量 offset **相对数据段起点**、尾部留 32 B 对齐余量。

产物 42.2 GB。脚本的 `--verify` 模式已对线上产物的张量表逐项校验通过
（912 个张量、数据段起点 11007136、文件 42173788864 B）。详见 [docs/03](docs/03-heretic-merged-gguf.md)。

### 2.2 512K 上下文：靠 int8 KV 精确页

默认的 KV 页按 **f16 字节数**分配，int8 只填一半 → 512K 装不下。打开 `FNX_KV_CTX_EXACT=1`
后按精确 int8 页分配，**6.7 KB/位置**，512K 的 KV 为 **3346 MiB/卡**（实测 3482，余 311 MiB/卡）。

同 prompt A/B：预填几乎不变（32K 持平），解码反而 **+14%～+33%**。
详见 [docs/04](docs/04-kv-context-exact.md)。

### 2.3 双卡 P2P：从"名义可用"到"证据确凿不可用"

`nvidia-smi topo -p2p rw` 显示 **OK**、`cudaDeviceCanAccessPeer` 双向 = 1，
但 `cudaMemcpyPeer`、内核直写对端、`cudaMemcpyAsync` **全部返回成功、数据 0% 落地**。
证据链（DMAR 故障地址指向对端 BAR0、`iommu=pt` 无效、清 ACS 位无效、
`NVreg_DmaRemapPeerMmio=0` 无效、驱动无任何报错）指向一个结论：
**这张 B660 的 PCH 不在自己的两个 root port 之间转发 P2P TLP**。

复现程序见 [`scripts/p2p_probe.cu`](scripts/p2p_probe.cu)，完整分析见 [docs/05](docs/05-p2p-investigation.md)。

---

## 3. 目录

```
README.md               本文件
README.en.md            English version
THIRD_PARTY.md          第三方组件、作者、版本、许可证
docs/
  01-hardware.md        机器与拓扑
  02-deploy.md          构建、profile、systemd、切换档位
  03-heretic-merged-gguf.md   自制 41 块 Heretic GGUF
  04-kv-context-exact.md      512K 的 KV 账本与实测
  05-p2p-investigation.md     P2P 证据链（含失败实验）
  06-q4e-eval.md        自研 q4e 引擎评测（host 交换模式）
  07-bench-method.md    测速方法论与常见坑
  08-serving-stack.md   网关 / DSH / Hermes / OpenCode 接入
  09-lessons.md         踩坑清单
scripts/
  merge_heretic_mtp.py  合并 + PLE 转换 + 校验
  p2p_probe.cu          P2P 真伪检测程序
  bench_openai.py       OpenAI 兼容接口的测速脚本
configs/
  profile-iq4-512k-exact.json   生产 profile（路径已脱敏）
  systemd-example.service
  dsh-profile-snippet.yml
```

---

## 4. 最短复现路径

前置：已按 Scream-P100 的 `build.sh` 编好 `build-q35/split/strata-split-2`，
并准备好 Unsloth 的 IQ4_XS 分片、Heretic 权重与它的 MTP 文件。

```bash
# 1) 合并 Heretic（约 10 分钟，产出 42.2 GB）
python3 scripts/merge_heretic_mtp.py \
  Qwen4-35B-A3B-Heretic-IQ4_XS.gguf \
  mtp-Qwen4-35B-A3B-Heretic-Q8_0.gguf \
  Qwen4-35B-A3B-Heretic-41-q8ple.gguf

# 2) 校验布局（可选）
python3 scripts/merge_heretic_mtp.py base.gguf mtp.gguf produced.gguf --verify

# 3) 用 configs/profile-iq4-512k-exact.json 起服务（按需改路径）
cd <Scream-P100>/engine
../../strata-v0.2.9/.venv/bin/python ../strata-v0.2.9/serve/server.py \
  --engine strata --config /path/to/profile-iq4-512k-exact.json \
  --port 8080 --host 0.0.0.0
```

---

## 5. 边界与声明

- **不发行权重**：所有 GGUF、mmproj、MTP 文件请从各自上游仓库获取（见 [THIRD_PARTY.md](THIRD_PARTY.md)）。
- **单机测量**：所有性能数字来自这一台机器，换主板/换平台（尤其换成 CPU 直连槽或 PLX 交换卡）结果可能完全不同。
- **路径已脱敏**：profile 里的 `/home/yu`、内网 IP、密钥类字段都替换成了占位符。
- 本仓库文档与脚本以 **MITNC-1.0** 许可发布（见 [LICENSE](LICENSE)）；引用的第三方组件仍是各自的许可证。

---

## 6. 致谢

没有这些项目就没有这份笔记：

- **Scream-P100**（Megla123）— P100 上的 Strata 引擎移植与 q4e 自研引擎，MIT；
- **Strata**（Niko1221）— 切分引擎与 server，MIT；
- **sFNX**（John Fink）— 更早的多卡切分实现，MIT；
- **llama.cpp / ggml** — 张量格式与 GGUF 工具链，MIT；
- **Unsloth** 与 **synthetic0x** — Qwen4 的量化权重、Heretic 无审查权重与 MTP 层；
- **Qwen**（Alibaba）— Qwen4-35B-A3B 基座模型。

详细的版本、链接与许可证见 [THIRD_PARTY.md](THIRD_PARTY.md)。
