# 03 · 自制 41 块 Heretic GGUF（合并 MTP + PLE 转换）

## 1. 为什么需要这一步

Scream-P100 的 q35 引擎在 `engine/src/model.cpp` 里做几何检查：

```cpp
block_count == NL + 1              // NL = 40，即必须 41 块
nextn_predict_layers == 1          // MTP 草稿层必须是文件里的 blk.40
per_layer_token_embd.weight        // 类型必须是 IQ4_NL 或 Q8_0
```

而第三方打包的 **Qwen4-35B-A3B-Heretic IQ4_XS**：

- 只有 **40 块**，`block_count = 40`，**没有 `nextn_predict_layers`**；
- MTP 草稿层被单独放在 `mtp-Qwen4-35B-A3B-Heretic-Q8_0.gguf` 里；
- `per_layer_token_embd.weight`（PLE 表，128 × 160,003,584）是 **Q5_0**，引擎只认 IQ4_NL/Q8_0。

直接加载会依次报：

```
sfnx: failed: q35: this GGUF's geometry is not Qwen4-35B-A3B's
sfnx: failed: fnx: per_layer_token_embd.weight is neither IQ4_NL nor Q8_0
```

## 2. 转换方案

脚本：[`../scripts/merge_heretic_mtp.py`](../scripts/merge_heretic_mtp.py)

1. **追加 MTP 层**：从 MTP GGUF 取 `blk.40.*` 张量。
   ⚠️ MTP 文件里一共 32 个张量，其中 **30 个是 `blk.40.*`**，另外 2 个是 `output.weight` 与
   `token_embd.weight` —— 后两个名字与基座张量重名，**必须排除**，否则会覆盖/错位。
2. **改元数据**：`qwen4exp.block_count = 41`，新增 `qwen4exp.nextn_predict_layers = 1`。
3. **PLE 转换**：`Q5_0 → Q8_0`。
   - Q5_0 块：22 B / 32 值 = `d(fp16) + qh[4] + qs[16]`；
   - Q8_0 块：34 B / 32 值 = `d(fp16) + qs[32]`；
   - 先反量化到 int8 值域（`-16..15`），再按 max/127 重新缩放；
   - 14.1 GB → **20.5 GB**，耗时约 8 分钟。
4. **重写文件**：
   - 张量 offset **相对数据段起点（data_start）**，不是绝对偏移；
   - 每个张量数据 32 B 对齐；
   - 文件尾部补 **32 B** 余量（引擎检查 `end > mp.size`，等号也会被判越界）。

产物大小 **42,173,788,864 B（42.2 GB）**：
`33.6 GB 基座（去掉 14.1 GB PLE）+ 0.9 GB MTP + 21.8 GB 转换后的 PLE`。

## 3. 校验

脚本自带 `--verify`：按张量集合、每个张量字节数、对齐与总大小，对比一个"已生成"的文件。

在本机对线上产物实测：

```
 基座: 882 张量 / 70 KV / 33578446560 B
 MTP : 32 张量 / 2001707936 B
  [ OK ] 张量集合与大小一致：912 个张量；数据段起点 11007136；文件 42173788864 B（尾部留 32 B）
  产物元数据: block_count=41 nextn_predict_layers=1 tensors=912
```

## 4. 踩过的坑

| 现象 | 原因 | 修法 |
|---|---|---|
| `tensor ... runs past the end of ...` | offset 写成了绝对偏移（引擎会再加一次 data_start） | 改成相对 data_start |
| 同上 | 文件末尾正好等于最后张量结尾，没有余量 | 尾部补 32 B |
| PLE 转换后形状对不上 | 把 Q5_0 的 22 B 块当成 Q8_0 的 34 B 读 | 先反量化，再按 32 值块重新打包 |
| 合并后 logits 异常/乱码 | 误把 MTP 文件里的 `token_embd.weight` 也追加了 | 只取 `blk.40.*` |
| 引擎加载失败 `per_layer_token_embd.weight is neither IQ4_NL nor Q8_0` | PLE 仍是 Q5_0 | 转换步骤没生效 |

## 5. 质量与速度验证

合并后模型在 512K 档下的实测（与合并前 UD 对齐版权重对比，同一批 prompt/seed）：

| 项目 | 结果 |
|---|---|
| 基础对话 | 正常（"回复两个字：回来了" → "回来了。"） |
| 视觉 | 红图 → "红" |
| 无审查 | 直接给出反弹 shell 代码（对齐版会拒答） |
| 解码 | 与 UD 版同条件 A/B：81.4 → 82.2 tok/s（−1%，在噪声内） |
| 预填 | 同条件持平 |

> 结论：合并只改容器与 PLE 数值精度，**不影响模型能力**；解码/预填与对齐版无显著差异。

## 6. 其它可用的量化

- 官方 Unsloth 的 **UD-IQ4_XS**（对齐版）本身就是 41 块 + IQ4_NL PLE，可直接加载；
- 若要无审查 + 其它量化，可用 Unsloth/SC117 的 GGUF 走同样的合并流程，
  只要满足：41 块（或有独立 MTP 文件）、PLE 为 IQ4_NL/Q8_0、专家类型是引擎支持的（IQ4_XS 支持）。
- q4e 引擎的要求不同（**UD-Q4_K_XL**，不支持 IQ4_XS），见 [06](06-q4e-eval.md)。
