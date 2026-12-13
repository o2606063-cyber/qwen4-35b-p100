# 04 · 512K 上下文：KV 字节账与 `FNX_KV_CTX_EXACT=1`

## 1. 一句话

**默认的 int8 KV 池会按 f16 的字节数去占页**，于是 int8 只填了一半 ---- 512K 要 5986 MiB/卡，装不下；
打开 `FNX_KV_CTX_EXACT=1` 后按精确 int8 页分配，**3346 MiB/卡**，512K 就装得下。

## 2. 页结构（q35 构建，NCARD=2）

| 常量 | 值 |
|---|---:|
| 一页覆盖位置数 `KVP_POS` | 192 |
| 每页 KV block 数 | 48 |
| 每卡 local rows | 96（= 48/2×4） |
| 每页槽位数（10 个 attention 层 + 1 个 draft 层） | 11 |
| KV heads `NKVH` / head_dim `HD` | 2 / 256 |
| pooled QSA keys | 48×128×2 = 12,288 B/页/槽（f16，各格式相同） |

每槽每页 = `K 行区 + V 行区 + pooled 区`；每位置字节 = 页大小 / 192（每卡）。

## 3. 三种格式的字节

| 格式 | 每位置/卡 | 说明 |
|---|---:|---|
| f16 | **11,968 B**（11.97 KB） | 基线 |
| int8（默认页数） | 真实数据 6,688 B，但池按 `ctx_pages × 34/19` 膨胀 → **实际 11,968 B** | 512K 要 5986 MiB/卡 |
| int8 + `FNX_KV_CTX_EXACT=1` | **6,688 B**（6.7 KB） | 精确分配，512K 只要 3346 MiB/卡 |

512K = 2732 页（`524288/192 + 2`）：

| 方案 | 页数/卡 | MiB/卡 | 每卡可用 3793 MiB 下 |
|---|---:|---:|---|
| f16 | 2732 | 5987 | ❌ 超 2194 |
| int8 默认 | 4888（膨胀） | 5986 | ❌ 超 2193（实测 `cudaMalloc of 5985 MiB` 失败） |
| **int8 exact** | **2732** | **3346** | ✅ 余 447（实测 3482，余 311） |
| q4_0 exact（未实施） | 2732 | 1937 | ✅ 余 1856，但需改内核且深处解码风险高 |

> 复算脚本在 [docs/04 附录](#附录复算脚本) 与 `BYTES.md` 原始笔记里。

## 4. 实测（`FNX_KV_CTX_EXACT=1`，512K）

加载：

```
sfnx: loaded in 171.7 s, context 524288, MTP K=4, lookup 15, 1 slot(s); 2 cards, sums between them fp16;
      K/V pool (int8) 524544 positions free; VRAM free 311 / 311 MiB
```

524544 / 192 = **2732 页**，与预测一致。

三深度（greedy，temperature 0，每样本 max_tokens=100，prompt 全唯一避免会话缓存）：

| 目标深度 | prompt tokens | 预填中位 / 最高 | 解码中位 / 最高 |
|---|---:|---:|---:|
| 4K | 4,461–4,470 | **1383.9 / 1390.4** | **151.3 / 155.3** |
| 32K | 35,241–35,246 | **1660.0 / 1665.2** | **152.1 / 156.5** |
| 135K | 149,051–149,055 | **1638.2 / 1638.3** | **131.0 / 135.3** |

与极速 256K 基线对照（同为 Scream + IQ4_XS）：

| 深度 | 256K 基线（预填/解码） | 512K EXACT（预填/解码） | 变化 |
|---|---|---|---|
| 4K | 1,321 / 125.4 | 1,384 / 151.3 | +5% / **+21%** |
| 32K | 1,666 / 114.6 | 1,660 / 152.1 | −0.4% / **+33%** |
| 135K | 1,619 / 114.5 | 1,638 / 131.0 | +1% / **+14%** |

**代价几乎为零，解码反而更快**（省下来的 KV 页让专家槽更充裕）。

## 5. 显存与内存对账

- 两卡各 **15,958 / 16,269 MiB → 余 311 MiB**；
- 理论 KV 池 3346 MiB/卡，实测 KV+运行期 3482 MiB/卡（多 136 MiB 是图/scratch，在 300 MiB 容差内）；
- 主机内存加载后 16.4 GiB 可用，测试期间最低 13.5 GiB（看门狗 3 GiB 未触发）。

## 6. 风险与开关

- **311 MiB/卡余量对 CUDA 图实例化很紧**。512K 必须 `FNX_PRECAP=0`（不预捕获图），
  否则大概率 `instantiate: out of memory`；
- 若以后想开预捕获图，退到 **400K / 448K**（KV 约 2600 MiB/卡）；
- `--batch 1`：单槽；开并发会在同一块 KV 池里切分，512K 下不现实。

## 7. q4_0 为什么没做

- 能省到 1937 MiB/卡（余 1856），但需要改 20+ 处内核；
- 参考 Strata 的实测，q4_0 KV 在深处解码约 −40%；
- 而 int8 exact 已经装得下 —— **收益/风险不成正比，取消**。

## 附录：复算脚本

```python
POS, SLOTS, ROWS, NKVH, HD = 192, 11, 96, 2, 256
POOL = 48 * 128 * 2

def page(fmt):
    if fmt == 'f16':
        half = ROWS * NKVH * HD * 2
    elif fmt == 'int8':
        half = ROWS * NKVH * HD + ROWS * NKVH * HD // 32 * 2
    elif fmt == 'q4':
        half = ROWS * (NKVH * HD // 32) * 18
    return SLOTS * (2 * half + POOL)

for ctx in (262144, 524288):
    pages = ctx // POS + 2
    for fmt in ('f16', 'int8', 'q4'):
        n = pages
        if fmt == 'int8':
            n = int(pages * page('f16') / page('int8'))   # 默认页数膨胀
        print(ctx, fmt, n, round(n * page(fmt) / 2**20, 1), 'MiB/card')
    print(ctx, 'int8-exact', round(pages * page('int8') / 2**20, 1), 'MiB/card')
```
