# 05 · 双卡 P2P 调查：名义可用，实际失效

## 1. 结论

**在这台 ASUS B660 上，两张 P100 之间没有可用的 P2P 数据通路。**

- `nvidia-smi topo -p2p rw` 显示 `OK`、`cudaDeviceCanAccessPeer` 双向 = 1、`cudaDeviceEnablePeerAccess` 无报错；
- 但 `cudaMemcpyPeer`、内核直写对端、`cudaMemcpyAsync` **全部返回成功、数据 0% 落地**；
- 根因不是 IOMMU 开关、不是 ACS、不是驱动参数，而是 **PCH 不在自己的两个 root port 之间转发 peer TLP**；
  又因为 PCIe **posted write 没有完成包**，整条路径上没有任何错误上报。

## 2. 拓扑

```
00:01.0 [01] ── RTX 3050            （CPU PEG，x16）
00:1a.0 [03] ── P100 #1             （PCH root port，x4 Gen3）
00:1c.4 [06] ── P100 #2             （PCH root port，x4 Gen3）
```

`nvidia-smi topo -m`：两卡之间 = **PHB**（经 Host Bridge）。驱动只按拓扑距离判断，认为 P2P 可走。

## 3. 干净测试（`scripts/p2p_probe.cu`）

测试要点：

1. 打印两个 CUDA 设备的 **PCI 地址**，确认跑的是两张 P100（不是 3050）；
2. 各自 memset 并读回校验（dA=0xAB、dB=0x00）；
3. **控制组**：A → pinned host → B，必须 100% 正确（证明两卡、上下文、pin 内存与校验代码都正常）；
4. 分别测 `cudaMemcpyPeer` 双向、B 上下文内核直写对端 UVA、`cudaMemcpyAsync(cudaMemcpyDefault)`；
5. 每个方向都同步**两个**上下文后再读回（早先一版只同步了目标上下文，得到过 0.01 ms 的假耗时）。

2026-12-13 实测（引擎已停、显存清空）：

```
canAccessPeer 1->2=1, 2->1=1
基线 host 中转 16MiB: 10.2 ms (3.29 GB/s) | 正确率 100.00%
测试1 cudaMemcpyPeer A->B: 54.5 ms (0.31 GB/s) | 正确率 0.00%
测试2 cudaMemcpyPeer B->A: 54.5 ms (0.31 GB/s) | 正确率 0.00%
测试3 kernel 写对端: no error | 正确率 0.00%
```

**同一套 API 在控制组 3.29 GB/s 完全正确，P2P 三条路径全 0%。**

## 4. 排除项

### 4.1 IOMMU

默认 **Translated** 模式下，peer 操作时 dmesg 出现：

```
DMAR: [DMA Write NO_PASID] Request device [06:00.0] fault addr 0x85139000
      [fault reason 0x05] PTE Write access is not set
```

`0x85139000` 落在 **03:00.0（对端 P100）的 BAR0 窗口**（`80000000-BFFFFFFF / PCI Bus 0000:03`）。
说明 peer 写确实发出来了，只是被 IOMMU 挡下。

改成 `intel_iommu=on iommu=pt` 重启后：**DMAR 报错消失，数据依然 0% 落地**，且 AER 的
`UESta/CESta` 全为 `-`、无 Xid、无 NVRM 日志 —— 典型的 posted write 被中间层静默丢弃。

### 4.2 ACS

两个 root port 的 ACS 控制位原为 **`0x001d`**：

```
ACSCtl: SrcValid+ ReqRedir+ CmpltRedir+ UpstreamFwd+ DirectTrans-
能力寄存器: 0x1f（不支持 DirectTrans）
```

即 peer 请求被"重定向到上游（CPU）"。用 `setpci` 把控制位清零到 `0x0000`（lspci 确认全 `-`）后重测：
**仍然 0% 落地**。→ 不是 ACS 拦的。

### 4.3 NVIDIA 驱动参数

`/proc/driver/nvidia/params` 里 `DmaRemapPeerMmio: 1`；写
`/etc/modprobe.d/nvidia-p2p.conf` 设 `NVreg_DmaRemapPeerMmio=0` 并重启后重测：**无变化**。

### 4.4 引擎自身

q4e（作者自研引擎）在启动时做 P2P 探测，日志原话：

```
q4e: the cards report P2P but a test copy between them came back as zeros:
     exchanges through host memory (with an Intel IOMMU translating DMA,
     iommu=pt on the kernel command line usually fixes P2P)
```

即：**"报告可用、拷贝回来全是零"** 是作者也见过的失败模式，q4e 因此自动降级到 host 交换。

## 5. 为什么"单 PCH"也不等于"一个 switch"

PCH 的每个 PCIe 口是**各自独立的 root port**（Root Complex 的一部分），不是 PCIe switch 的
downstream port：

```
真正的 switch（PLX）： GPU1 ─ downstream ─┐
                                        ├─ 芯片内 crossbar 直通
                          GPU2 ─ downstream ─┘

PCH 的两个口：        GPU1 ─ root port A ─┐
                                        ├─ 各自上行到 RC/内存，彼此无直通
                      GPU2 ─ root port B ─┘
```

- root port 的职责是把 TLP 送上行（RC/内存），不负责转发给"兄弟口"；
- 真正的 switch 才在芯片内部做 ingress → egress 路由；
- "重定向到上游"也不成立：CPU RC 收到从 DMI 上来的 MMIO 写，不会把它再送回 DMI
  （PCH 下的设备不是它的 downstream）；
- 双南桥平台（如 X870E）是两棵独立树，更不可能。

**证据呼应**：root port 的 ACS 能力寄存器是 `0x1f`，连 `DirectTrans` 位都不支持 ——
硬件层面就没有"端口间直转"的意图。

## 6. 复现

```bash
nvcc -arch=sm_60 -O2 -o p2p_probe scripts/p2p_probe.cu
# 建议先停掉推理引擎，让两张卡空闲
./p2p_probe 0 1      # 用 nvidia-smi 的编号；程序会打印 PCI 地址确认设备
```

判据：控制组必须 100%；若 P2P 三条测试都是 0%，就是本文这种情况。

## 7. 对生产的影响

- 生产引擎 `strata-split-2` **本来就不用 P2P**：它把两张卡的 partial sum 通过 pinned host 内存交换
  （`HOSTRING` 构建），所以本机的 P2P 失效不影响 512K 方案；
- 双卡交换带宽实测约 **3.29 GB/s**（host 中转，x4 Gen3 链路上限附近），够用；
- 受影响的只有把 P2P 当前提的引擎，例如 q4e 的默认模式（见 [06](06-q4e-eval.md)）。

## 8. 想要 P2P 只能改硬件

1. 两张卡挂同一块 **PLX 交换卡**（switch 内部直通）；
2. 换**服务器平台**（多 IO 根 / CPU 直连槽）；
3. 单卡方案或接受 host 中转（本机现状）。
