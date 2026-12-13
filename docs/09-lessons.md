# 09 · 踩坑清单

> 全部是这段时间在本机真实踩过的。按"症状 → 原因 → 对策"记录，方便下次直接查。

## 引擎与模型

1. **`geometry is not Qwen4-35B-A3B's`**
   手工打包的 Heretic GGUF 只有 40 块、没有 nextn 层。→ 用合并脚本补 `blk.40.*`、`block_count=41`。

2. **`per_layer_token_embd.weight is neither IQ4_NL nor Q8_0`**
   第三方权重把 PLE 存成 Q5_0。→ 就地转 Q8_0（14.1 → 20.5 GB）。

3. **`tensor ... runs past the end`**
   GGUF 张量 offset 必须**相对数据段起点**；文件末尾还要留 32 B 余量（引擎的检查是 `end > size`）。

4. **MTP 文件里 32 个张量不等于 32 个 `blk.40.*`**
   其中 2 个是 `output.weight` / `token_embd.weight`，与基座重名，**必须排除**。

5. **`cudaMalloc of 5985 MiB ... out of memory`**
   int8 KV 默认按 f16 字节数占页。→ `FNX_KV_CTX_EXACT=1`（512K 只要 3346 MiB/卡）。

6. **`instantiate: out of memory`（512K）**
   预捕获 CUDA 图放不下。→ `FNX_PRECAP=0` + `FNX_PRECAP_GRAPHS=1`。

7. **加载 42 GB 模型要 8–10 分钟**
   模型在机械盘。→ 拷到 NVMe 后 40–60 s（q4e 的 36 GB 也一样：520 s → 92 s）。

8. **`pkill` 之后引擎自己又回来了**
   systemd `Restart=on-failure` 在 15 秒后拉起。→ 做实验前 `systemctl stop`。

9. **q4e 用 IQ4_XS 加载失败**
   q4e 只支持 F32/F16/BF16/I32/Q4_0/Q8_0/K-quant/IQ4_NL/IQ3_XXS/NVFP4，**没有 IQ4_XS**。→ 用 UD-Q4_K_XL。

## 测速

10. **同一配置两次结论矛盾**
    单样本 + 冷启动，低估 10–15%。→ 每档 ≥3 样本，报中位与最高。

11. **"换模型掉速 22%"的误判**
    不同 prompt、不同时间不可比（草稿接受率差 2 倍）。→ 固定 prompt/seed 后再比。

12. **测出 70,000 tok/s**
    同一 prompt 连发，命中会话缓存。→ 每样本换唯一 prompt，检查日志 `reused`。

13. **一行日志里两个 tok/s**
    斜杠前的读、后面的生成，取**最后一个**。

## P2P

14. **`nvidia-smi topo -p2p rw` 说 OK，但数据不落地**
    它只看拓扑距离。→ 必须实际拷贝并校验字节（`scripts/p2p_probe.cu`）。

15. **测试假阳性**
    曾因目标缓冲没清零而误判"P2P 可用"。→ 每次 memset 不同图案再校验。

16. **只同步一个上下文 → 0.01 ms 的假耗时**
    异步拷贝要在**两个**设备上下文都同步后再读回。

17. **IOMMU translated 模式下看到 DMAR 故障**
    `DMAR: [DMA Write NO_PASID] ... PTE Write access is not set`，地址正是对端 BAR0。
    改成 `iommu=pt` 后报错消失、数据依旧不落地 → 结论是 PCH 不转发，而非 IOMMU 拦。

18. **posted write 失败不会有任何错误**
    AER 的 `UESta/CESta`、Xid、NVRM 全是干净的。只能靠"数据不落地"发现。

## 客户端

19. **DSH 只显示 131.1K 上下文**
    客户端不会自动读引擎的 `n_ctx`。→ profile 里手写 `contextWindow: 524288`（旧版 128K 是默认值）。

20. **Hermes 显示 131.1K**
    → `model.context_length: 524288`。

21. **网关 429: `key 'Hermes' 并发上限 1`**
    key 与上游两层闸门都卡 1。→ 提到 4；注意引擎单槽，并发只在引擎内排队。

22. **OpenCode 永远"思考中"**
    它不发 `reasoning_effort`，引擎默认思考 → 只有 `reasoning_content`。→ 用注入代理补 `reasoning_effort`。

23. **设置页"保存未生效：写入被服务器拒绝"**
    字段被 profile patch 钉住。→ 直接改 patch 文件，或把键从 patch 移除让表单接管。

24. **思考模式让 `content` 为空**
    本地引擎默认开思考，`max_tokens` 小时思考吃光配额、正文为空。→ 请求带 `reasoning_effort: none`。

## 运维

25. **看门狗阈值单位搞错，误杀引擎两轮**
    `MemAvailable/1048576`（GiB）却拿 `3000`（本意 MiB）比较。→ 阈值统一 GiB（≥3），打印带单位。

26. **手动起第二个引擎抢显存**
    systemd 自动拉起 + 手动实例 = 双份占用。→ 实验一律走 `systemctl stop`。

27. **改 grub 时 `;` 被吃掉**
    `pci=disable_acs_redir=a;b` 里的分号在 shell/grub 中要转义成 `\;`，否则只有第一段生效。

## 方法

28. **对"作者宣称的数字"要先验证再看是否适用**
    例如 q4e 文档值 36k 读 1,889 tok/s 是 125 W、P2P 正常、64 GB 内存的条件；本机是 x4 + host 交换，数字完全不同。

29. **恢复备份后要核对 bundle/配置清单**
    备份恢复不会自动对齐"当前该加载哪些插件"；缺一个 bundle 就等于功能消失。

30. **`git pull` 后先看改的是哪个目录**
    Scream-P100 的 C++ 引擎源码在 `engine/` + `third_party/`；`engine-q35/` 只是 q4e 的 Python server。
    187 个新提交里 0 个动到我们的引擎源码 → 不需要重建。
