# 08 · 服务接入：网关 / DSH / Hermes / OpenCode

> 本篇描述"引擎之外"的一层：局域网网关、聊天界面与 Agent 服务。**只记录架构与踩坑**，
> 代码不在本仓库；配置里的地址、密钥均为占位符。

## 1. 整体链路

```
                     ┌──────────────┐
   局域网客户端  ──▶ │ lan-gateway  │ :8085  ──▶ 引擎 :8080
   （DSH / Hermes /  │ (OpenAI 兼容) │
     脚本 / 手机）    └──────────────┘
```

网关的职责：

- **统一入口**：多个客户端共用一个 `/v1`；
- **记账**：每个请求落 SQLite（key、model、upstream、status、prompt/completion tokens）；
- **限流**：key 级与上游级两层并发闸门；
- **模型映射**：模型 id → 上游（本机引擎 / 3050 上的小模型）。

## 2. 网关的两层并发闸门

踩坑记录：把 Hermes 接到网关后，出现

```
API call failed after 3 retries: HTTP 429: key 'Hermes' 并发上限 1
```

原因：

1. `keys[].max_concurrency = 1`；
2. 上游 `strata-qwen.concurrency = 1`，且**满了直接 429，不排队**。

而 Hermes 自己会并行发请求（主对话 + 记忆反思 + 标题生成）。修法：key 与上游并发都提到 4；
**注意引擎本身是单槽（`--batch 1`），并发请求只会在引擎内部排队**，修 429 不等于变快。

## 3. DSH Web（DeepSeek Harness）

服务器上跑 `dsh web --profile web --host <LAN_IP> --port 3080`，前置一个 token-gate（3081）补 token。

profile 的 patch 里配置模型（`cordis.patch.yml`）：

```yaml
- id: llm-pi-ai
  config:
    providers:
      qwen-p100:
        api: openai-completions
        baseURL: http://127.0.0.1:8080/v1
        models:
          - id: qwen4-35b-a3b-heretic-512k
            name: "Qwen4-35B-A3B Heretic IQ4_XS · 单槽 512K · 无审查"
            contextWindow: 524288
            maxTokens: 32768
            input: [ text, image ]
- id: agent-default-model
  config:
    provider: qwen-p100
    model: qwen4-35b-a3b-heretic-512k
```

要点：

- **`contextWindow` 必须手动填 524288**——客户端不会从引擎的 `/v1/models` 自动推断；
- 服务端启动时会打印带 token 的 URL；直接用 `http://<LAN_IP>:3080/` 访问会 401；
- 改了 profile 必须重启 `dsh-web`。

## 4. Hermes Agent

- 模型走网关（`base_url: http://127.0.0.1:8085/v1` 之类的占位），key 用网关发的 key；
- **`model.context_length: 524288` 必须手写**，否则界面只显示 128K；
- 思考等级：`agent.reasoning_effort` 可设 `none/low/medium/high`（本地引擎只认这四档，`xhigh` 等同 `high`）；
- 上下文压缩：`compression.threshold: 0.8` → 512K 下大约 419K token 触发；
- 免费联网搜索：自写 `web/search` provider 插件抓 `cn.bing.com` 的 `li.b_algo` 结果
  （本机连不上 DuckDuckGo，Bing CN/Baidu 可达），`web.search_backend: bing-cn`；
  启用时要允许覆盖内置工具（`--allow-tool-override`）。

## 5. OpenCode Web（试验后弃用）

链路：

```
opencode(:9120) → 注入代理(:9121) → 网关(:8085) → 引擎(:8080)
```

- OpenCode 不发送 `reasoning_effort`，而引擎默认开思考 → 只回 `reasoning_content`、`content` 为空，
  界面永远停在"思考中"；
- 解决：加一个几十行的代理，把缺失的 `reasoning_effort` 补成 `none/medium`（按环境变量），SSE 原样转发；
- 修好后功能正常（thinking medium 下 4 秒回复），但 **OpenCode 的前端不渲染 reasoning 文本**，
  用户看不到思考过程，最终弃用，回到 DSH。

**教训**：给本地模型配第三方 Agent 前端时，"思考过程可见性"是硬指标，要提前确认。

## 6. 记忆插件与后台任务

- 服务端 DSH 曾装 `meow-memory`（七层 SQLite 记忆），若关闭需要两步：
  从 `dsh.profile.bundles` 移除 + 配置里 `enabled: false`；
- 记忆的"反思/梦境"任务会调用另一个模型（本机是 3050 上的小模型），如果该服务没起，
  要么先启动它，要么把 delegate 改成主模型；
- 仪表盘上的"设置"表单**不能修改被 profile patch 钉住的字段**，会报
  "保存未生效：写入被服务器拒绝" —— 这类字段要直接改 patch 文件。

## 7. 最小检查清单（切换模型后）

```bash
curl -s localhost:8080/health           # 引擎：model / max_context / images
curl -s localhost:8085/health           # 网关
curl -s -o /dev/null -w '%{http_code}' http://<LAN_IP>:3081/   # DSH（302 = 正常跳转）
curl -s -o /dev/null -w '%{http_code}' localhost:9119/         # Hermes（302）
```

再确认客户端里的 `contextWindow`/`context_length` 已经改成 524288。
