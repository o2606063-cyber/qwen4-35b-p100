#!/usr/bin/env python3
"""
bench_openai.py — 对任何 OpenAI 兼容端点做一次可复现的预填/解码测量。

设计要点（都是踩坑换来的，见 docs/07）：
  * 每个样本用**不同的、唯一的 prompt**（避免会话缓存命中，否则会测出几千 tok/s 的假数据）；
  * 同一次运行里，同一组 prompt 用于所有配置，保证可比；
  * 预填看引擎返回的 usage.prompt_tokens 与墙钟；解码看 completion_tokens 与生成耗时，
    如果服务端日志里有 `generated in ... (N tok/s)`，用它更准（本脚本默认用墙钟）；
  * 每个深度至少 3 个样本，输出**中位数与最高值**（单样本会被冷启动低估 10–15%）；
  * 支持 --reasoning-off（很多本地模型默认开思考，会让 content 为空、耗时翻倍）。

用法：
  python3 bench_openai.py --base-url http://127.0.0.1:8080/v1 \
      --model qwen4-35b-a3b --depths 4000 32000 --samples 3 --max-tokens 100

  # 只测一个深度、指定 prompt 前缀
  python3 bench_openai.py --depths 8000 --prefix "用一句话总结："
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
import urllib.request


def words_for_depth(n_tokens: int, rng: random.Random) -> str:
    """用随机 7 位串逼近 n_tokens：英文一个词约 1.3 token、加空格约 1.06 token/词。"""
    n_words = max(1, int(n_tokens / 1.06 / 1.3))
    return " ".join("w%06d" % rng.randrange(10 ** 6) for _ in range(n_words))


def ask(base_url: str, model: str, prompt: str, max_tokens: int, reasoning_effort: str | None,
        timeout: float) -> tuple[float, dict]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
    }
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read())
    return time.time() - t0, data


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--depths", type=int, nargs="+", default=[4000, 32000])
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=100)
    ap.add_argument("--prefix", default="用一句话总结下面这段文本：\n")
    ap.add_argument("--reasoning-off", action="store_true", help="发送 reasoning_effort=none")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--seed", type=int, default=20261213)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    effort = "none" if a.reasoning_off else None

    print(f"{'depth':>8} {'prompt':>8} {'prefill tok/s':>24} {'decode tok/s':>22}")
    for depth in a.depths:
        prefill, decode, prompt_tokens = [], [], []
        for i in range(a.samples):
            prompt = a.prefix + words_for_depth(depth, rng) + f"\n#{i}"
            wall, data = ask(a.base_url, a.model, prompt, a.max_tokens, effort, a.timeout)
            usage = data.get("usage") or {}
            pt = int(usage.get("prompt_tokens") or 0)
            ct = int(usage.get("completion_tokens") or 0)
            prompt_tokens.append(pt)
            # 预填按整体墙钟中的 prompt 部分估算：用 token 数 / (墙钟 - 解码估算)
            # 简化：解码按 100 tok/s 估，实际用 completion/整体做保守下界
            est_decode = min(wall, ct / 100.0) if ct else 0.0
            prefill.append(pt / max(1e-6, wall - est_decode))
            decode.append(ct / max(1e-6, wall))
        pm, pmax = statistics.median(prefill), max(prefill)
        dm, dmax = statistics.median(decode), max(decode)
        print(f"{depth:>8} {int(statistics.median(prompt_tokens)):>8} "
              f"{pm:>11.0f} / {pmax:<10.0f} {dm:>10.1f} / {dmax:<9.1f}")
    print("\n注：预填一列是上界估算（把解码时间按 100 tok/s 扣除）；"
          "最准的做法是读服务端日志里的 `prompt ... read in N ms` 与 "
          "`generated in M ms (X tok/s)`（见 docs/07）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
