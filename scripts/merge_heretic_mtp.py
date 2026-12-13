#!/usr/bin/env python3
"""
merge_heretic_mtp.py — 把 Qwen4-35B-A3B-Heretic 的原始 GGUF 变成
Scream-P100（strata-split-2, MODEL=q35）能加载的 41 块 GGUF。

问题背景
--------
Megla123/Scream-P100 的 q35 引擎在加载时做几何检查（engine/src/model.cpp）：

    block_count == NL + 1          # NL = 40，即要求 41 块
    nextn_predict_layers == 1      # MTP 草稿层在文件里的 blk.40
    per_layer_token_embd.weight 的类型必须是 IQ4_NL 或 Q8_0

而 Qwen4-35B-A3B-Heretic 的第三方 IQ4_XS 打包只有：
  * block_count = 40，无 nextn_predict_layers（MTP 层被单独放在
    mtp-Qwen4-35B-A3B-Heretic-Q8_0.gguf 里）；
  * per_layer_token_embd.weight（PLE 表）是 Q5_0，引擎不认。

本脚本做四件事
--------------
1. 从 MTP GGUF 里取出全部 `blk.40.*` 张量（32 个）追加进基座；
2. 把 `qwen4exp.block_count` 改成 41，并新增 `qwen4exp.nextn_predict_layers = 1`；
3. 把 `per_layer_token_embd.weight` 从 Q5_0 就地转成 Q8_0（32 值/块，22B → 34B）；
4. 重写整个文件：头部/KV/张量表重建，数据段整体复制，MTP 张量与转换后的
   PLE 追加在尾部；张量 offset 一律写成**相对数据段起点**（GGUF 规范），
   并在文件尾部留 32 字节对齐余量（引擎的 `end > mp.size` 检查）。

产物：约 42.2 GB（33.6 GB 基座 + 0.86 GB MTP + PLE 由 14.1 → 20.5 GB）。

用法
----
    # 构建
    python3 merge_heretic_mtp.py \\
        Qwen4-35B-A3B-Heretic-IQ4_XS.gguf \\
        mtp-Qwen4-35B-A3B-Heretic-Q8_0.gguf \\
        out/Qwen4-35B-A3B-Heretic-41-q8ple.gguf

    # 校验（只读）：按张量集合、大小与整体布局校验一个已生成的文件
    python3 merge_heretic_mtp.py base.gguf mtp.gguf produced.gguf --verify

依赖：Python 3.9+，不需要 numpy / gguf 包。
"""

from __future__ import annotations

import argparse
import os
import struct
import sys

GGUF_MAGIC = b"GGUF"
ALIGN = 32

# GGML tensor types -> bytes per element (block layout normalized to elements)
TYPE_BYTES = {
    0: 4.0,          # F32
    1: 2.0,          # F16
    2: 18 / 32,      # Q4_0
    3: 20 / 32,      # Q4_1
    6: 22 / 32,      # Q5_0
    7: 24 / 32,      # Q5_1
    8: 34 / 32,      # Q8_0
    9: 36 / 32,      # Q8_1
    10: 84 / 256,    # Q2_K
    11: 110 / 256,   # Q3_K
    12: 144 / 256,   # Q4_K
    13: 176 / 256,   # Q5_K
    14: 210 / 256,   # Q6_K
    15: 292 / 256,   # Q8_K
    16: 66 / 256,    # IQ2_XXS
    17: 74 / 256,    # IQ2_XS
    18: 82 / 256,    # IQ3_XXS
    19: 98 / 256,    # IQ1_S
    20: 18 / 32,     # IQ4_NL
    23: 34 / 64,     # IQ4_XS
}


def _read_str(f) -> str:
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", "replace")


def _skip_value(f, t) -> None:
    sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if t == 8:
        _read_str(f)
    elif t == 9:
        at, an = struct.unpack("<IQ", f.read(12))
        for _ in range(an):
            if at == 8:
                _read_str(f)
            else:
                f.seek(sz[at], 1)
    else:
        f.seek(sz[t], 1)


def write_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def info_bytes(name, dims, tt, off) -> bytes:
    b = write_str(name) + struct.pack("<I", len(dims))
    for d in dims:
        b += struct.pack("<Q", d)
    return b + struct.pack("<I", tt) + struct.pack("<Q", off)


class GGUF:
    def __init__(self, path: str):
        self.path = path
        self.size = os.path.getsize(path)
        with open(path, "rb") as f:
            if f.read(4) != GGUF_MAGIC:
                raise SystemExit(f"{path}: not a GGUF file")
            self.version = struct.unpack("<I", f.read(4))[0]
            self.n_tensors, self.n_kv = struct.unpack("<QQ", f.read(16))
            self.kvs = []
            for _ in range(self.n_kv):
                start = f.tell()
                key = _read_str(f)
                (t,) = struct.unpack("<I", f.read(4))
                _skip_value(f, t)
                end = f.tell()
                vstart = start + 8 + len(key.encode()) + 4
                with open(path, "rb") as g:
                    g.seek(vstart)
                    raw = g.read(end - vstart)
                self.kvs.append((key, t, raw))
            self.tensors = []
            for _ in range(self.n_tensors):
                name = _read_str(f)
                (nd,) = struct.unpack("<I", f.read(4))
                dims = struct.unpack("<%dQ" % nd, f.read(8 * nd))
                (tt,) = struct.unpack("<I", f.read(4))
                (off,) = struct.unpack("<Q", f.read(8))
                self.tensors.append((name, dims, tt, off))
            pos = f.tell()
        self.alignment = 32
        for key, _t, raw in self.kvs:
            if key == "general.alignment":
                self.alignment = struct.unpack("<I", raw)[0]
        self.data_start = (pos + self.alignment - 1) // self.alignment * self.alignment
        self.tensors.sort(key=lambda x: x[3])
        self.sizes = {}
        for i, (name, dims, tt, off) in enumerate(self.tensors):
            end = self.tensors[i + 1][3] if i + 1 < len(self.tensors) else (self.size - self.data_start)
            self.sizes[name] = end - off


def q5_0_to_q8_0(src_path: str, data_start: int, off: int, nbytes: int, dst_path: str) -> int:
    """Q5_0 (22 B / 32 值) -> Q8_0 (34 B / 32 值)。"""
    import array

    if nbytes % 22:
        raise SystemExit(f"PLE byte count {nbytes} is not a multiple of 22")
    nblocks = nbytes // 22
    chunk = 1 << 18
    with open(src_path, "rb") as src, open(dst_path, "wb") as dst:
        src.seek(data_start + off)
        done = 0
        while done < nblocks:
            n = min(chunk, nblocks - done)
            raw = src.read(n * 22)
            out = bytearray(n * 34)
            for i in range(n):
                b = i * 22
                d = array.array("e", raw[b:b + 2])[0]
                qh = raw[b + 2:b + 6]
                qs = raw[b + 6:b + 22]
                q = [0] * 32
                for j in range(32):
                    lo = (qs[j // 2] & 0x0F) if j % 2 == 0 else (qs[j // 2] >> 4)
                    hi = (qh[j // 4] >> (j % 4)) & 1
                    q[j] = (lo | (hi << 4)) - 16
                mx = max(abs(v) for v in q)
                scale = mx / 127.0 if mx else 0.0
                o = i * 34
                out[o:o + 2] = array.array("e", [scale]).tobytes()
                for j in range(32):
                    v = int(round(q[j] / scale)) if scale else 0
                    out[o + 2 + j] = max(-127, min(127, v)) & 0xFF
            dst.write(out)
            done += n
            if done % (chunk * 8) == 0:
                print(f"  PLE: {done}/{nblocks} blocks", flush=True)
    return nblocks * 34


def plan(base: GGUF, mtp: GGUF):
    ple_name = "per_layer_token_embd.weight"
    if ple_name not in base.sizes:
        raise SystemExit("base GGUF has no per_layer_token_embd.weight")
    ple = next(t for t in base.tensors if t[0] == ple_name)
    mtp_tensors = [t for t in mtp.tensors if t[0].startswith("blk.40.")]
    if len(mtp_tensors) != 30:
        raise SystemExit(f"expected 30 blk.40.* tensors in the MTP file, found {len(mtp_tensors)}")

    ple_bytes = base.sizes[ple_name]
    if ple[2] != 6:
        raise SystemExit(f"PLE tensor type is {ple[2]}, expected 6 (Q5_0)")
    ple_new = (ple_bytes // 22) * 34

    kvs = []
    for key, t, raw in base.kvs:
        if key == "qwen4exp.block_count":
            raw = struct.pack("<I", 41)
        kvs.append(write_str(key) + struct.pack("<I", t) + raw)
    if not any(k == "qwen4exp.nextn_predict_layers" for k, _t, _r in base.kvs):
        kvs.append(write_str("qwen4exp.nextn_predict_layers") + struct.pack("<I", 4) + struct.pack("<I", 1))

    order = [(n, d, t, o, base.sizes[n]) for (n, d, t, o) in base.tensors if n != ple_name]
    order += [(n, d, t, mtp.data_start + o, mtp.sizes[n]) for (n, d, t, o) in mtp.tensors if n.startswith("blk.40.")]

    header = 4 + 4 + 16 + sum(len(b) for b in kvs)
    header += sum(len(info_bytes(n, d, t, 0)) for (n, d, t, _o, _s) in order)
    header += len(info_bytes(ple_name, ple[1], 8, 0))
    data_start = (header + ALIGN - 1) // ALIGN * ALIGN

    offsets = {}
    cur = data_start
    for name, dims, tt, _src, size in order:
        offsets[name] = cur - data_start
        cur += size
        cur = (cur + ALIGN - 1) // ALIGN * ALIGN
    offsets[ple_name] = cur - data_start
    cur += ple_new
    return dict(kvs=kvs, order=order, offsets=offsets, data_start=data_start,
                ple_new=ple_new, ple_dims=ple[1], ple_bytes=ple_bytes, total=cur + ALIGN)


def cmd_verify(base: GGUF, mtp: GGUF, produced_path: str) -> int:
    plan_ = plan(base, mtp)
    prod = GGUF(produced_path)
    expected = {n: s for (n, _d, _t, _o, s) in plan_["order"]}
    expected["per_layer_token_embd.weight"] = plan_["ple_new"]
    got = prod.sizes
    ok = True

    missing = set(expected) - set(got)
    extra = set(got) - set(expected)
    if missing:
        print(f"  [FAIL] 产物缺少 {len(missing)} 个张量，例如 {sorted(missing)[:4]}")
        ok = False
    if extra:
        print(f"  [FAIL] 产物多出 {len(extra)} 个张量，例如 {sorted(extra)[:4]}")
        ok = False

    bad = []
    for n in expected:
        if n not in got:
            continue
        e, g = expected[n], got[n]
        if e == g or (g >= e and g - e <= 64):
            continue
        bad.append(n)
    if bad:
        for n in bad[:4]:
            print(f"  [FAIL] {n}: 期望 {expected[n]} B，实际 {got[n]} B")
        ok = False

    if prod.size != plan_["total"]:
        print(f"  [FAIL] 文件大小 {prod.size} != 期望 {plan_['total']}")
        ok = False
    for (name, _d, _t, off) in prod.tensors:
        if off % ALIGN:
            print(f"  [FAIL] {name} 的 offset {off} 未按 {ALIGN} 对齐")
            ok = False
            break
    if ok:
        print(f"  [ OK ] 张量集合与大小一致：{len(expected)} 个张量；"
              f"数据段起点 {prod.data_start}；文件 {prod.size} B（尾部留 {ALIGN} B）")

    kv = {k: raw for k, _t, raw in prod.kvs}
    bc = struct.unpack("<I", kv.get("qwen4exp.block_count", b"\0\0\0\0"))[0]
    nl = struct.unpack("<I", kv["qwen4exp.nextn_predict_layers"])[0] if "qwen4exp.nextn_predict_layers" in kv else None
    print(f"  产物元数据: block_count={bc} nextn_predict_layers={nl} tensors={prod.n_tensors}")
    if not (bc == 41 and nl == 1):
        print("  [FAIL] 元数据不符合引擎要求")
        ok = False
    return 0 if ok else 1


def cmd_build(base: GGUF, mtp: GGUF, out_path: str) -> int:
    plan_ = plan(base, mtp)
    ple_name = "per_layer_token_embd.weight"
    tmp_ple = out_path + ".ple_q8.tmp"
    if os.path.exists(tmp_ple) and os.path.getsize(tmp_ple) == plan_["ple_new"]:
        print(f" 复用已转换的 PLE: {tmp_ple}")
    else:
        print(" 转换 PLE: Q5_0 -> Q8_0 ...")
        src_off = next(o for (n, _d, _t, o) in base.tensors if n == ple_name)
        got = q5_0_to_q8_0(base.path, base.data_start, src_off, plan_["ple_bytes"], tmp_ple)
        if got != plan_["ple_new"]:
            raise SystemExit("PLE conversion size mismatch")

    with open(out_path, "wb") as out:
        out.write(GGUF_MAGIC)
        out.write(struct.pack("<I", base.version))
        out.write(struct.pack("<QQ", len(plan_["order"]) + 1, len(plan_["kvs"])))
        for b in plan_["kvs"]:
            out.write(b)
        for name, dims, tt, _src, _size in plan_["order"]:
            out.write(info_bytes(name, dims, tt, plan_["offsets"][name]))
        out.write(info_bytes(ple_name, plan_["ple_dims"], 8, plan_["offsets"][ple_name]))
        out.write(b"\0" * (plan_["data_start"] - out.tell()))

        with open(base.path, "rb") as src:
            for name, _dims, _tt, src_off, size in plan_["order"]:
                if name.startswith("blk.40."):
                    continue
                _copy(src, base.data_start + src_off, size, out)
                out.write(b"\0" * (((size + ALIGN - 1) // ALIGN * ALIGN) - size))
        with open(mtp.path, "rb") as src:
            for name, _dims, _tt, src_off, size in plan_["order"]:
                if not name.startswith("blk.40."):
                    continue
                _copy(src, src_off, size, out)
                out.write(b"\0" * (((size + ALIGN - 1) // ALIGN * ALIGN) - size))
        with open(tmp_ple, "rb") as pf:
            _copy(pf, 0, plan_["ple_new"], out)
        out.write(b"\0" * ALIGN)
    os.unlink(tmp_ple)
    print(f" 写出 {out_path}: {os.path.getsize(out_path)} 字节")
    return 0


def _copy(src, offset: int, size: int, out) -> None:
    src.seek(offset)
    left = size
    while left:
        chunk = src.read(min(64 << 20, left))
        if not chunk:
            raise SystemExit("unexpected EOF while copying tensor data")
        out.write(chunk)
        left -= len(chunk)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("base", help="Heretic base GGUF (40 blocks, Q5_0 PLE)")
    ap.add_argument("mtp", help="MTP GGUF with blk.40.* tensors")
    ap.add_argument("out", help="output GGUF, or the produced file with --verify")
    ap.add_argument("--verify", action="store_true", help="只校验 out，不写文件")
    a = ap.parse_args()
    base = GGUF(a.base)
    mtp = GGUF(a.mtp)
    print(f" 基座: {base.n_tensors} 张量 / {len(base.kvs)} KV / {base.size} B")
    print(f" MTP : {mtp.n_tensors} 张量 / {mtp.size} B")
    return cmd_verify(base, mtp, a.out) if a.verify else cmd_build(base, mtp, a.out)


if __name__ == "__main__":
    sys.exit(main())
