# Qwen4-35B-A3B on 2× Tesla P100 — engineering notes

> Running **Qwen4-35B-A3B** (35B MoE, 3B active, 1M native context) on a consumer B660 board
> with only **31 GB of RAM**, as a single-node service with **512K context**, **image input**
> and **uncensored weights** — plus a full record of what worked, what did not, and why.
>
> Every number here was measured on one machine. **No model weights are distributed in this repository.**

Chinese original: [README.md](README.md)

---

## 0. At a glance

| Item | Result |
|---|---|
| Production | Scream-P100 `strata-split-2` (MODEL=q35) + **self-built 41-block Heretic GGUF (42.2 GB)** |
| Context | **512K** (524288), int8 KV with exact pages (`FNX_KV_CTX_EXACT=1`) |
| Measured | prefill **1384 / 1660 / 1638 tok/s**, decode **151 / 152 / 131 tok/s** (4K / 32K / 135K, median of 3) |
| Vision | yes (Strata vision, CPU encoder) |
| Uncensored | Heretic weights merged locally |
| 2-GPU P2P | **not usable on this board** (the PCH does not forward peer TLPs between its root ports — see [docs/05](docs/05-p2p-investigation.md)) |
| Alternative q4e | author's new engine; runs here via `Q4E_XCHG=host`, ~93 tok/s decode / ~1017 tok/s prefill at 128K |

---

## 1. The machine

| Item | Value |
|---|---|
| Motherboard | ASUS B660 PRO MAX PLUS OC (single PCH) |
| CPU | 16 threads (Alder Lake-S) |
| RAM | **31.17 GiB** — the binding constraint for everything |
| GPUs | 2× Tesla P100 16 GB (sm_60, x4 Gen3 links) + RTX 3050 (used by other services) |
| Storage | NVMe 433 GB; `/data` is a mechanical RAID1 (~60 MB/s cold reads) |
| OS | Debian 13, kernel 6.12, NVIDIA 580, CUDA 12.9 |

Topology (decisive):

```
00:01.0 [01] ── RTX 3050            (CPU PEG)
00:1a.0 [03] ── P100                (PCH root port, x4 Gen3)
00:1c.4 [06] ── P100                (PCH root port, x4 Gen3)
```

---

## 2. Three main results

### 2.1 Uncensored weights: turning a Heretic GGUF into the 41-block layout

The engine requires `block_count == 41`, `nextn_predict_layers == 1`, and a PLE table of type
IQ4_NL or Q8_0. The off-the-shelf Heretic IQ4_XS has 40 blocks and a Q5_0 PLE.
[`scripts/merge_heretic_mtp.py`](scripts/merge_heretic_mtp.py) does the conversion:

1. appends the **30 `blk.40.*` tensors** from the MTP GGUF (the two other same-named tensors must be excluded);
2. sets `block_count = 41` and adds `nextn_predict_layers = 1`;
3. converts `per_layer_token_embd.weight` **Q5_0 → Q8_0** (20.5 GB);
4. rewrites the file with tensor offsets **relative to the data section** and 32 B of tail padding.

The result is 42.2 GB. `--verify` mode was validated against the produced file
(912 tensors, data section at 11007136, file size 42173788864 B). Details: [docs/03](docs/03-heretic-merged-gguf.md).

### 2.2 512K context through exact int8 KV pages

By default KV pages are sized in **f16 bytes**, so int8 only fills half of each page and 512K does not fit.
`FNX_KV_CTX_EXACT=1` allocates exact int8 pages: **6.7 KB per position**, 512K of KV costs
**3346 MiB per card** (3482 measured, 311 MiB left). A/B against 256K: prefill unchanged (32K identical),
decode **+14%…+33%**. Details: [docs/04](docs/04-kv-context-exact.md).

### 2.3 2-GPU P2P: from "nominally OK" to "provably broken"

`nvidia-smi topo -p2p rw` says **OK** and `cudaDeviceCanAccessPeer` is 1 in both directions, yet
`cudaMemcpyPeer`, kernel stores to the peer, and `cudaMemcpyAsync` all **return success with 0% of the
data arriving**. The evidence chain (DMAR fault pointing at the peer BAR0, `iommu=pt` no effect,
clearing ACS bits no effect, `NVreg_DmaRemapPeerMmio=0` no effect, no driver errors at all) leads to:
**this B660's PCH does not forward peer TLPs between its own root ports.**

Reproducer: [`scripts/p2p_probe.cu`](scripts/p2p_probe.cu); analysis: [docs/05](docs/05-p2p-investigation.md).

---

## 3. Layout

```
README.md               Chinese original
README.en.md            this file
THIRD_PARTY.md          third-party components, versions, licenses
docs/                  01 hardware … 09 lessons
scripts/               merge / p2p probe / benchmark
configs/               sanitized profile, systemd unit, DSH snippet
```

---

## 4. Shortest reproduction

```bash
# 1) merge Heretic into the 41-block layout (~10 min, 42.2 GB output)
python3 scripts/merge_heretic_mtp.py \
  Qwen4-35B-A3B-Heretic-IQ4_XS.gguf \
  mtp-Qwen4-35B-A3B-Heretic-Q8_0.gguf \
  Qwen4-35B-A3B-Heretic-41-q8ple.gguf

# 2) verify the layout (optional)
python3 scripts/merge_heretic_mtp.py base.gguf mtp.gguf produced.gguf --verify

# 3) start the server with configs/profile-iq4-512k-exact.json (paths adjusted)
```

---

## 5. Scope

- **No weights are shipped**: fetch every GGUF/mmproj/MTP file from its upstream repository (see [THIRD_PARTY.md](THIRD_PARTY.md)).
- **Single-machine measurements**: a different board (GPU on CPU lanes, or behind a PLX switch) can behave completely differently.
- **Sanitized paths**: `/home/yu`, LAN IPs and credentials in the configs are placeholders.
- Our text and scripts are **MITNC-1.0** (see [LICENSE](LICENSE)); third-party components keep their own licenses.

---

## 6. Credits

Scream-P100 (Megla123, MIT) · Strata (Niko1221, MIT) · sFNX (John Fink, MIT) ·
llama.cpp / ggml (MIT) · Unsloth and synthetic0x for quantized / Heretic Qwen4 weights ·
Alibaba Qwen for the base model. Versions, links and licenses: [THIRD_PARTY.md](THIRD_PARTY.md).
