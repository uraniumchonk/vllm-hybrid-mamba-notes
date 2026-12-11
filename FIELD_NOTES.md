# Hybrid Mamba/GDN + MTP + prefix cache + LMCache

> **Historical.** These notes cover vLLM 0.25–0.28 and LMCache 0.5.1–0.5.4 (last updated
> 2026-09-11). The current stack and its numbers are in [README.md](README.md).

Field notes from a working home-lab serving stack.
Last updated: 2026-09-11 (written for vLLM 0.28.0 + #54165 + #50885 + LMCache).

2026-11-28: production is vLLM 0.33.0 patch set v2 (v1's E003, E005, E006a/b/c, E031,
plus E042–E047, E052, E053, and the ten switches) with LMCache 0.5.6 (E014, E030, E033,
E034), since 17:14 that day. Hardware since 2026-11-17 is a Ryzen 9 5900X with GPU0/1 at
a 300 W limit. Measurements in this file are from the earlier machine (Ryzen 5 5600,
GPUs at 250 W) unless a line gives another date. The two periods are not a software comparison.

2026-12-05: the live model is Qwen4-35B-A3B on vLLM PR #71659 with our patches (README,
section Qwen4-35B-A3B). Its bring-up notes are [§11b](#11b-qwen4-35b-a3b-bring-up-on-2-rtx-3090-2026-12-04-to-2026-12-05).

2026-12-11: the live stack is v2 (sampled MTP drafts with block verification, 11 new switches,
a scheduler guard). What the v2 work found is [§11c](#11c-qwen4-35b-a3b-v2-drafting-kernels-and-a-scheduler-race-2026-12-08-to-2026-12-11).

2026-12-12: the live stack is v2.1 since 06:18: v2 plus the guard completion of §11c, a split-K
tile table for the QSA attention kernel on sm_86, a fitted correction folded into the draft
lm_head, and LMCache L1 24 GiB instead of 48 (README, section Qwen4-35B-A3B).

This is not an upstream design doc. It is what we measured, what
broke, and which GitHub issues match. Numbers below are from the
machine of that date unless marked otherwise.

**One-line rule (old):** MTP + prefix-cache hit + LMCache on a hybrid
Mamba/GDN model is the perfect storm. It looks fast until a later
turn or another agent reuses the shared prefix, then output becomes
garbage while draft acceptance can sit at 100%.

**One-line rule (2026-08-28):** vLLM 0.28.0 + DFlash2 + LMCache
retrieve is **clean** after a local port of #54165 (DFlash is not
EAGLE for mamba `last_cache_position`). Decode speed matches 0.27.1
only after a local port of #50885 (FlashInfer native FULL graphs
under spec). Stock 0.28.0 has both bugs. The 8/21 “second bug”
(multi-session near-degrade after #4253) **is** #53505.

**One-line rule (2026-08-21):** LMCache 0.5.4rc5 no longer SEGVs.
Stock 0.5.4rc5 still full-salads without #4253. After #4253, long
multi-session switch still near-degraded — that leftover needed
#54165, not more layout patches.

**One-line rule (2026-08-19):** DFlash2 + GPU prefix-cache hit on
vLLM 0.27.1 **without LMCache** is clean.

---

## 1. Hardware and software we actually ran

| Piece | Value |
|-------|--------|
| GPUs | 2× RTX 3090 24 GB, tensor parallel 2, P2P on (PCIe switch) |
| Extra GPUs | 2× RTX 3080 20 GB (not used by the LLM) |
| Model | Qwen3.8-27B-AWQ-INT4 (HuggingFace architecture `Qwen3_5ForConditionalGeneration`) |
| Layout | Hybrid: ~48 Gated-DeltaNet layers + 16 full-attention layers |
| Official `mamba_ssm_dtype` in `config.json` | `float32` |
| Serving | vLLM OpenAI server behind llama-swap |
| Attention backend | FlashInfer |
| KV connector | `LMCacheMPConnector`, `kv_role=kv_both` |

### Stack that stays up (as of 2026-08)

| Component | Version | Notes |
|-----------|---------|--------|
| vLLM | **0.25.1** | Hybrid align-mode prefix cache works |
| LMCache | **0.5.1** | Multiprocess server, L1 RAM + L2 disk |
| torch | 2.11.0+cu130 | |
| flashinfer | 0.6.13 + jit-cache 0.6.14+cu130 | Set `FLASHINFER_DISABLE_VERSION_CHECK=1` |
| MTP | **off** | Pulled 2026-08-19 after live agent-switch corruption |
| Prefix cache | on | `--enable-prefix-caching` |
| Chunked prefill | on | |
| `mamba-cache-mode` | `align` | Required for GDN + LMCache |
| `--block-size` | 800 | Attention and mamba both resolve to 800 without MTP |
| `--max-num-batched-tokens` | 1536 | Must satisfy `block_size ≤ x < 2 * block_size` when LMCache is on |
| `--kv-cache-dtype` | fp8 | |
| `--mamba-ssm-cache-dtype` | bfloat16 | Overrides official fp32 so block 800 is legal |
| `--max-model-len` | 256k | |
| `--max-num-seqs` | 16 | |

### Stack that stays up with spec decode (2026-08-19)

| Component | Version | Notes |
|-----------|---------|--------|
| vLLM | **0.27.1** + patches | Patched with DFlash2 (#52816+#52883) and DSpark MRv2 fallback (#52460); contains MTP prefix-cache fix #51113 |
| LMCache | **off** | Not used in this combo |
| torch | 2.13.0+cu130 | |
| flashinfer | 0.6.16.post3 + jit-cache | |
| Spec decode | **DFlash2** (method=dflash, 7 tokens) | Draft: `incoai/Qwen3.8-27B-DFlash2` (arch `DFlash2DraftModel`, 3.85 GB) |
| Prefix cache | on | `--enable-prefix-caching` |
| `mamba-cache-mode` | `align` | |
| `--block-size` | 1600 | Spec decode inflates mamba page from 800 to 1600 |
| `--max-num-batched-tokens` | 2048 | Satisfies `1600 ≤ x < 3200` |
| `--kv-cache-dtype` | fp8 | |
| `--mamba-ssm-cache-dtype` | bfloat16 | |
| `--gpu-memory-utilization` | 0.88 | DSpark/DFlash2 draft eats extra VRAM; 0.94 OOMs (marlin workspace) |

Also works in the same stack: MTP (method=mtp, 3 tokens, built-in
head) and DSpark (method=dspark, 7 tokens, `draft_sample_method:
probabilistic`, draft at `RadixArk/Qwen3.8-27B-DSpark` with
architectures fixed to `Qwen3DSparkModel`). MTP/DSpark hit-path
synthetic bench was clean too, but DFlash2 is the one with
acceptance + per-position numbers we trust.

### Stack that stays up: 0.28.0 + LMCache + DFlash2 (2026-08-28)

| Component | Version | Notes |
|-----------|---------|--------|
| vLLM | **0.28.0** + ports | #52816/#52883 in-tree. Local: #54165, #50885, `_dense_kv_rows()` |
| LMCache | **0.5.4rc5** | `LMCacheMPConnector`, `kv_both`, chunk 1600. Do **not** pass `--kv-offloading-*` (0.28 silently overrides the connector) |
| flashinfer | 0.6.16.post3 | Has `q_len_per_req`; 0.28.0 never advertised UNIFORM_BATCH |
| Spec | **DFlash2-W4A16-GPTQ**, K=7 | Packed draft needs `_dense_kv_rows()` |
| `--block-size` / chunk / batched | 1600 / 1600 / 2048 | Force `--mamba-ssm-cache-dtype bfloat16` or block becomes 3200 |
| `--gpu-memory-utilization` | **0.84** | FULL decode graphs OOM at 0.88 on 2×24 GB + 256k |

**#54165:** `use_eagle()` includes dflash, so 0.28 backs `last_cache_position` by one mamba block and marks every offload group eagle. DFlash must not do that. Retrieve hit → 100% salad (#53505). After the port: retrieve-ON CLEAN; 3-session chat soak 360/360; native offload store non-zero. **#48375 is not sufficient** (short cell only).

**#50885:** FlashInfer+spec dropped FULL→PIECEWISE on sm_86. typev2 n=1 ITL 29→44 ms; code 246→129. After the port (FULL + PIECEWISE prefill):

| type | 0.27.1 W4 | 0.28 PIECEWISE W4 | 0.28 FULL+#54165 W4 |
|------|-----------|-------------------|---------------------|
| code | 246 | 129 | **268** |
| mixed | 91 | 59 | **97** |
| prose | 72 | 45 | **76** |
| realjob | 162 | — | **165** |
| chitchat | 62 | — | **67** |

W4 accept: code 80.8%, mixed 24.3%, realjob 34.0%, prose 14.5%, chitchat 12.4%.

### Stack that does **not** stay up (tried 2026-08-18)

| Component | Version | Result |
|-----------|---------|--------|
| vLLM | 0.27.1 | Needs LMCache ≥ 0.5.3 |
| LMCache | 0.5.1 / 0.5.2 | Will not even start on 0.27.1 |
| LMCache | 0.5.3 | Starts, then store-path `cudaMemcpy` errors and a process SEGV |
| MTP | on, 3 tokens | Fast on structured output; corrupts on prefix-hit agent turns |

vLLM 0.27.1 + LMCache 0.5.3 also had a separate FlashInfer / JIT
regression on this box (we rolled the whole stack back). That is
orthogonal to the hybrid-cache bugs below.

### Stack tried 2026-08-21 (LMCache 0.5.4rc5)

| Component | Version | Result |
|-----------|---------|--------|
| vLLM | 0.27.1 + DFlash2 patches | Starts |
| LMCache | **0.5.4rc5** stock | No SEGV. FlashInfer + block 1600 **full-salads** on hit. Startup: `{'mamba-unified-view': 48}` only. Draft accept 15% → **0%** on hit; target text is garbage (not bad drafts getting accepted). |
| LMCache | 0.5.4rc5 + local #4253-shaped `kv_cache_group_edits.py` | Salad gone on single-prefix round-trip. Fingerprint: `{'mamba-unified-view': 48, 'subpaged-attention-view': 21}` (21 = 16 attn + DFlash draft). Same prompt twice: 1389ms / 567ms, both coherent. |
| Same patched combo | long multi-session switch | **Near-degrades** (sticky reasoning, not full salad). Second bug: MP retrieve / hybrid group alignment. Not daily. |

#4253 upstream: still open, zero human reviews, last activity 2026-08-17.
ApostaC could not repro on H200 FlashAttention (no 1600→64 split).
Do not hold #4253 for the leftover retrieve bug.

---

## 2. Feature cheat sheet

| Knob | What it does | Safe with hybrid GDN? |
|------|----------------|------------------------|
| Prefix cache | Hash token blocks, reuse KV | Yes, on 0.25.1 + align mode, **without MTP** |
| LMCache | Offload those blocks to RAM/disk, restore later | Yes on **0.25.1 + 0.5.1**. 0.27.1 needs ≥ 0.5.3 to start; 0.5.3 SEGVs; 0.5.4rc5 lives but FlashInfer+1600 salads until #4253-shaped edit; long-session retrieve still near-degrades. |
| MTP / EAGLE-style spec decode | Draft N tokens from a colocated MTP head, verify | Fast when cold / unique prompt. **Unsafe** with prefix hit + LMCache |
| `mamba-cache-mode=align` | Snapshot recurrent state only at block boundaries | Required for GDN + prefix cache / LMCache |
| `mamba-cache-mode=all` | Snapshot every `i * block_size` | Not the LMCache-validated combo; DSpark+MRv2 also crashes here |
| `--prefix-match-unit N` | Finer-than-block hits (0.27.x) | We saw occasional misalignment with LMCache and removed it |
| KV fp8 | Smaller attention pages | Works. Does **not** cause the MTP salad. |
| Mamba state bf16 vs fp32 | Page size / block-size math | Precision tweak. Does **not** fix poisoned slots. |

2026-11-13, vLLM 0.33.0: production sets `--prefix-match-unit 64` together with E031.
The `--prefix-match-unit N` row above is the 0.27.x observation. It is not a verdict on 0.33.0.

### Hybrid block-size constraint (do not skip)

vLLM forces attention page ≥ mamba page. Official GDN temporal state
is fp32, which often pushes the aligned attention block to ~1600.
We force `--mamba-ssm-cache-dtype bfloat16` so `--block-size 800`
sticks.

With LMCache on vLLM 0.25.1:

```
block_size ≤ max_num_batched_tokens < 2 * block_size
```

Practical pick: `2 * block_size - 1`, then snap to a nearby 2^n or
1.5×2^n if your kernels care. We use 1536 for block 800.

Turning MTP **on** grows the conv state (`num_spec` extra steps).
On this model the scheduler then lifts attention `block_size` from
800 to **1600**. `max-num-batched-tokens` must rise with it (we used
2048). Forget that and the engine asserts at startup:

```
In Mamba cache align mode, block_size (1600) must be <= max_num_batched_tokens (1536).
```

LMCache `chunk-size` must be an integer multiple of the vLLM block
size. We keep chunk 1600 (`1600 % 800 == 0`, also fine for 1600).

---

## 3. Compatibility matrix

Read rows as "can we leave this combination running for real traffic".

| vLLM | LMCache | Prefix cache | Spec | Result |
|------|---------|--------------|-----|--------|
| **0.28.0 + #54165 + #50885** | **0.5.4rc5** | on | **DFlash2 K=7** | **Stable (2026-08-28).** Retrieve-ON + 360 agent turns clean. typev2 ≈ 0.27.1. |
| 0.28.0 stock | 0.5.4 / 0.5.5 | on | DFlash2 | **#53505.** First retrieve hit = U+FFFD salad. Native offload store = 0. |
| 0.28.0 stock | off | on | DFlash2 | Not salad; FlashInfer spec → PIECEWISE; code/mixed −35–50%. |
| **0.25.1** | **0.5.1** | on | **off** | **Stable.** Previous no-spec production. |
| **0.27.1** | **off** | on | **DFlash2** | **Stable on the hit path (2026-08-19).** First spec-decode combo that survives shared-prefix reuse. |
| **0.27.1** | **off** | on | MTP / DSpark | Synthetic hit-path bench clean; acceptance numbers not captured for these two (script bug). Use align mode for DSpark. |
| 0.25.1 | 0.5.1 | on | MTP on | Starts. Type-bench looks great. Later prefix-hit turns can emit garbage with **100% draft accept**. |
| 0.25.1 | off | on | MTP on | Still the EAGLE-on-Mamba scheduler bug. Safer than LMCache (no unaligned external tokens) but not clean. |
| 0.25.1 | 0.5.1 | **off** | MTP on | MTP can work. You give up prefix TTFT. |
| 0.25.1 | 0.5.3 | — | — | Pointless: 0.5.3 is for the new mamba page format. |
| 0.27.1 | 0.5.1 / 0.5.2 | on | any | **Hard fail at register_kv_caches.** Adapter still expects `[conv_state, ssm_state]`; 0.27.1 registers one padded tensor. |
| 0.27.1 | 0.5.3 | on | off | Starts. Then `cudaMemcpy error 1` storms and a **SEGV** of the LMCache process. |
| 0.27.1 | 0.5.3 | on | MTP on | MTP poisoning is *fixed* upstream (#51113 / #47861 landed). You still eat the 0.5.3 SEGV and DSpark/MRv2 issues. |
| 0.27.1 | **0.5.4rc5 stock** | on | DFlash2 | Starts. No SEGV. **Full salad** on LMCache hit (FlashInfer 1600 paged as 64; `subpaged-attention-view` absent). |
| 0.27.1 | **0.5.4rc5 + #4253-shaped patch** | on | DFlash2 | Single-prefix hit clean. Long multi-session switch still near-degrades. **Not daily.** |
| 0.26.x | 0.5.2 / 0.5.3.dev | on | any | Silent multilingual salad on shared-prefix hits for hybrid + FlashInfer. [LMCache#4247](https://github.com/LMCache/LMCache/issues/4247). |

Daily is 0.28.0 + #54165 + #50885 + LMCache 0.5.4rc5. Stock 0.28.0
is not that. The 8/21 leftover after #4253 **is** #53505.

---

## 4. Symptom lookup

Match what you see, then jump.

| What you see | When | Likely cause | Do this |
|--------------|------|--------------|---------|
| Engine exits at startup: `expected a Mamba [conv_state, ssm_state] tensor list, got Tensor` | 0.27.1 + LMCache ≤ 0.5.2 | Old adapter vs fused mamba page | Pair 0.27.1 only with ≥ 0.5.3, **or** stay on 0.25.1 + 0.5.1 |
| Engine exits: `block_size (1600) must be <= max_num_batched_tokens` | MTP just enabled | MTP inflates mamba page; block jumped | Raise `--max-num-batched-tokens` to `< 2 * new_block` (e.g. 2048) |
| Engine exits: `max_num_batched_tokens` vs `2 * block_size` ValueError | LMCache + hybrid | Align-mode snapshot invariant | Set `block ≤ batched < 2*block` |
| `cudaMemcpy failed with error code 1` in `lmcache_memcpy_async_d2h`, then **SEGV** of the LMCache daemon | 0.5.3 + hybrid + `kv_both` + engine-driven transfer | Staging pointer treated as the wrong device / invalid async D2H range. Partial-chunk path is lethal. | 0.5.4rc5 stops the SEGV. Do not "tune L1" as the fix. |
| Same `cudaMemcpy error 1` bursts under high concurrency, service stays up | 0.5.1 | Async D2H vs block reuse race | Usually drop-that-chunk only. Watch, don't panic. |
| First turn fine, second turn / other agent is token salad, `<\|tool_call\|>` leak, or a single-digit loop | MTP + prefix hit | Recurrent state snapshot does not match the hash (EAGLE peek-and-drop applied to Mamba) | Disable MTP **or** disable prefix cache/LMCache |
| Draft acceptance **→ 0%**, output garbage | MTP + prefix hit, older write-up | Draft and target disagree after a poisoned restore | Same as above |
| Draft acceptance **→ 100%**, output is all `0` / repeated junk | MTP + prefix hit after a long shared system prompt (agent switch) | Draft and target **agree** because they share the same poisoned GDN state | Same as above. Restart flushes GPU slots; L2 may still hold the bad prefix. |
| Short unique prompts are brilliant (150+ tok/s numeric) | MTP on, cold / anti-cache | MTP is doing its job | Not a counter-example. The bug is on the **hit** path. |
| Thinking eats `max_tokens`, content empty | MTP + long agent turn | Same poisoning, or reasoning loop | Disable MTP for agent workloads |
| TTFT did not improve after a vLLM upgrade | Any | Stale `~/.cache/vllm/modelinfos/` | Delete modelinfos + torch_compile + triton caches |
| OOM killer loops on the LMCache process | L1 54 GB + another fat GPU job | RAM accounting, not a KV bug | Shrink `--l1-size-gb` or don't co-locate |
| Full multilingual salad on 2nd request; draft accept → 0%; no exception | 0.27.1 + stock 0.5.4rc5 + FlashInfer + block 1600 | `_SubpagedAttentionViewEdit` still requires `ndim == 5`; rank-4 fused KV never matches. Attention stays paged at 64. | Local #4253-shaped edit. Startup must show `subpaged-attention-view`. |
| `KV cache group edits applied: {'mamba-unified-view': 48}` only | Same | Attention edit did not fire | Same |
| Single-prefix hit OK; long session switch is sticky / near-garbage | 0.5.4rc5 + #4253-shaped patch | Second bug: MP retrieve / hybrid group alignment (last chunk / ext>0) | Daily: LMCache off. Do not patch `kv_cache_group_edits.py` further. |

Two faces of the same MTP bug:

1. **0% accept** — draft is wrong, target is still somewhat sane.
2. **100% accept + zeros** — both heads read the same bad recurrent
   snapshot, so verify is a green light on garbage.

We hit (2) in production on 2026-08-19 after several healthy
multi-turn sessions, then switching to another agent that reused the
long shared prefix.

---

## 5. Why MTP + cache hit is the perfect storm

### Invariant (align mode)

Mamba/GDN block-table slot `p` must hold the recurrent state **after
exactly `(p + 1) * block_size` tokens**. That snapshot cannot be
rewound like a token-KV block.

### What EAGLE / MTP does to the KV side

Spec decode peeks one extra block, then drops it
(`drop_eagle_block`). That is legal for attention KV.

### What went wrong

vLLM applied the same peek-and-drop to the **Mamba group**. The
draft tower has no mamba layers, so the finder never drops, hit
length overruns, and/or a mid-block prefill chunk is hashed as a
boundary snapshot.

Concurrent prefills share the token budget. One request stops at
e.g. `state@364`. A later chunk crosses the block boundary and
publishes that same slot as `state@1600`. Every later request that
restores that hash silently loads a truncated state.

A **single** request is accidentally safe (low slots are null and
skipped). That is why unit benches and "reply OK" scripts stay
green, and why the first session looks fine.

LMCache makes it worse:

- It is the "unaligned externally computed tokens" path called out
  in [vLLM#51113](https://github.com/vllm-project/vllm/pull/51113).
- A poisoned slot that reaches L2 survives process restart.
- Finer `prefix-match-unit` (0.27.x) multiplies mid-block edges.

### Upstream fixes (vLLM)

| ID | What | In 0.25.1 | In 0.27.1 |
|----|------|-----------|-----------|
| [vLLM#47861](https://github.com/vllm-project/vllm/pull/47861) | Do not EAGLE-drop MambaSpec; align non-final prefill chunks | **Missing** (0.25.1-shaped patch exists, we tried a local backport) | Present |
| [vLLM#51113](https://github.com/vllm-project/vllm/pull/51113) | Same invariant, re-derived after later scheduler refactors; also stops unaligned resume | Missing (function shape differs) | Merged 2026-08-06 |
| [vLLM#52317](https://github.com/vllm-project/vllm/issues/52317) | DSpark + `mamba_cache_mode=all` crashes on Model Runner V2 | N/A (V1) | Open |

A local 0.25.1 backport of #47861 did **not** stop the 100%-accept
zero loop on a real agent-switch prefix. The 0.27.1-only half
(unaligned resume / LMCache external tokens) is still missing.

### Changing dtypes will not save you

We considered `--mamba-ssm-cache-dtype float32` and
`--kv-cache-dtype bf16`.

- Official temporal state is already fp32 in the model config.
  We only overrode it to bf16 for block-size math.
- The failure is a **wrong snapshot bound to a hash**, not rounding
  noise. FP8 / AWQ-INT4 / W8A16 all hit the same MTP+prefix bug
  ([vLLM#36872](https://github.com/vllm-project/vllm/issues/36872)
  and our own 2026-08-15 runs).
- bf16 KV roughly halves token capacity. Costly, off-target.

---

## 6. Why LMCache 0.5.3 dies

0.5.3 (2026-08-05) is the first release that understands vLLM
0.26/0.27's **fused mamba page** (`conv|ssm|pad` in one tensor).
That is why 0.5.1 cannot start on 0.27.1, and why 0.5.3 is the
only candidate if you upgrade vLLM.

The new engine-driven transfer path is also where it dies.

Our 2026-08-18 journal (LMCache 0.5.3, hybrid, `kv_both`):

1. Stores start failing: `RuntimeError: cudaMemcpy failed with error code 1` at `lmcache_memcpy_async_d2h`.
2. Prefetch still works, so the daemon stays up for tens of minutes.
3. Process SIGSEGV (`status=11`). systemd restarts it. vLLM drops
   with it.

Same box on 0.5.1: zero store errors for a full day.

Matching upstream (still **open** as of 2026-08-19):

| Issue / PR | State | What it is |
|------------|-------|------------|
| [LMCache#4155](https://github.com/LMCache/LMCache/issues/4155) | open | Whole server SIGSEGV on **partial-chunk** transfers. Fallback wraps a CUDA staging `data_ptr()` as a CPU tensor. Full loads accidentally work (contiguous + UVA). Partial loads AVX2-copy a device pointer and die. |
| [LMCache#4288](https://github.com/LMCache/LMCache/pull/4288) | open, unmerged | Validate async memcpy host ranges before launch. |
| [LMCache#4575](https://github.com/LMCache/LMCache/pull/4575) | open, unmerged | Rebuild LMCache object pointers on the device they actually live on. |
| [LMCache#4154](https://github.com/LMCache/LMCache/issues/4154) | closed | Native transfer kernels `CUDA invalid argument` on mixed-format KV (MiniMax-M3). Fallback "works" and then hits #4155. |
| [LMCache#4247](https://github.com/LMCache/LMCache/issues/4247) | open | Silent salad on shared-prefix hybrid under vLLM 0.26 + FlashInfer. |
| [LMCache#4253](https://github.com/LMCache/LMCache/pull/4253) | open | Fix for #4247 (fused KV layout in group edits). Comment on 2026-08-17 still asking for a merge. |

0.5.4 is only rc1–rc4. Nightlies exist. Neither is a tagged
"this SEGV is gone" release. Until #4155 lands in a stable tag,
**do not** pair 0.27.1 with 0.5.3 in production.

---

## 7. Numbers (2026-08-19, 0.25.1, INT4, TP2 3090)

MTP **on**, 3 speculative tokens, same prompts as 2026-08-18.
Anti-cache nonce. `max_tokens=256`.

| type | n | AGG tok/s | avg decode | MTP accept |
|------|--:|----------:|-----------:|-----------:|
| numeric | 1 | 148.5 | 156.4 | 99.2% |
| numeric | 8 | 730.1 | 106.6 | 99.2% |
| code | 1 | 126.3 | 143.1 | 87.8% |
| code | 8 | 522.4 | 100.2 | 87.8% |
| prose | 1 | 89.2 | 92.3 | 46.0% |
| prose | 8 | 432.6 | 63.2 | 46.0% |
| mixed | 1 | 93.6 | 97.8 | 54.3% |
| mixed | 8 | 478.2 | 70.8 | 54.3% |

Within a few percent of the 2026-08-18 MTP run. Structured output
loves MTP. Natural-language prose does not. These benches use
**unique** prefixes, so they do **not** exercise the poison path.

Prefill, MTP still on, unique prefix, first call = cold, second =
hot (LMCache + GPU prefix):

| prompt tokens | cold TTFT | cold tok/s | hot TTFT | hot tok/s |
|--------------:|----------:|-----------:|---------:|----------:|
| 648 | 0.373 s | 1737 | 0.372 s | 1740 |
| 2397 | 1.274 s | 1881 | 0.453 s | 5287 |
| 9358 | 4.987 s | 1877 | 0.796 s | 11752 |
| 18801 | 10.323 s | 1821 | 0.759 s | 24781 |
| 37525 | 22.437 s | 1672 | 0.576 s | 65160 |

648 tok hot == cold because attention block was 1600 under MTP:
nothing below one block can hit. 2k+ hot TTFT is real cache, not
magic FLOPs. Do not calibrate and then call the next request
"cold" — the calibrate write is already in L1/L2.

Without MTP, decode on this box sits around 65 tok/s class for
general traffic. MTP's 95–156 tok/s is real. We still pulled it,
because agent prefix-hits are the default workload here.

## 7b. Numbers (2026-08-19, 0.27.1, INT4, TP2 3090, DFlash2, no LMCache)

DFlash2 drafter (7 draft tokens) on the same AWQ-INT4 target, prefix
cache ON, align mode, block 1600. Two runs: full prefix-hit repro
(8 shared-prefix turns + 4 unique-prefix control) and a 5-turn
acceptance-only run.

| Metric | Value |
|--------|-------|
| Hit-path garbage turns | 0 / 8 shared + 0 / 4 control |
| Acceptance (5-turn run) | 0.50 / 0.886 / 0.518 / 0.857 / 0.886, mean **0.729** |
| Overall (full run, cumulative counters) | accepted 349 / drafted 644 = **54.2%** |
| Per-position acceptance (pos 0..6) | 0.75 / 0.63 / 0.58 / 0.55 / 0.49 / 0.43 / 0.36 |
| Prefix cache hit rate | 70,400 hits / 101,333 queries = **69.5%** |
| Prefix tokens served from cache | 70,400 |

Per-position tail (0.36 at pos 6) is the DFlash2 signature: smooth
decay vs DSpark's collapse (0.76/0.45/0.31/0.14/0.10/0.02/0.00) and
matches z-lab's published tables. Output on the shared-prefix hit
path stayed in the requested [Q][A][C] format on every turn — no
salad, no tool-call leak, no loops.

Caveat: MTP and DSpark got the same clean garbage verdict in the
full repro, but their acceptance counters were lost to a metrics
parse bug in the harness; only DFlash2 has numbers. Agent-turn
validation with real traffic was ongoing at the time of writing.

---

## 8. What we recommend (as of 2026-08)

Superseded by the current stack in [README.md](README.md). Kept for anyone on
vLLM 0.25–0.28.

2026-11-28: production is vLLM 0.33.0 patch set v2, not the 2026-08 blocks below.
See the README for the switches, the KV pool (466,666 tokens), and the open items
(E041 is not in v2; kv_probe was not run on v2; more than 4 concurrent requests and
preemption were not measured).

**What we ran in 2026-08**

No-spec production (stable since 2026-08-13):

```
vLLM 0.25.1
LMCache 0.5.1
prefix cache ON
MTP OFF
mamba-cache-mode=align
block-size 800
mamba-ssm-cache-dtype bfloat16
kv-cache-dtype fp8
max-num-batched-tokens 1536
LMCache chunk-size 1600
```

Spec-decode path (daily, 2026-08-19 — DFlash2 + GPU prefix hit is clean):

```
vLLM 0.27.1 + DFlash2 patches (#52816+#52883) + #52460
LMCache OFF
prefix cache ON
speculative-config '{"method":"dflash",
  "model":"<DFlash2 draft path>","num_speculative_tokens":7}'
mamba-cache-mode=align
block-size 1600
max-num-batched-tokens 2048
kv-cache-dtype fp8
mamba-ssm-cache-dtype bfloat16
gpu-memory-utilization 0.88
```

Native vLLM KV offload is fine. LMCache is not required for this path.

**If you want LMCache on 0.27.1 anyway**

- 0.5.4rc5: lives (no SEGV). Stock still salads on FlashInfer+1600.
- Hand-apply #4253-shaped `kv_cache_group_edits.py` (accept rank-4 fused
  KV; fail loud if attention is still kernel-paged). Confirm
  `subpaged-attention-view` in the startup log.
- Expect leftover near-degradation on long multi-session switch.
  That is a second bug. Do not stack more edits on that file.

Clear `~/.cache/vllm/modelinfos/`, torch compile cache, and Triton
cache after any vLLM upgrade.

**If you need MTP**

Pick one:

- On 0.28.0: DFlash2 + LMCache **with #54165 and #50885**. Do not
  run stock 0.28.0 retrieve-ON. Do not pair native kv-offload with
  LMCacheMPConnector.
- MTP **or** prefix cache / LMCache, not both, on anything older.
- On 0.27.1 without LMCache, DFlash2 + prefix hit is clean.
- Wait for #54165 / #50885 to merge before dropping the local ports.

**If you already poisoned a process**

Restart vLLM to drop GPU slots. If LMCache L2 stored that prefix,
delete those keys or wipe L2, or every future hit will restore the
same trash.

**Do not**

- Jump 0.25.1 → 0.27.1 just to "get the MTP fix" while staying on
  LMCache 0.5.1 (it will not start).
- Jump LMCache 0.5.1 → 0.5.3 without a SEGV plan. 0.5.4rc5 is the
  SEGV fix; it is not the salad fix.
- Treat a green type-bench as proof MTP is safe for agents.
- Expect fp32 mamba / bf16 KV to fix hash-level poisoning.
- Leave `--prefix-match-unit` on 0.27.x + LMCache without a
  dedicated misalignment test.

---

## 9. Upstream index

vLLM:

- [vLLM#43559](https://github.com/vllm-project/vllm/issues/43559) — accuracy drop with prefix cache + MTP on Qwen3.6
- [vLLM#47087](https://github.com/vllm-project/vllm/issues/47087) — MTP garbage loops on deep agent chats
- [vLLM#47194](https://github.com/vllm-project/vllm/issues/47194) — tool-call leakage + recall fail, hybrid + MTP3
- [vLLM#47861](https://github.com/vllm-project/vllm/pull/47861) — MTP prefix-cache correctness for hybrid Mamba (closed unmerged; scheduler half landed via #51113)
- [vLLM#51113](https://github.com/vllm-project/vllm/pull/51113) — keep align prefill chunks block-aligned past `last_cache_position` (in 0.27.0+)
- [vLLM#52317](https://github.com/vllm-project/vllm/issues/52317) — DSpark + `mamba_cache_mode=all` MRv2 crash (workaround: align mode)
- [vLLM#52460](https://github.com/vllm-project/vllm/pull/52460) — MRv2 `all`→`align` fallback (unmerged; we hand-patched it)
- [vLLM#52816](https://github.com/vllm-project/vllm/pull/52816) — DFlash2 drafter (**in 0.28.0**)
- [vLLM#52883](https://github.com/vllm-project/vllm/pull/52883) — DFlash2 unquantized LM head guard (**in 0.28.0**)
- [vLLM#53505](https://github.com/vllm-project/vllm/issues/53505) — hybrid mamba + spec + KV connector corruption
- [vLLM#54165](https://github.com/vllm-project/vllm/pull/54165) — DFlash is not EAGLE for mamba last-block / offload groups (OPEN; we ported)
- [vLLM#50885](https://github.com/vllm-project/vllm/pull/50885) — FlashInfer native FULL decode CUDA graphs under spec (OPEN; we ported)
- [vLLM#48375](https://github.com/vllm-project/vllm/pull/48375) — MambaManager `drop_eagle_block` (OPEN; **not** sufficient for #53505)

DFlash2 model + notes:

- [incoai/Qwen3.8-27B-DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) — DFlash 2 draft model (mirror: z-lab)
- [z-lab/dflash](https://github.com/z-lab/dflash) — DFlash repo, eval harness, acceptance tables

LMCache:

- [LMCache#4155](https://github.com/LMCache/LMCache/issues/4155) — server SIGSEGV on partial-chunk transfer
- [LMCache#4247](https://github.com/LMCache/LMCache/issues/4247) — silent hybrid corruption on shared-prefix hits. Two bugs in one thread: (1) missing rank-4 subpaged edit, (2) leftover retrieve-depth / multi-session near-degrade. We posted both on this issue.
- [LMCache#4253](https://github.com/LMCache/LMCache/pull/4253) — fused KV layout group-edit fix. **Open, zero reviews, last ping 2026-08-17.** Necessary for FlashInfer 1600→64. Not sufficient for long-session retrieve.
- [LMCache#4288](https://github.com/LMCache/LMCache/pull/4288) — validate async memcpy host ranges
- [LMCache#4600](https://github.com/LMCache/LMCache/pull/4600) — mark failed MP retrieves as load errors (fail closed; still open)

---

## 10. How to reproduce the MTP hit-path (high level)

A short unique prompt will **not** do it.

You need:

1. Hybrid Mamba/GDN model, `mamba-cache-mode=align`, prefix cache on.
2. MTP or any `use_eagle=true` spec decode.
3. A **long shared prefix** (system + tools + soul, several k tokens).
4. Several successful turns that write cache (including LMCache if enabled).
5. A new request that **hits** that prefix and diverges only at the tail
   (new user turn, or a different agent with the same system prefix).

Failure modes to log:

- `spec_decode_num_accepted_tokens_total / spec_decode_num_draft_tokens_total`
  for that window (0% **or** ~100% are both bad if the text is junk).
- Whether `finish_reason=length` with empty content / digit loops.
- Prefix-cache hit counters vs a unique-prefix control.

Grade against a control engine with prefix cache off, or MTP off,
on the same weights.

---

## 11. PCIe P2P vs host staging (SMH) — measured +22% decode (2026-09-11)

TP2 allreduce transport is a switch on this box. With the patched open
kernel module active, the 3090s get peer access and vLLM runs its CUSTOM
allreduce over PCIe P2P (memcpyPeer 25.6 GB/s). With the stock module —
or whenever the patched module is not what booted — peer access is
refused (canAccessPeer all 0) and vLLM drops to PYNCCL only: allreduce
goes through host memory. Same weights, same requests, 2×3090 TP2:

| (means over runs) | host staging | P2P | delta |
|---|---|---|---|
| decode tok/s, mean of 12 configs | — | — | **+22.0%** |
| AGG tok/s, mean of 12 configs | — | — | **+20.8%** |
| ITL P99 (avg) | 103.5 ms | 76.5 ms | **-26%** |
| spec acceptance | unchanged | | — |

n=1 decode tok/s: code 211→265, numeric 241→291, realjob 142→159,
mixed 88→97, prose 64→74, chitchat 59→65.

The trap that costs you P2P silently: a **kernel upgrade** makes dkms
rebuild the stock module into `updates/dkms/` (higher depmod priority
than the patched open module under `kernel/drivers/video/`); the stock
module honors `NVreg_EnableGpuFirmware=0`, GSP goes off, P2P dies — no
error, vLLM just falls back to PYNCCL. The open module ignores
`NVreg_EnableGpuFirmware=0`, so GSP stays on and P2P works only while the
patched open module is the one loaded.

Fix: rebuild the patched open modules for the new kernel. Our modules are
NVIDIA's open kernel modules with the GeForce P2P patch from
[tinygrad/open-gpu-kernel-modules](https://github.com/tinygrad/open-gpu-kernel-modules)
(branches such as `570.133.20-p2p`), ported to driver 610.43.02. The module
version must match the installed user-space driver.

Correction, 2026-12-05: the module we build for driver 610.43.02 comes from
[aikitoria/open-gpu-kernel-modules](https://github.com/aikitoria/open-gpu-kernel-modules),
branch `610.43.02-p2p` ("Combined P2P mod based on the one by geohot, 5090 support by
nimlgen, NVLink support by valdemardi"); tinygrad's branches hold geohot's original patch.
Full write-up with the PCIe switch, transport numbers and five traps: [hardware/pcie-p2p.md](https://github.com/uraniumchonk/llm-engine-qwen-optimization/blob/main/hardware/pcie-p2p.md).

```bash
# needs linux-headers for the running kernel
cd open-gpu-kernel-modules                 # your P2P-patched checkout
make clean && make modules -j"$(nproc)"
sudo make modules_install                  # -> /lib/modules/$(uname -r)/kernel/drivers/video/
# move the stock dkms build out of updates/dkms/, which depmod prefers; keep it for rollback
mkdir -p ~/nvidia-dkms-backup-"$(uname -r)"
sudo mv /lib/modules/"$(uname -r)"/updates/dkms/nvidia*.ko* ~/nvidia-dkms-backup-"$(uname -r)"/
sudo depmod -a "$(uname -r)"
sudo reboot
```

After the reboot:

```bash
grep "Open Kernel Module" /proc/driver/nvidia/version   # present = open module loaded
nvidia-smi -q | grep "GSP Firmware Version"             # a version number, not N/A
nvidia-smi topo -p2p r                                   # OK between the GPUs
```

Then check the vLLM start log: with P2P on two PCIe GPUs the all-reduce
backends include `CUSTOM`; `Using ['PYNCCL']` alone means P2P is gone. For
bandwidth, NVIDIA's `p2pBandwidthLatencyTest` from cuda-samples measured
26.3 GB/s one-way between our cards.

Rollback: move the backed-up `nvidia*.ko*` files back into
`/lib/modules/$(uname -r)/updates/dkms/`, run `sudo depmod -a "$(uname -r)"`
and reboot.

Report + tables: [reports/gpu_p2p_vs_host_staging_20260911.html](reports/gpu_p2p_vs_host_staging_20260911.html).

---

## 11b. Qwen4-35B-A3B bring-up on 2× RTX 3090 (2026-12-04 to 2026-12-05)

Same machine as the README rows of 2026-11-28 (Ryzen 9 5900X, both cards at 300 W, PCIe
without NVLink). vLLM PR #71659, W4A16 checkpoint with an FP8 PLE table read from NVMe.
"Window N" is test window N of the README section; the speed sweep is the one described
there (six prompts, 512 tokens, temperature 0, one run per level unless stated).

**Fresh venv: FlashInfer JIT fails at link time.** The first arm did not start:
`/usr/bin/ld: cannot find -lcudart`. The CUDA 13 wheel in a new venv had
`nvidia/cu13/lib/libcudart.so.13` but no `libcudart.so` and no `lib64`. Two links fix it:
`lib/libcudart.so -> libcudart.so.13` and `lib64 -> lib`.

**Upstream PLE disk read stalls the GPU every step.** With `--engram-config.disk_offload true`
the upstream reader stages the rows on the host and synchronizes the stream each step. In a
CUDA trace at 1 stream, the gaps between `Memcpy DtoH` and `Memcpy HtoD` all sat inside the
row gather, and the full-graph launch that async scheduling normally hides moved into the
critical path. At 16 streams the host read was about 6–7 ms per step for 512 rows. Our
switches move the read onto a side stream with native threads (`VLLM_MEOW_PLE_ASYNC=1`) and
then overlap it with the rest of the step (`VLLM_MEOW_PLE_OVERLAP=1`).

**Where the PLE table sits matters, at high concurrency.** Same async reader (window 6: 4
threads, table on an older NVMe; window 7: 32 threads, table on a WD SN850X), MTP 1, tok/s
at 1 / 4 / 16 streams: 195.6 / 567.5 / 1,162.1 → 218.0 / 585.3 / 1,494.3. Drive and thread
count changed together. Window 21, MTP 2, mean of 2 runs, tok/s at 1 / 2 / 4 / 8:

| PLE read path | tok/s |
|---|---|
| upstream synchronous read from the SN850X | 263.1 / 441.7 / 695.7 / 1,011.4 |
| + async read | 268.6 / 432.9 / 707.3 / 1,042.4 |
| + overlap (production) | 271.9 / 446.8 / 711.9 / 1,079.4 |
| table in pinned host RAM, LMCache server stopped | 274.0 / 458.1 / 751.4 / 1,060.2 |
| overlap, LMCache server stopped | 272.5 / 448.6 / 733.2 / 1,070.2 |
| overlap, table dropped from the page cache, LMCache stopped (1 run) | 275.8 / 453.4 / 723.9 / 1,041.1 |

Reading the table from NVMe with overlap was within run spread of keeping it in pinned RAM,
so we keep it on NVMe and leave the 20 GB of RAM to LMCache. A RAM row cache of 0.5–1 GiB
(window 14) made no difference we could separate from run spread.

**MTP draft length.** Window 9, tok/s at 1 / 2 / 4 / 8 (accepted draft tokens per step at 1):
MTP 1 213.3 / 372.1 / 618.7 / 1,002.5 (0.78); MTP 2 232.2 / 372.8 / 635.0 / 1,001.9 (1.13);
MTP 3 225.0 / 350.2 / 611.6 / 852.9 (1.27). MTP 2 is the best or tied at every level; MTP 3
loses at 8. We run MTP 2.

**DFlash2 + FP8 KV did not start** at max length 262,144: `3.13 GiB KV cache is needed ...
larger than the available KV cache memory (1.82 GiB)` (window 2, `--block-size 2304`). The
same drafter with BF16 KV started. Cause not examined.

**FP8 KV + LMCache needs a larger batch.** With FP8 KV the hybrid block becomes 2,176 tokens,
and vLLM refuses to start: `Mamba-hybrid models with LMCache require max_num_batched_tokens
>= block_size` (window 28). From the source, it needs `--max-num-batched-tokens 4352` and an
LMCache chunk of 2,176; we did not run that. Production runs BF16 KV (README, KV pool).

**MoE output is not repeatable by default.** Same server, same request sent alone three
times, greedy: 0 of 560 prompt positions bit-equal between repeats, top-5 KL mean 0.056–0.061,
0–1 of 14 generations identical (window 13). The MoE alignment kernel places each token's
routes with an atomic counter, so the order inside an expert segment, and with it the BF16
sums, changes from run to run. `VLLM_MEOW_MOE_DET_ALIGN=1` sorts each segment: 560 of 560
bit-equal, 14 of 14 identical, at 196.2 / 335.1 / 546.6 / 859.1 tok/s against 253.8 / 413.0
/ 682.2 / 1,041.7 without it (window 13, 1 / 2 / 4 / 8). Two server starts still differ (README,
MoE determinism floor). Measure patches on this model against a floor, never against zero.

**LMCache retrieve race at 6 agents.** 2 of 36 restores failed with `Some keys not found
during retrieve!` (window 36). Fix and cause in the README (Long conversations with LMCache).
vLLM's `kv_load_failure_policy` defaults to `fail`; set `recompute`.

**`--prefix-match-unit 64` and LMCache restores.** With the 64-token grid, the last full
chunk of a prompt had no recurrent state in LMCache, so a restore stopped at the last
checkpoint: 13,056 tokens restored where 15,232 were expected (window 30). The production
switch `VLLM_MEOW_KV_B4=1` exports that state in the same forward. The restore count with it
on was not measured again in these windows.

**Not tested on this model:** other GPUs or card counts, NVLink, thinking on, more than 8
concurrent requests in the decision runs, a task benchmark (quality is NLL and top-5 KL on
short passages and chat replies), a calibrated DFlash2 drafter.

## 11c. Qwen4-35B-A3B v2: drafting, kernels and a scheduler race (2026-12-08 to 2026-12-11)

> **Trap: two builds on one LMCache store (2026-12-11).** v2 went live at 06:05, was rolled back to
> v1 at 07:54 after broken replies, and was live again from 09:51 until v2.1 replaced it on
> 2026-12-12 06:18 (on an emptied store, as below).
> - What happens: the cached recurrent state (the GDN and PLE state pages) is laid out by the
>   number of draft tokens, 3 in v1 and 4 in v2. LMCache's object key does not carry that layout,
>   and both builds read one store, so each build restored state the other had written. v2's
>   decoding and sampling were not the cause (an in-engine audit of 43k tokens found 0 anomalies).
> - How it shows: broken first replies on a cache hit, no error. Checked on purpose in a test
>   window: a build restoring the other build's cached state gave broken first replies; on its
>   own cache, none in 40.
> - What to do: empty the LMCache store at every switch between builds (we do; v2 went live again
>   on an empty store), or give each layout its own store. A key-level fix (the layout as a
>   signature in the cache model name, plus an exact size check when a file is loaded from disk)
>   is written and tested on CPU only; it is not in production.
> - The numbers in this section stand: every arm of every window ran on its own freshly emptied
>   test cache, so no measured run restored state of the other layout.

Same machine and model as §11b. v1 and v2 are named in the README (Qwen4-35B-A3B section).
"Window fN" is test window N of the v2 series: one session, live server stopped, arms back to
back (README, How these numbers were taken). Unless a line says otherwise the measure is a
**sampled replay** of 81 recorded agent requests at their own sampling settings, one request
at a time: decode tok/s over the requests, step = decode time / draft steps. The public
v1-vs-v2 numbers are window f35, one run per version; most lines below are also one run, or
two interleaved runs where marked. The replay's tok/s moves about 2.5% between runs of one
build and its acceptance about 3.6%, so single-run differences under that are noise.

**Why sampled drafts accept more.** With greedy drafts the MTP head proposes its argmax, and a
target that samples (temperature 0.7, top-k 20, top-p 0.88 by default here) accepts it with
probability p(draft). With drafts sampled from the head's distribution q and rejection
sampling, a position is accepted with probability Σ min(p, q), which is larger whenever the
target spreads its mass. Upstream's probabilistic path applies only the temperature to q, so q
keeps mass on tokens the request's top-k / top-p removes from p, and every such draft is
rejected. Steps, all at one request with 3 drafts:

| Change | Accepted / step | tok/s | Step | Window |
|---|---:|---:|---:|---|
| greedy drafts | 1.811 | 327.9 | 8.57 ms | f3 |
| upstream probabilistic drafts | 1.890 | 327.6 | 8.82 ms | f3 |
| + upstream block verification | 1.911 | 329.5 | 8.83 ms | f3 |
| greedy, 64K draft head, split GDN verify *(pair mean)* | 1.751 | 341.1 | | f9 |
| probabilistic + block, q cut to the request's top-k / top-p *(pair mean)* | 1.919 | 351.3 | +0.25 ms | f9 |
| the same cut built in two kernels *(pair means)* | | 360.1 vs 344.5 greedy | 8.13 vs 8.06–8.17 ms | f10 |

- The first version gathered the full-vocabulary draft logits every draft step, which ate
  most of the gain (+0.25 ms per step). The two-kernel version all-gathers each rank's top K
  draft logits, ranks and cuts them, draws the token with the same Gumbel noise as upstream's
  sampler and writes the kept values into the draft-logits row the rejection sampler reads,
  so the output distribution does not change. K = 32 instead of 64: step −0.14 ms, paired
  acceptance ratio 1.000 (f19); with K = 32 the kept set is the same whenever top_k ≤ 32.
- Block verification (upstream's `rejection_sample_method: "block"`) adds 1.1% acceptance on
  top in f3.
- 4 and 8 requests: no step cost beyond the run-to-run spread; at 4 requests the median
  request decodes 5.2% faster with 3.2% more accepted (f11).
- **Temperature 0 loses.** Greedy drafts are what a temperature-0 target wants; with sampled
  drafts the temperature-0 sweep ran 340–346 tok/s against 382–388 with greedy drafts
  (f13, two runs each). Those requests were 1.6% of our traffic in the week before the swap.
  v2 drafts the same way for every request; the README's temperature-0 sweep shows v2 at
  1.68 accepted per step at one request against v1's 1.71 (f35).
- Window f35, same 41 requests for both: accepted per step 1.919 (v1, greedy, 3 drafts) and
  2.211 (v2, sampled, 4 drafts), decode 339.7 → 387.9 tok/s.

**Draft length per batch size.** MTP drafts with `num_speculative_tokens_per_batch_size`
(upstream): a list of `[min batch, max batch, drafts]`.
- 2026-12-07, Qwen's updated MTP weights, same windows, two interleaved runs per arm,
  temperature-0 sweep: the new weights at 2 drafts against the old ones +6.8% / −1.1% /
  +7.0% / +5.1% at 1 / 2 / 4 / 8 requests, accepted per step at one request 1.147 → 1.292.
  3 drafts against 2: +6.8% at one request, −6.6% at 4 and −2.8% at 8. A table of 3 drafts
  at 1–2 requests and 2 from 3 up against a fixed 2: +6.7% / −2.6% / +2.4% / +5.5%. That
  table was v1.
- Per-position acceptance with greedy drafts at 3 drafts: 0.763, 0.587, 0.469 (f1); the 4th
  position with sampled drafts accepted 0.385 for +0.56 ms of step (f11).
- Sampled drafts, 4 drafts at one request: 371.2 and 368.9 tok/s against 360.1 with 3 (f10,
  f11; one run each). 5 drafts: +1.4% over 4 (369.7 vs 364.7), inside the noise, 5th position
  0.302, Chinese prose slower: not taken (f12, f13).
- At 2 requests (f13, two interleaved runs each, aggregate tok/s): 3 sampled drafts 280,
  4 sampled drafts 275, greedy 269; 4 drafts add 1.1 ms of step. 3 and 4 sit inside the 4%
  run-to-run spread. Production runs 4 at 1–2 requests and 2 from 3 up
  (`[[1,2,4],[3,512,2]]`).

**The other v2 switches, one at a time** (one request unless stated; each against the build
before it, so the gains do not add exactly across windows):

| Switch | What it does | Result | Window |
|---|---|---|---|
| `VLLM_MEOW_DRAFT_VOCAB` | draft lm_head cut to 65,536 tokens (FR-Spec style), NVFP4 | step −0.35 ms, about +4%; per call 216 → 66 µs (unit test, one card) | f7 |
| `VLLM_MEOW_GDN_SPLIT` | GDN multi-token verify split over up to 4 CTAs per head on SM86, bit-identical | step 8.20 → 8.07 ms, +1.4% | f8 |
| `VLLM_MEOW_EXACT_HEAD` | target lm_head: INT8 upper bound for every row, top 63 per rank exact in BF16, full-row fallback | step 8.65 → 8.41 ms, 375.3 → 388.5 tok/s (+3.5%); 4 requests +3%; 0.03–0.08% of rows fall back (20–25 ms each) | f15 (two pairs) |
| `VLLM_MEOW_MTP_FC_REPL` | MTP `fc_embedding` / `fc_hidden` whole on each rank | 381.6 → 390.9 tok/s, step −0.2 ms; all-gathers per step 13 → 5 | f17 (two pairs) |
| `VLLM_MEOW_IPC_AG` | draft and head all-gathers, rank-0 broadcasts through FlashInfer's PCIe IPC all-gather | step 8.21 → 8.19 ms (noise), 388.7 → 394.4 tok/s; NCCL kernels per step 7 → 0 | f20 |
| `VLLM_MEOW_AR_COMBINE` | TP all-reduce fused into the next hyper-connection combine + RMSNorm | 871,791 fused calls compared, 0 differ in any bit (f25); step −0.14 / −0.12 ms, 390.8 → 399.0 and 390.7 → 402.5 tok/s | f26 (two pairs) |

- The first AR-combine kernel was bit-identical but 0.38–0.43 ms slower per step (f25): the
  IPC addresses came in as plain integers, so the compiler emitted one 2-byte PCIe write per
  element. Passing the buffers as aligned tensors (16-byte stores) fixed it. A two-stage
  buffer version stalled the engine once on a cold page cache (a rank that ran ahead had its
  push wiped by the peer's reset); three stages fixed it at the same cost.
- Tried and not taken: INT8 drafter weights (no gain, changes the drafter; f18, f19); a
  12-bit lossless packing of the largest dense weights (step −0.125 ms but KV pool −12.7%
  with the BF16 copy kept, f22); the hyper-connection pre-mix in one launch (bit-identical,
  19–23 µs against 16 µs for the two kernels).

**Fused MoE round 4.** `VLLM_MEOW_MOE_FUSED_V4=<mask>` passes a bit mask to the fused MoE
kernel's build. Bit 32 L2-prefetches the shared expert's down weights after the router barrier,
only in the small-M (≤ 8 rows) instance. On one RTX 3090, 40 layers in one CUDA graph, random
weights, uniform routing (2026-12-08), µs per step against round 3: M = 1 about −3%, M = 2
−2.3%, M = 4 −2.1% (skewed routing −1.1%), M = 8 −0.9%, above 8 the same SASS. Bit 64 (split
gate/up in two K halves) was +18% at M = 1 and was dropped; bits 4 and 8 (more loads in
flight) were slower at M ≤ 4. The estimate for a one-request decode step is about 0.5%; it was
not timed alone in the engine and is part of v2 as measured in f35.

**The scheduler race (`AssertionError: Chained block copies`).** Four-request replays of
our traffic stopped the test engine with this assertion in the test windows of 2026-12-11.
The cause was found on a CPU rig and the guard went into v2 before the swap.
- **Mechanism.** A new request whose prefix-cache hit ends inside a 1,088-token block gets a
  copy-on-write (CoW) block of its own. When its first chunk ends on that block's boundary, the
  CoW block is cached under the full block's hash at schedule time, before the step that
  writes it has run. A second request with the same tokens through that block, scheduled in
  the same schedule call, hits the CoW block and queues a copy out of it. Both copies
  (parent → first sibling → second sibling) land in one step's copy list and the worker
  asserts, which stops the engine. Conditions: the two requests enter one schedule call, both
  share a cached prefix whose tail lies inside a block and share tokens past its end, and each
  adds more than one step of prompt (4,352 tokens). The recurrent (GDN) groups have their own
  "block cached this step" guard, but under sparse state retention they cache no state at that
  boundary, so nothing refused the second request.
- **Second form, no assertion.** A request can also copy out of a plain new block that the
  same schedule call took for a running request, before the step fills it: no assertion, and
  the second request's context gets unwritten slots.
- **Reproduced on CPU.** The real Scheduler, KV cache manager and block pool of the frozen v1
  build, fake workers and a fake LMCache server, production scheduling arguments:

  | Workload | Without the guard | With the guard |
  |---|---|---|
  | scripted, two siblings adding 6,000 tokens each, 12 runs | 12 chains | 0 |
  | scripted, siblings adding 2,400 tokens (one step), 12 runs | 0 | not run |
  | 81 replayed requests × 20 seeds, arrivals as recorded | 2 chains | 0, all 1,620 requests finish, 0.5% fewer tokens scheduled |
  | the same, arrivals bunched | 43 chains + 3 silent copies | 0 and 0, all 1,620 requests finish, 0.9% fewer tokens scheduled |

  A slot-level model of the blocks' contents found 46 wrong first reads in the bunched runs
  (the 43 chains and the 3 silent copies), 0 with the guard, and no third kind on this workload.
- **Guard.** The block pool records the blocks taken since the schedule call began; a request
  whose partial hit ends in one of them waits one schedule call (`VLLM_MEOW_COW_GUARD`, on by
  default). On the real engine with a script that sends a parent, a long blocker and two
  identical siblings at once: guard off, the first attempt took the engine down with the
  assertion on both ranks (f36); guard on, 10 of 10 attempts alive and a four-request replay
  81 of 81 (f34). Step at one request 8.13–8.19 ms with the guard, 8.18 ms without (f37).
- **Gap found after the first publication (same day).** The guard marks a block when it is
  taken from the pool. With speculative decoding the scheduler allocates `num_lookahead_tokens`
  more slots, so a prefill chunk that ends on a block boundary also takes the next block, and the
  chunk that fills it keys it one or more schedule calls later. A new request whose partial hit
  ends in that block, looked up in the keying call, is not held: a silent copy of unwritten slots.
  Reproduced on the CPU rig with a scripted third request; 0 events of that shape in the live
  engines' logs (a week of v1, the first hour of v2). Marking a block also when its hash is
  inserted, as upstream #69899 does, closes it; that one-line addition passed the CPU checks and
  is not live yet.
- **Gap closed (2026-12-12).** The addition is live since 2026-12-12 06:18 (v2.1) and published
  as patch 44 of the patch repo's 35B series. On the CPU rig with the scripted third request the
  request now waits one call and copies from the written block.
- **Upstream.** vLLM PR #69899 ("Track unmaterialized blocks in BlockPool to prevent
  same-step CoW hazards", merged 2026-12-10) fixes both forms; it marks blocks when they are
  keyed in the step, where ours marks blocks taken in the call. PR #67451 (open) proposes the
  same deferral as ours. Both CoW code paths are upstream code, not our patches.
- **Live v1 never hit it.** 0 assertion lines in the engine journal from 2026-12-05 13:31 to
  the swap; the request records show 3 pairs with the chain's timing, and an exact
  tokenization of their stored prompts showed none of them shared tokens far enough.

**Long prompts: decode stays flat to 254K tokens** (f35, one request, prompts of 16K, 64K,
128K and 254K tokens, outputs of 1K / 4K / 8K, server-default sampling, one run per cell).
v1 decoded 300–380 tok/s and v2 332–429 tok/s at every length, with no downward trend from
16K to 254K. The cells move with draft acceptance: v2's one losing cell (64K × 4K, −2.3%) had
1.95 accepted per step against 2.58 at 64K × 8K. Time to first token was 1.5–1.8 s at 16K and
27.2–28.9 s at 254K (8,800–10,700 prompt tok/s); v2 took 2.7–10% longer in this run, which
repeat runs elsewhere did not show (within 2%), so no prefill claim either way.

**CPU load next to the engine** (f35, the replay at one request on a shorter set of 41
requests; busy-loop processes on the 5900X's 24 hardware threads, started next to the engine;
the machine also carried its usual other work, 1-minute load about 8–18):

| Added load | v1 tok/s | v1 step | v1 accepted | v2 tok/s | v2 step | v2 accepted | v2 vs v1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| none | 339.7 | 8.56 ms | 1.919 | 387.9 | 8.24 ms | 2.211 | +14.2% |
| 24 processes at nice 19 | 326.8 | 8.80 ms | 1.889 | 394.3 | 8.47 ms | 2.355 | +20.6% |
| 12 processes at nice 0 | 320.3 | 8.75 ms | 1.812 | 387.2 | 8.47 ms | 2.289 | +20.9% |
| 24 processes at nice 0 | 281.4 | 10.31 ms | 1.913 | 319.5 | 10.32 ms | 2.311 | +13.5% |

- Step cost against no load: 24 at nice 19 +2.8% (both); 12 at nice 0 +2.2% (v1) and +2.7%
  (v2); 24 at nice 0 +20.4% (v1) and +25.2% (v2).
- At the full load v2's step equals v1's (10.32 vs 10.31 ms), so its lead (+13.5%) comes from
  accepted tokens per step alone. The 0.32 ms step lead v2 has with the CPU free is gone at
  that load; which part of the step the load slowed was not measured.
- The +20% rows are acceptance, not load: the same 41 requests accepted 1.81–1.92 (v1) and
  2.21–2.36 (v2) per step across the four levels, which is sampling, not the load.
- One run per cell. Keep the engine's host threads off a saturated CPU: niced background work
  costs about 3%, the same work at normal priority on every thread about a fifth.

---

## 12. Disclaimer

Home lab, consumer GPUs, one model family. Other backends
(FlashAttention vs FlashInfer), other block sizes, and other
connectors will shift which row you land on. The scheduler
invariant and the LMCache 0.5.3 pointer bug are not specific to
this box.

If a row above disagrees with a later upstream release, trust the
release and send a PR to this file.
