# vLLM hybrid Mamba / GDN field notes

Hybrid Gated DeltaNet models on vLLM + LMCache, 2× RTX 3090, tensor parallel 2. What we
run, what we measured, and what broke. Last updated 2026-12-05.

- Since 2026-12-05: Qwen4-35B-A3B (mixture of experts) with its own MTP head. Section
  [Qwen4-35B-A3B](#qwen4-35b-a3b-live-since-2026-12-05).
- 2026-08 to 2026-12-05: Qwen3.8-27B-AWQ-INT4 with a DFlash2 drafter. Everything from
  [Qwen3.8-27B stack](#qwen38-27b-stack-patch-set-v2-2026-11-28--2026-12-05) down.

The patches, with one card per patch and an agent guide for porting them, are in
[llm-engine-qwen-optimization](https://github.com/uraniumchonk/llm-engine-qwen-optimization)
(`qwen3.8-27b/` and `qwen4-35b-a3b/`). This repo holds the detailed numbers and the history.

## Qwen4-35B-A3B (live since 2026-12-05)

On 2026-12-05 at 07:47 Qwen4-35B-A3B replaced the Qwen3.8-27B as our live model, on the same
two RTX 3090s. It is a mixture of experts: 35B parameters, 256 routed experts of which 8
plus one shared expert run per token (about 3B active). Its 40 layers repeat 3 Gated DeltaNet
layers and 1 sparse-attention layer (QSA). It has one MTP layer and an n-gram embedding
table (PLE in the checkpoint and in vLLM). In the checkpoint we run, the PLE table is 20.5 GB in FP8; vLLM reads
the rows each step needs from NVMe instead of keeping the table in GPU memory.

The patches for this model, one card each, are in
[llm-engine-qwen-optimization/qwen4-35b-a3b](https://github.com/uraniumchonk/llm-engine-qwen-optimization/tree/main/qwen4-35b-a3b).

### How these numbers were taken

- One machine: 2× RTX 3090 24 GB on PCIe without NVLink, TP2, both cards at a 300 W limit,
  Ryzen 9 5900X, 125 GB RAM. No other GPU, no other card count, no other machine.
- A test window is one session in which the live server was stopped and the arms ran one
  after another on the two cards. Windows are numbered in the order they ran, from the
  evening of 2026-12-04 to 07:33 on 2026-12-05. A change is compared inside one window where
  possible. The same arm moved by up to 6.6% between two windows (windows 2 and 3, one
  request) and by 3.8% between two runs in one window (window 18).
- Speed sweep: the six prompts of a public third-party benchmark script for this model
  ([tonyd2wild/Qwen4-35B-A3B-RTX3090](https://github.com/tonyd2wild/Qwen4-35B-A3B-RTX3090);
  code, prose, a list, arithmetic, a product text, a translation), each behind a random
  prefix so the prefix cache never helps. 512 output tokens with `ignore_eos`, temperature 0,
  thinking off. At n concurrent requests the sweep runs ceil(6/n) rounds, so every level
  covers all six prompts. Aggregate tok/s is all output tokens over the wall time, first
  tokens included. One run per level unless a row says otherwise.
- Step time = 1000 × (1 + accepted draft tokens per step) / per-stream decode tok/s, read
  from the same sweep. With MTP 2 one step verifies 3 positions; with MTP 1, 2.

### Stack

```
vLLM PR #71659 (Qwen4 MoE support; approved, not in a release on 2026-12-05), head 23ead69
  torch 2.14 + CUDA 13, FlashInfer 0.7.6
  + sm86 fix: the fused GDN decode kernel gets enable_pdl only when it is set (needed to start)
  ported from the 27B set:
  + TP rank-0 sample broadcast                                VLLM_MEOW_TP_SAMPLE_BCAST=1
  + text-only steps skip the multimodal embedding merge       VLLM_FAST_TEXT_EMBEDS=1
  + short prefill steps run GDN on one recurrent kernel       VLLM_GDN_SHORT_PREFILL_MAX=256
  + MTP draft tokens by local argmax on each TP rank          speculative-config use_local_argmax_reduction
  new for this model:
  + PLE rows read by native threads on a side stream          VLLM_MEOW_PLE_ASYNC=1, VLLM_MEOW_PLE_THREADS=32
  + PLE read overlapped with the rest of the step             VLLM_MEOW_PLE_OVERLAP=1
  + small-M BF16 GEMM for the dense projections               VLLM_MEOW_DENSE_GEMM=1
  + fused epilogues of the hyper-connection projections       VLLM_MEOW_DENSE_EPI=1
  + fused MoE kernel for steps of up to 32 tokens, round 3    VLLM_MEOW_MOE_FUSED=32, VLLM_MEOW_MOE_FUSED_V2=1,
                                                              VLLM_MEOW_MOE_FUSED_V3=1
  + less host work between the decode CUDA graphs             VLLM_MEOW_GFULL=1
  + short agent turns on a cached history                     VLLM_MEOW_TURN=steplog,inblock,tokmemo,lmcgate
  + recurrent states released once LMCache stored them        VLLM_MEOW_KV_EVICT_STORED=1
  + state at the last chunk boundary exported for LMCache     VLLM_MEOW_KV_B4=1
  + reasoning-effort names and assistant prefill accepted     VLLM_MEOW_QWEN4_THINK=1, VLLM_MEOW_QWEN4_PREFILL=1
  upstream switches:
  all-reduce: FlashInfer PCIe IPC                             VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1
  MTP draft lm_head in NVFP4                                  speculative-config draft_lm_head_quantization nvfp4
LMCache 0.5.6 built from the sdist, multiprocess server, --separate-object-groups, --chunk-size 1088
  + the 27B set: E014 (LMCACHE_MEOW_CKPT_K=4), E030, E033, E034
  + read locks taken again on retrieve                        LMCACHE_MEOW_RETRIEVE_RELOCK=1
  + recurrent states released after each store                LMCACHE_MEOW_EVICT_STORED=1
target   Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE: routed experts INT4 (group 32), PLE table FP8,
         everything else BF16; --engram-config.disk_offload true, PLE table on a WD SN850X NVMe
spec     MTP, 2 draft tokens, index_share_for_mtp_iteration true
KV cache BF16; max-model-len 262144 / max-num-seqs 8 / gpu-memory-utilization 0.92 /
         max-num-batched-tokens 4352
prefix   --prefix-match-unit 64, --prefix-cache-retention-interval 4352,
         kv_load_failure_policy recompute
graphs   prefill CUDA graphs at 16 sizes from 1 to 512 tokens
```

| Role | Repo |
|------|------|
| Target | [Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE](https://huggingface.co/Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE) |
| Official release | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) |
| DFlash2 drafter (typev2 comparison only) | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) |

The target's code and tokenizer files are the official ones; its `config.json` differs from
the BF16 release only in the quantization block and the PLE dtype.

### Upstream vs our patches, 1 to 8 requests

![Qwen4-35B-A3B on 2x RTX 3090: upstream vs our patches, tok/s at 1-8 requests](images/qwen4_35b_toks_upstream_vs_patches_20261205.svg)

Test window 37, 2026-12-05, all three arms in one window, one run per level. Aggregate tok/s,
step time in brackets.

| Requests | No patches, MTP off | Third-party README settings, MTP 1 | Our patches, MTP 2 | vs no patches | vs third-party settings |
|---|---|---|---|---|---|
| 1 | 125.1 (7.92 ms) | 173.1 (10.08 ms) | 282.0 (7.49 ms) | 2.25× | 1.63× |
| 2 | 222.3 (8.87 ms) | 293.1 (11.31 ms) | 457.8 (8.36 ms) | 2.06× | 1.56× |
| 4 | 387.1 (10.16 ms) | 523.7 (12.96 ms) | 741.4 (10.46 ms) | 1.92× | 1.42× |
| 8 | 630.7 (12.40 ms) | 779.4 (16.62 ms) | 1,130.3 (13.61 ms) | 1.79× | 1.45× |

- No patches: PR #71659 with only the sm86 fix, NCCL with peer-to-peer off and no custom
  all-reduce, MTP off, BF16 KV, upstream synchronous PLE read. A step without MTP is short
  but yields one token.
- Third-party README settings: the same build with MTP 1, the settings that README gives
  for cards without NVLink. Accepted draft tokens per step 0.76–0.80.
- Our patches: the production stack above, test LMCache attached. Accepted draft tokens per
  step 1.15–1.20. The same build without LMCache in the same window: 267.5 / 450.9 / 722.9 /
  1,124.2 tok/s.
- The PLE table was on the same NVMe for all three arms.

### Step time per patch stage

![Qwen4-35B-A3B decode step time per patch stage, 9.7 to 7.5 ms](images/qwen4_35b_step_time_by_stage_20261205.svg)

One request, from the speed sweep of each window. Rows are cumulative. The chart shows each
row to 0.1 ms.

| Stage | Test window | ms per step | Accepted per step | Per-stream tok/s | Runs |
|---|---|---|---|---|---|
| PR build, PCIe IPC all-reduce, MTP 1, our switches off | 3 | 9.67 | 0.94 | 200.3 | 1 |
| + TP sample broadcast, text-only embeds, short GDN prefill, NVFP4 draft lm_head, local argmax | 3 | 8.33 | 0.95 | 233.6 | 1 |
| + PLE async read from the SN850X with 32 threads, MTP 2 | 10 | 9.02 | 1.20 | 243.4 | 1 |
| + small-M dense GEMM | 10 | 8.35 | 1.20 | 263.9 | 1 |
| + fused MoE (up to 16 tokens), fused epilogues, PLE overlap | 18 | 7.67 (7.66, 7.68) | 1.17–1.18 | 282.2, 284.7 | 2 |
| + fused MoE rounds 2 and 3 (up to 32 tokens), less host work between graphs | 28 | 7.47 (7.47, 7.48) | 1.12–1.13 | 283.8, 285.5 | 2 |
| merged build, serving flags, test LMCache (production) | 37 | 7.49 | 1.17 | 290.2 | 1 |

- Test window 3 ran before the sweep covered all six prompts: its one-request level is the
  code prompt only. Rows from window 10 on cover all six.
- The third row changes three things at once: the PLE reader, the NVMe the table sits on
  (in window 3 it was on a slower drive), and MTP 1 → 2. MTP 2 makes each step longer and
  yields more tokens per step: per-stream tok/s rises from 233.6 to 243.4.
- The last two rows are the same kernels; the production row adds the serving flags
  (`--max-num-seqs 8`, `--prefix-match-unit 64`, prefill graphs, LMCache).

### Output types: the 35B vs the 27B (typev2)

The 27B's typev2 suite ([method](https://github.com/uraniumchonk/llm-engine-qwen-optimization/blob/main/skills/measurement/references/typev2-method.md)),
sent straight to the test server: 256 max tokens, temperature 0, 2 repeats, mean shown.
The 35B arms ran in test window 39, 2026-12-05; the 27B column is patch set v2 from
2026-11-28 (table under [Tokens per second](#tokens-per-second-0330-without-patches-vs-0330-with-patches)).
1-stream tok/s is per-stream decode where the stream reported content timing; in the cells
marked * it did not, and the aggregate tok/s of the request, first token included, stands
in. 4-stream tok/s is the aggregate of the batch.

| Type | 27B v2, DFlash2 K=7: 1 / 4 streams | 35B no patches, MTP off: 1* / 4 | 35B DFlash2 K=7, without our candidate flags, drafter not calibrated: 1* / 4 | 35B production, MTP 2: 1 / 1* / 4 |
|---|---|---|---|---|
| numeric | 507.4 / 1,088.1 | 124.7 / 396.9 | 602.1 / 1,634.8 | 329.1 / 309.5 / 929.1 |
| code | 434.4 / 670.4 | 124.1 / 393.9 | 281.1 / 780.2 | 334.5 / 283.8 / 774.7 |
| realjob | 281.6 / 252.4 | 103.8 / 264.0 | 203.7 / 453.8 | 291.7 / 235.9 / 501.7 |
| mixed | 164.7 / 419.9 | 123.5 / 393.8 | 258.1 / 661.7 | 299.6 / 284.3 / 787.6 |
| prose | 129.6 / 285.8 | 124.2 / 399.3 | 267.2 / 626.4 | 260.2 / 247.2 / 693.1 |
| chitchat | 106.2 / 202.8 | 114.2 / 344.2 | 224.5 / 524.0 | 238.1 / 140.3 / 473.3 |

- MTP 2 is even across types: 260–335 tok/s at 1 stream for every type. DFlash2 spikes on
  predictable text (numeric 602 tok/s, first token included) and is at or below MTP 2 on
  prose, mixed, realjob and chitchat.
- The DFlash2 column is the public DFlash2 drafter for this model with 7 draft tokens, with
  only the ported patches, the PLE async read and the dense GEMM switched on: without the PLE
  overlap, fused MoE, graph and serving flags of the production stack, and without calibration on our own traffic (the 27B's drafter was
  calibrated). It is not a like-for-like comparison with the MTP column.
- In the production arm the code answers stopped at 86–87 tokens and chitchat at 50–62
  (end of sequence; the suite does not ignore EOS), so their 1* values are mostly first-token
  time. Prose stopped at 223–244.
- realjob and chitchat use our private records. Build your own corpus to compare.

### FP8 vs BF16 PLE table

Test window 41, 2026-12-05. The production stack with the FP8 table of our checkpoint or the
official BF16 table (38.2 GB), everything else the same. Warm arms ran FP8, BF16, BF16, FP8.
Cold arms dropped both tables from the page cache right before the arm.

| Arm | 1 / 2 / 4 / 8 requests, tok/s | Step ms at 1 |
|---|---|---|
| FP8, warm, run 1 | 287.6 / 476.9 / 742.8 / 1,114.4 | 7.44 |
| BF16, warm, run 1 | 283.2 / 462.8 / 732.8 / 1,094.0 | 7.54 |
| BF16, warm, run 2 | 283.1 / 452.9 / 727.6 / 1,138.8 | 7.51 |
| FP8, warm, run 2 | 284.8 / 485.3 / 738.6 / 1,148.7 | 7.46 |
| FP8, cold | 287.1 / 463.4 / 744.8 / 1,091.1 | 7.55 |
| BF16, cold | 285.2 / 467.3 / 727.0 / 1,128.4 | 7.56 |

Quality: the same frozen token ids scored by each server (teacher-forced, top-5 logprobs).
Bench is 885 tokens of fixed passages; chat is 7,300 reply tokens of 48 harmless chat
prompts. KL5 is KL(reference ‖ arm) over the reference's top 5. Each table was started twice.

| Comparison | Bench KL5 | Bench top-1 | Chat KL5 | Chat top-1 |
|---|---|---|---|---|
| FP8 start 1 vs FP8 start 2 (floor) | 0.0066 | 0.966 | 0.0260 | 0.956 |
| FP8 start 1 vs BF16 start 1 | 0.0078 | 0.965 | 0.0272 | 0.953 |
| FP8 start 1 vs BF16 start 2 | 0.0085 | 0.964 | 0.0266 | 0.955 |
| BF16 start 1 vs BF16 start 2 (floor) | 0.0080 | 0.967 | 0.0141 | 0.976 |

- Speed is the same for both tables, warm or cold, at 1–8 requests with short prompts.
- FP8 vs BF16 is inside the spread of two starts of one table: bench KL5 0.0078–0.0085
  against floors of 0.0066 (FP8) and 0.0080 (BF16). We kept the FP8 table (half the bytes).
- The quality arms ran with the deterministic MoE alignment switch (see the MoE floor below),
  so repeats inside one server match; the floor is between two server starts.

### Long conversations with LMCache

Short agent turns on a cached history. A parent request builds a history of 16K, 64K or 128K
tokens (16,244 / 65,377 / 130,926 prompt tokens); then three branches each add a new user
turn of about 50 or 200 tokens of text (76–98 or 221–240 new prompt tokens with the chat
template). Server time to first token, median of 3 branches, ms:

| History | LMCache attached, without our turn patches (window 32): +50 / +200 | Production stack (window 37, 4 runs): +50 / +200 |
|---|---|---|
| 16K | 124.7 / 120.3 | 42.9–45.2 / 54.3–60.9 |
| 64K | 157.5 / 161.4 | 50.4–54.1 / 53.5–58.8 |
| 128K | 203.4 / 203.0 | 62.3–67.1 / 68.9–73.0 |

- The production column is the range of the four medians: the turn probe ran in four arms of
  window 37 with the same flags.
- Without the history in cache, a 140,905-token prompt took 16.4 s to the first token (2
  runs, window 22, about 8,570 prompt tokens per second); 70,919 tokens took 8.0–8.2 s. The
  27B v2 prefilled 128K at about 1,885 tokens per second.

Many agents restoring long histories at once: 6 agents, each with its own 140K-token
prefix, 6 rounds, 36 restores from LMCache in all, one run per arm.

| Arm | Failed requests |
|---|---|
| LMCache with the 27B patch set (window 36) | 2 of 36 |
| + retrieve relock and `kv_load_failure_policy recompute` (window 36) | 0 of 36 |
| production stack (window 37) | 0 of 36 |

- The failures were `Some keys not found during retrieve` in LMCache and an internal error
  to the client. Cause: the local-skip lookup (E033) sent the lookup once with a local hit
  that was stale by the time of the retrieve; the server had released the read locks of the
  skipped chunks; another agent's restore evicted them; the retrieve then read keys without a
  lock. The relock switch takes the locks again on retrieve.
- vLLM's `kv_load_failure_policy` defaults to `fail`. With `recompute` a failed load
  recomputes the request instead of failing it.

### KV pool

| | Model | KV dtype | Max length | max-num-seqs | Memory utilization | LMCache | Pool tokens |
|---|---|---|---|---|---|---|---|
| 35B production (window 37) | Qwen4-35B-A3B | BF16 | 262,144 | 8 | 0.92 | attached | 597,328 |
| 27B v2 (2026-12-02) | Qwen3.8-27B | FP8 | 256,000 | 6 | 0.86 | not attached | 462,666 |

- The two setups differ in more than the model; the rows are start-log readings, not a
  controlled comparison.
- FP8 KV on the 35B: 995,039 tokens at 0.94 without LMCache (window 25), but 5.6 / 7.5 /
  7.9 / 8.8% slower at 1 / 2 / 4 / 8 requests (window 20, 2 runs per arm), so we kept BF16.

### MoE determinism floor

Two runs of the same build give different logits on the 35B, far more than on the dense 27B:

- 35B, two server starts of one build: top-5 KL 0.0066–0.0080 on the bench passages and
  0.014–0.026 on chat replies (FP8 vs BF16 table section above).
- 27B: bit-identical with the same tree and compile cache; top-20 KL near 4.5e-4 with a
  fresh cache (see Traps on this stack below). The 35B metric is top-5, so the two numbers
  are not on the same scale; the 35B floor is still one to two orders of magnitude higher.
- Inside one server, repeats differ because the MoE alignment step places tokens with an
  atomic counter. With `VLLM_MEOW_MOE_DET_ALIGN=1` repeats were bit-identical (560 of 560
  prompt positions, 14 of 14 generations; window 13), at a cost of 23% at 1 request and 18%
  at 8 on that build (253.8 → 196.2 and 1,041.7 → 859.1 tok/s). It is not in production.
- Compare patches on this model against a floor measured the same way, not against zero.

### Not tested

- Other GPUs, NVLink, more than two cards, a second machine.
- More than 8 concurrent requests in the decision runs; preemption.
- Thinking on (every sweep ran with thinking off).
- A task benchmark: quality here is NLL and KL5 on short passages and chat replies.
- FP8 KV with LMCache in production; DFlash2 with our flags or a calibrated drafter.
- Most rows are one run; see the spread under How these numbers were taken.

## Qwen3.8-27B stack (patch set v2, 2026-11-28 → 2026-12-05)

This was the live stack until Qwen4-35B-A3B replaced it on 2026-12-05.

```
vLLM 0.33.0 (torch 2.14 + CUDA 13)
  + E003  Triton reads fp8 KV on sm86, drafter on TRITON_ATTN   VLLM_TRITON_FP8_SW_DEQUANT=1
  + E005  hybrid KV group size 16                               VLLM_KV_GROUP_SIZE=16
  + E006  small-M GEMM for GDN in_proj_ba during spec decode    on when applied
  + E031  64-token prefix-cache hits + CoW block-copy fix       VLLM_E031_SWA_FINE_HITS=1
  patch set v2 adds, 2026-11-28:
  + E042  drafter sliding-window attention on Triton's 3D path  VLLM_TRITON_SWA_3D=1
  + E043  small-M GEMM in one wave with a fused reduce          VLLM_E006_FAST=1
  + E044  NVFP4 copy of the lm_head for the drafter             VLLM_DFLASH_LM_HEAD_QUANT=nvfp4
  + E045  draft tokens by local argmax on each TP rank          VLLM_DFLASH_LOCAL_ARGMAX=1
  + E046  text-only steps skip the multimodal embedding merge   VLLM_FAST_TEXT_EMBEDS=1
  + E047  short prefill steps run GDN on one recurrent kernel   VLLM_GDN_SHORT_PREFILL_MAX=256
  + E052  target attention plan without the per-step GPU wait   VLLM_E052_PLAN_NO_WAIT=1
  + E053  whole-column Marlin launch for small batches          VLLM_MEOW_MARLIN_WC=1, VLLM_MEOW_MARLIN_LIB=<meow_wc.so>
  upstream switches:
  GDN decode kernel: Triton                                     VLLM_GDN_DECODE_KERNEL=triton
  all-reduce: FlashInfer PCIe IPC                               VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1
  fastokens 0.2.1                                               VLLM_USE_FASTOKENS=1
LMCache 0.5.6 built from sdist against torch 2.14
  multiprocess server, --engine-type default --separate-object-groups --chunk-size 1600
  + E014  GDN / drafter state stored only at checkpoint chunks  LMCACHE_MEOW_CKPT_K=4
  + E030  L2 index kept in step with the files on disk          LMCACHE_MEOW_L2_SYNC=1
  + E033  local-skip lookup + lookup wait budget                LMCACHE_MEOW_LOCAL_SKIP=1, LMCACHE_MEOW_LOOKUP_WAIT_MS=5
  + E034  synchronous L1 eviction with reserve fallback         LMCACHE_MEOW_SYNC_EVICT=1, LMCACHE_MEOW_RESERVE_FALLBACK=1
target   Qwen3.8-27B-AWQ-INT4, --attention-backend FLASHINFER, --kv-cache-dtype fp8
spec     DFlash2-W4A16-GPTQ, method=dflash, 7 speculative tokens, attention_backend=TRITON_ATTN
block-size 1600 / max-num-batched-tokens 2048 / max-num-seqs 4 / max-model-len 256k
gpu-memory-utilization 0.86 / prefix caching on / --prefix-match-unit 64 (E031, since 2026-11-13)
cudagraph_mode FULL_AND_PIECEWISE
GPU0/1 power limit 300 W, half-rate tensor mode unlocked (gpu-unlock module, continuously
since 2026-11-21), CPU Ryzen 9 5900X
(every measurement dated before 2026-11-17: 250 W, locked, and a Ryzen 5 5600)
```

The ten switches added for v2 are the E042–E053 lines above (E053 is two variables) plus
`VLLM_GDN_DECODE_KERNEL=triton`. PCIe IPC all-reduce was already a live flag on 2026-11-28.

| Role | Repo |
|------|------|
| Target | [cyankiwi/Qwen3.8-27B-AWQ-INT4](https://huggingface.co/cyankiwi/Qwen3.8-27B-AWQ-INT4) |
| DFlash2 BF16 | [incoai/Qwen3.8-27B-DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) |
| DFlash2 W4A16 GPTQ | Quantized from bf16 to W4A16 with our own chat text as calibration data, for acceptance rate. |

## Setups compared

**All charts in this section were measured without our engine patches** (E003, E005, E006,
E014); every run predates them.

2026-11-28: these INT4/INT8, TP4, and P2P charts were not re-run. The same day, on the
current hardware (Ryzen 9 5900X, GPU0/1 at a 300 W limit), the unpatched vLLM 0.33.0 wheel
was compared with patch set v2. That comparison is in the appendix below.

Qwen3.8-27B on different combinations of quantization, GPU count, PCIe P2P and drafter.
The charts leave out numeric, a ceiling at about 100% draft acceptance. Output types are
defined in the [typev2 method](https://github.com/uraniumchonk/llm-engine-qwen-optimization/blob/main/skills/measurement/references/typev2-method.md).
Full tables are in the reports under [History](#history).

### INT4 vs INT8, TP2 vs TP4

![2 vs 4 GPUs, INT4 vs INT8](images/gpus_int4_int8_decode_20261109.svg)

![2 vs 4 GPUs, INT4 vs INT8 at 8 streams](images/gpus_int4_int8_8streams_20261109.svg)

![2 vs 4 GPUs, INT4 vs INT8 on long prompts](images/gpus_int4_int8_prefill_20261109.svg)

vLLM 0.28.0, same machine, 2026-09-16, one run per bar, 256 max tokens, temperature 0.
2 GPUs is TP2 and 4 GPUs is TP4. INT4 is AWQ-INT4 with DFlash2 K=7; INT8 is W8A16 with
DFlash2-W8 K=7. Three runs of the two-GPU stack on 2026-09-11 differed by about ±3%.

### PCIe P2P

![Host staging vs PCIe P2P, 2 GPUs](images/p2p_vs_host_staging_2gpu_20261109.svg)

vLLM 0.28.0, AWQ-INT4, DFlash2-W4A16-GPTQ K=7, typev2, 2× RTX 3090 on a PCIe switch without
NVLink, 2026-09-11. Means of 2 runs (host staging) and 3 runs (P2P). The realjob ranges
overlap: 140.9–143.7 and 142.9–167.6 tok/s. Inter-token latency p99, averaged across
configurations: 103.5 → 76.5 ms.

![P2P off vs on, 4 GPUs](images/p2p_prefill_4gpu_20261109.svg)

vLLM 0.28.0, AWQ-INT4, DFlash2 K=7, TP4 on 4× RTX 3090, 2026-09-16, one run per point. P2P
off is `NCCL_P2P_DISABLE=1` with no custom all-reduce. Decode averaged over the six types
was 164.4 tok/s with P2P on and 103.8 tok/s with it off.

### Drafters

![No drafter vs DFlash2, 4 GPUs](images/no_drafter_vs_dflash2_4gpu_20261109.svg)

AWQ-INT4 on 4× RTX 3090, vLLM 0.28.0, 2026-09-16, one run per point. The drafter is slower
on prose. The no-drafter run has no chitchat result.

![MTP vs DSpark vs DFlash2](images/drafters_mtp_dspark_dflash2_20261109.svg)

AWQ-INT4 target, 2× RTX 3090, same prompts, no LMCache. DFlash2 on vLLM 0.27.1
(2026-08-19), DSpark on 0.27.1 (2026-08-18), MTP on 0.25.1 (2026-08-19). We turned MTP off
on 2026-08-19 after output corruption when agents switched
([field notes](FIELD_NOTES.md)).

## When speculative decoding loses

vLLM 0.33.0 on 2026-11-03, prose prompts, before E006c: 1 stream 73.7 tok/s with DFlash2
vs 70.4 without; 4 streams 168.5 tok/s with DFlash2 vs 240.8 without (aggregate).

## LMCache on the 27B stack

2026-11-28: the rows below were measured on 2026-11-04, before E030, E033, E034, and before
patch set v2. LMCache in v2 is still 0.5.6 with E014, E030, E033, and E034. kv_probe was
not run on v2.

Measured 2026-11-04 on a test server with the production flags; requests reset the vLLM
prefix cache first, so cached tokens come only from LMCache.

| | single object group (blend) | `--separate-object-groups` |
|---|---|---|
| 71,899-token prompt, L1 hit (70,400 cached) | 3.02 s | 2.15 s |
| same prompt, cold prefill | 48.6 s | 48.6 s |
| L2 prefetch of that prompt after a server restart | 1,132.6 ms (88 keys) | 409.8 ms (94 keys) |
| L2 bytes per 1,600-token chunk per rank | 77,414,400 | 26,214,400 attention + 43,008,000 GDN + 8,192,000 drafter |

- With E014 (K=4) the GDN and drafter objects are stored only at checkpoint chunks: on our
  test workload L2 bytes −43%, one 25k-token production request −46%. Details on the
  [E014 card](https://github.com/uraniumchonk/llm-engine-qwen-optimization/blob/main/qwen3.8-27b/lmcache/v0.5.6/README.md).
- GPU checksums of every chunk on store and retrieve matched (0 mismatches) for all three
  object groups.

## Traps on this stack

- The LMCache 0.5.6 PyPI wheel's `lmcache.cuda_ops` is built for torch 2.13. Under torch
  2.14 it fails to import and LMCache falls back to plain torch copies. Build 0.5.6 from
  the sdist against your torch.
- LMCache 0.5.6 cannot combine blend mode with `--separate-object-groups`. GDN hybrids need
  separate object groups.
- A different KV group layout (for example `VLLM_KV_GROUP_SIZE`) changes what LMCache
  stores. Point it at a fresh L2 directory.
- vLLM 0.33's torch.compile AOT cache keys on source, not on environment variables. A
  switch read at trace time stays frozen in a cached graph; read switches at run time.
- nsys node-level tracing stretched a 27.6 ms step to 35.7 ms on vLLM 0.28.0. Trust its
  kernel times; take step wall time from runs without the profiler.
- Other processes using the CPU add 2–3 ms per step. Check `uptime` and `top` before
  measuring.
- The same code tree with the same compile cache gives bit-identical greedy logits across
  restarts. A new tree or a fresh cache on the same code path gives a top-20 KL near
  4.5e-4, so compare patches against that floor.
- 2026-11-28: the same v1 build on the live instance and on the test instance was not
  bitwise identical (973 greedy tokens, top-1 agreement 99.38%, KL 4.52e-4, step 18.08 ms
  vs 18.27 ms). Cause not examined. Compare two versions on one kind of instance.

## History

Older stacks, kept for anyone on those versions. Pointers only; the full detail is in
the linked files.

| Date | Stack | Where |
|---|---|---|
| 2026-12-05 → | Qwen4-35B-A3B on vLLM PR #71659 + our patches, MTP 2, LMCache 0.5.6, TP2 | this README, [Qwen4-35B-A3B](#qwen4-35b-a3b-live-since-2026-12-05) |
| 2026-11-28 → 2026-12-05 | vLLM 0.33.0 patch set v2 (v1 plus E042–E047, E052, E053) and the ten switches, LMCache 0.5.6 + E014/E030/E033/E034, TP2 | this README, [Qwen3.8-27B stack](#qwen38-27b-stack-patch-set-v2-2026-11-28--2026-12-05) |
| 2026-11-14 → 2026-11-28 | vLLM 0.33.0 + E003/E005/E006/E031, LMCache 0.5.6 + E014/E030/E033/E034, TP2 | this README |
| 2026-11-04 → 2026-11-13 | vLLM 0.33.0 + E003/E005/E006, LMCache 0.5.6 + E014, TP2 | [patch cards](https://github.com/uraniumchonk/llm-engine-qwen-optimization) |
| 2026-09-16 | INT8 W8A16 on 4× RTX 3090 TP4, DFlash2-W8, 262K context; NCCL symmetric-memory A/B | [INT8 TP4 suite](reports/qwen38_int8_tp4_suite_20260916.html) ([preview](https://htmlpreview.github.io/?https://raw.githubusercontent.com/uraniumchonk/vllm-hybrid-mamba-notes/main/reports/qwen38_int8_tp4_suite_20260916.html)), [4-card 3-model comparison](reports/4card_3model_20260916.html), [symm-mem A/B](reports/symm_ab_20260916.md) |
| 2026-09-11 | PCIe P2P vs host staging: +22% decode on 2× RTX 3090 TP2 | [report](reports/gpu_p2p_vs_host_staging_20260911.html) ([preview](https://htmlpreview.github.io/?https://raw.githubusercontent.com/uraniumchonk/vllm-hybrid-mamba-notes/main/reports/gpu_p2p_vs_host_staging_20260911.html)), [FIELD_NOTES §11](FIELD_NOTES.md#11-pcie-p2p-vs-host-staging-smh--measured-22-decode-2026-09-11) |
| 2026-08-28 | vLLM 0.28.0 + #54165 + #50885 + `_dense_kv_rows()`, LMCache 0.5.4rc5, DFlash2 K=7 | [report](reports/qwen38_0280_dflash2_lmcache_20260828.html) ([preview](https://htmlpreview.github.io/?https://raw.githubusercontent.com/uraniumchonk/vllm-hybrid-mamba-notes/main/reports/qwen38_0280_dflash2_lmcache_20260828.html)), section below |
| 2026-08-19 | vLLM 0.27.1, drafter comparison (DFlash2, DSpark, MTP) | [report](reports/qwen38_int4_spec_drafter_compare_20260819.html) ([preview](https://htmlpreview.github.io/?https://raw.githubusercontent.com/uraniumchonk/vllm-hybrid-mamba-notes/main/reports/qwen38_int4_spec_drafter_compare_20260819.html)) |
| 2026-08-18 | FP8 on RTX 3090 and RTX 3080 | [3090](reports/qwen38_fp8_forum_post_3090_20260818.html) ([preview](https://htmlpreview.github.io/?https://raw.githubusercontent.com/uraniumchonk/vllm-hybrid-mamba-notes/main/reports/qwen38_fp8_forum_post_3090_20260818.html)), [3080](reports/qwen38_fp8_forum_post.html) ([preview](https://htmlpreview.github.io/?https://raw.githubusercontent.com/uraniumchonk/vllm-hybrid-mamba-notes/main/reports/qwen38_fp8_forum_post.html)) |
| 2026-08 and earlier | vLLM 0.25–0.28: MTP + prefix cache + LMCache failure modes, compatibility matrix, symptom lookup, upstream index | [FIELD_NOTES.md](FIELD_NOTES.md) |

### The vLLM 0.28.0 TP2 stack (2026-08-28)

```
vLLM 0.28.0
  + #54165 (DFlash is not EAGLE for mamba last-block)
  + #50885 (FlashInfer native FULL decode CUDA graphs)
  + _dense_kv_rows() for packed W4/W8 drafts
LMCache 0.5.4rc5  LMCacheMPConnector kv_both
prefix cache ON
spec = DFlash2-W4A16-GPTQ  method=dflash  K=7
mamba-cache-mode=align
block-size 1600 / chunk-size 1600 / max-num-batched-tokens 2048
gpu-memory-utilization 0.94
```

n=1 decode tok/s on 2026-08-28, same INT4 target, 2× RTX 3090:

| type | no DFlash | DFlash2 W4A16 K=7 | |
|------|-----------|----------------|--|
| code | 71 | **268** | 3.8× |
| realjob | ~70 | **165** | 2.4× |
| mixed | 70 | **97** | 1.4× |
| prose | 70 | 76 | 1.1× |

Do not run stock 0.28.0 with LMCache + DFlash. Do not pass `--kv-offloading-*` next to
LMCacheMPConnector.

| vLLM | LMCache | Spec | Result |
|------|---------|------|--------|
| 0.28.0 + #54165 + #50885 | 0.5.4rc5 | DFlash2 K=7 | worked (2026-08-28) |
| 0.28.0 stock | on | DFlash2 | #53505 retrieve salad |
| 0.28.0 stock | off | DFlash2 | PIECEWISE; code/mixed slow |
| 0.27.1 | off | DFlash2 | daily driver before 2026-08-28 (no retrieve) |
| 0.25.1 | 0.5.1 | off | daily driver without spec |

DSpark drafter: [RadixArk/Qwen3.8-27B-DSpark](https://huggingface.co/RadixArk/Qwen3.8-27B-DSpark) (2026-08-19 comparison).

## Appendix: engine patches

Results of the patches in [llm-engine-qwen-optimization](https://github.com/uraniumchonk/llm-engine-qwen-optimization).

### Decode step time

![Decode step time per stage, 25.1 to 15.8 ms](images/step_time_by_stage_20261128.svg)

Bars show the fastest run of each stage; the table has the range. Rows are cumulative.
One step is one speculative round: the drafter proposes 7 tokens and the target verifies
them. Greedy sampling, 1 request, 300 tokens, LMCache off, on a test instance; code, prose
and mixed prompts, 2 reps each. All rows measured 2026-11-28 on the current hardware
(Ryzen 9 5900X, both GPUs at a 300 W limit and unlocked by gpu-unlock, CPU governor
`schedutil`).

| Stage | ms per step | Runs |
|---|---|---|
| vLLM 0.33.0, no patches, upstream defaults (drafter attention on FlashInfer) | 25.11–26.03 | 6 |
| + patch set v1: E003, E005, E006a/b/c, E031, FlashInfer PCIe IPC all-reduce | 18.25–18.29 | 6 |
| + E042–E047 and upstream's Triton GDN decode kernel | 16.78–16.89 | 3 |
| + E052, E053 = patch set v2 | 15.81–15.84 | 6 |

Each range is the minimum and maximum wall step time of those runs. The chart's 25.1 ms
and 15.8 ms are the fastest run of the first and last rows, shown to 0.1 ms. The
median of the six runs is 25.42 ms unpatched, 18.27 ms for v1, and 15.83 ms
for v2. v1's repeat arm in the same window was 18.25–18.31 ms, median 18.27 ms.

The third row comes from an earlier window of the same day, in which v1 read 18.33–18.36
and v2 15.80–15.82 ms.

With a long context (one decode request per context, same day), ms per step:

| Context | No patches | v1 | v2 |
|---|---|---|---|
| 16K | 26.01 | 19.47 | 16.56 |
| 64K | 27.92 | 20.98 | 18.09 |
| 128K | 29.11 | 22.95 | 20.10 |

What v2 costs, what it leaves unchanged, and what is open:

- Output is not bitwise identical to v1: top-20 decode logit KL 4.71e-4 over 1,125 greedy
  tokens (top-1 agreement 99.56%, test instance) and 4.42e-4 over 915 tokens (99.45%, live
  instance). The same tree with a fresh compile cache reads about 4.5e-4.
- KV pool: 393,229 tokens without patches, 486,666 with v1, 466,666 with v2 (20,000 below
  v1). E044's own A/B read 489,333 → 470,666 (−18,667); the other switches were not split out.
- Prefill is unchanged: cold prefill at 16K / 64K / 128K runs at 2,748 / 2,166 / 1,888
  tokens per second without patches and 2,764 / 2,174 / 1,885 with v2.
- First token after a prefix hit, 50 new tokens on a 16K / 64K / 128K context: 166 / 940 /
  562 ms without patches (hits end on a 1,600-token block, so 262 / 1,469 / 408 tokens are
  computed again), 127 / 114 / 223 ms with v1, 83 / 106 / 197 ms with v2.
- Open: 4 requests of 62K tokens asked twice, LMCache off. In the second round the engine
  without patches and v1 served all four from the prefix cache (decode wall 2.97 s and
  2.46 s); v2 computed one of the four again in the one run we have (decode wall 28.3 s).
  Cause not examined. With a test LMCache attached, v2's second round took 2.20 s.
- Open: 4 concurrent cold prompts of 1K to 16K tokens, test instance, LMCache off. Mean
  prefill tok/s at 4K is 1,483.1 without patches and 1,218.1 with v2. The p99
  first-token time of the four requests in that cell is 5.836 s and 5.785 s. The run record also places v1 at
  1,219 beside those two. The 4K × 4 v1 reading on the live instance, LMCache on, is
  1,218.9 tok/s, a different instance from the pair above. Cause not examined.
- E041 is not in v2. kv_probe was not run on v2. More than 4 concurrent requests and
  preemption were not measured.
- 2026-11-28 method: one test instance, LMCache off, frozen prompts, quiet machine. A
  4-request short-prompt step time is four copies of one prompt. Mixed
  prompts are a batch tok/s, not an engine step. The long-context 4-request cold wall
  mixes later prefills into the clock and is not a decode step. Unit groups E042, E043,
  E044, E047, E052, and E053 passed on the v2 tree (6 of 6).

#### Earlier: 2026-11-03/04 on the previous hardware

![Decode step time per optimization stage](images/step_time_by_stage_20261107.svg)

Measured with a Ryzen 5 5600 and both GPUs at a 250 W limit. The same unpatched 0.33.0 read
27.10–27.47 ms then and 25.11–26.03 ms on 2026-11-28.
Bars show the fastest run of each stage; the table has the range. Rows are cumulative.
"No patches" means none of our E-patches; the 0.28.0 row still has the upstream backports
#54165 and #50885. One step is one speculative round: the drafter proposes 7 tokens and
the target verifies them. Greedy sampling, 1 request, 300 tokens, LMCache off, on a test
instance; code, prose and mixed prompts, 2 reps each.

| Stage | ms per step | Date |
|---|---|---|
| vLLM 0.28.0 + backports, drafter on FlashInfer | 27.6–31.0 | 2026-11-03 |
| vLLM 0.33.0 unpatched | 27.10–27.47 | 2026-11-03 |
| + E003 | 21.77–22.10 | 2026-11-03 |
| + E005 | 21.0–21.3 | 2026-11-03 |
| + E006a/b/c | 19.74–19.91 | 2026-11-04 |
| + CPU governor `performance` | 19.58–19.71 | 2026-11-04 |
| + FlashInfer PCIe IPC all-reduce (the 2026-11-04 production set) | 19.28–19.42 | 2026-11-04 |
| for reference: vLLM 0.33.0 without speculative decoding | 14.23–14.31 | 2026-11-03 |

The step without speculation is shorter but yields one token per step.

### Tokens per second: 0.33.0 without patches vs 0.33.0 with patches

![Decode tok/s per stream, 0.33.0 without patches vs 0.33.0 with patches (v2)](images/typev2_toks_033_nopatch_vs_v2_20261128.svg)

Decode tok/s per stream, typev2 suite, 256 max tokens, temperature 0, sent straight to a
test instance with LMCache off. Both sides measured 2026-11-28 on the same hardware, 2
repeats each; the table has the mean and the two readings.

How the suite is built and read: [typev2 method](https://github.com/uraniumchonk/llm-engine-qwen-optimization/blob/main/skills/measurement/references/typev2-method.md).
numeric is a ceiling at about 100% draft acceptance. realjob and chitchat use our private
records and a drafter calibrated on our traffic, so build your own corpus to compare.

| Type | Streams | 0.33.0, no patches (readings) | 0.33.0 + patches v2 (readings) | Change |
|---|---|---|---|---|
| code | 1 | 269.4 (257.3, 281.4) | 434.4 (410.6, 458.1) | +61% |
| code | 4 | 228.6 (226.7, 230.4) | 294.9 (290.2, 299.5) | +29% |
| numeric | 1 | 312.1 (307.7, 316.6) | 507.4 (507.2, 507.6) | +63% |
| numeric | 4 | 262.3 (261.3, 263.3) | 351.1 (348.1, 354.2) | +34% |
| mixed | 1 | 105.1 (102.7, 107.4) | 164.7 (163.0, 166.4) | +57% |
| mixed | 4 | 92.7 (91.8, 93.5) | 122.5 (121.1, 124.0) | +32% |
| prose | 1 | 78.3 (72.1, 84.6) | 129.6 (126.8, 132.3) | +65% |
| prose | 4 | 69.2 (68.7, 69.8) | 90.8 (89.7, 91.8) | +31% |
| realjob | 1 | 177.2 (175.4, 178.9) | 281.6 (281.5, 281.6) | +59% |
| realjob | 4 | 101.3 (87.0, 115.6) | 146.3 (118.3, 174.3) | +44% |
| chitchat | 1 | 65.8 (61.3, 70.2) | 106.2 (99.2, 113.2) | +62% |
| chitchat | 4 | 60.7 (59.0, 62.4) | 83.5 (82.0, 84.9) | +37% |

- "No patches" is the PyPI wheel with upstream defaults: drafter attention on FlashInfer,
  prefix hits on whole 1,600-token blocks, no PCIe IPC all-reduce, no fastokens.
- The percent column and the chart labels are decode tok/s per stream. +29–44% at 4 streams
  is that per-stream range. +18–41% below is aggregate tok/s of the whole 4-stream batch.
- The two realjob readings at 4 streams are far apart on both sides.
- Tokens per second of the whole 4-stream batch, time to first token included: numeric
  847 → 1,088, code 571 → 670, prose 214 → 286, mixed 324 → 420, realjob 187 → 252,
  chitchat 144 → 203 (+18% to +41%).
- v1 → v2 through the production front end with LMCache on, 1 stream, same day: numeric
  440.5 → 506.1, code 360.5 → 441.4, mixed 153.6 → 174.6, prose 115.3 → 121.6, realjob
  242.4 → 281.2, chitchat 84.3 → 110.0.

#### Earlier: 0.28.0 without patches vs 0.33.0 with patches (2026-11-04, previous hardware)

![Decode tok/s per stream, 0.28 vs 0.33](images/typev2_toks_028_vs_033_20261107.svg)

Decode tok/s per stream, typev2 suite, 256 max tokens, temperature 0, through the
production front end with LMCache on.

How the suite is built and read: [typev2 method](https://github.com/uraniumchonk/llm-engine-qwen-optimization/blob/main/skills/measurement/references/typev2-method.md).
numeric is a ceiling at about 100% draft acceptance. realjob and chitchat use our private
records and a drafter calibrated on our traffic, so build your own corpus to compare.

- 0.28.0, no patches: the 2026-08-28 stack, measured 2026-09-11, mean of 3 runs (range in
  brackets).
- 0.33.0 + patches: E003/E005/E006 + LMCache 0.5.6 + E014, measured 2026-11-04, 1 run,
  before the PCIe IPC switch.

| Type | Streams | 0.28.0, no patches (range) | 0.33.0 + patches | Change |
|---|---|---|---|---|
| code | 1 | 265.3 (259.6–268.7) | 374.5 | +41% |
| code | 4 | 176.6 (173.5–180.0) | 192.4 | +9% |
| numeric | 1 | 290.9 (285.2–293.8) | 413.7 | +42% |
| numeric | 4 | 215.7 (213.8–218.0) | 247.2 | +15% |
| mixed | 1 | 97.0 (93.1–101.6) | 137.0 | +41% |
| mixed | 4 | 76.1 (73.2–79.3) | 84.8 | +11% |
| prose | 1 | 74.3 (66.0–79.7) | 103.1 | +39% |
| prose | 4 | 56.3 (54.7–57.3) | 68.1 | +21% |
| realjob | 1 | 159.1 (142.9–167.6) | 224.0 | +41% |
| realjob | 4 | 77.9 (72.9–85.1) | 82.9 | +6% |
| chitchat | 1 | 64.5 (59.3–67.4) | 89.3 | +39% |
| chitchat | 4 | 62.9 (50.1–88.0) | 98.2 | +56% |

- realjob and chitchat resend the same conversation history (no anti-cache nonce), as
  the 2026-09-11 runner did, so the whole prompt can hit the prefix cache.
- 2026-11-04: inter-token latency p50 19.4–20.3 ms at 1 stream, 29.9–32.2 ms at 4 streams;
  draft acceptance 3,911 / 12,397 = 0.315.
- Setting differences on 2026-09-11: gpu-memory-utilization 0.88, max-num-seqs 6,
  `--mamba-cache-mode align`. Both dates ran at 250 W. The three 2026-09-11 runs differ by
  about ±3%.
- Production sampling (temperature 0.7, top_p 0.88, top_k 20), 300 tokens, 1 request:
  vLLM 0.28.0 on 2026-11-03 code 207.5–209.3, prose 50.4–52.4, mixed 98.2–102.3 tok/s;
  vLLM 0.33.0 + patches on 2026-11-04 code 266.9–284.2, prose 69.0–72.1, mixed
  143.0–144.2 tok/s.
