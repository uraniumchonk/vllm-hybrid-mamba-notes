# vLLM hybrid Mamba / GDN field notes

Benchmarks, configurations, and failure modes for hybrid Gated DeltaNet models on vLLM + LMCache (**2× RTX 3090, TP2 over PCIe with peer-to-peer through a switch, no NVLink**). Last updated **2026-12-12**.

> **Companion repo:** Patch files, per-patch cards, and the coding-agent porting guide live in [llm-engine-qwen-optimization](https://github.com/uraniumchonk/llm-engine-qwen-optimization) (`qwen4-35b-a3b/` and `qwen3.8-27b/`). This repo holds the detailed measurements and history.

### Quick navigation

| Section | Era | What's inside |
|---|---|---|
| [**Qwen4-35B-A3B**](#qwen4-35b-a3b-live-since-2026-12-05-v21-since-2026-12-12) | **Live (v2.1)**<br>*(12&#8209;05;<br>v2.1&nbsp;12&#8209;12)* | v2 vs v1 (replay, typev2, long prompts to 254K),<br>upstream → v1 → v2, step ladder, 35B vs 27B, FP8 PLE, LMCache, KV pool, MoE noise |
| [**Traps on this stack**](#traps-on-this-stack) | Ongoing | Build, torch.compile, profiler, CPU load, and determinism pitfalls |
| [**Qwen3.8-27B stack**](#qwen38-27b-stack-patch-set-v2-2026-11-28--2026-12-05) | Previous<br>*(08 → 12&#8209;05)* | Patch set v2 results, LMCache, and earlier unpatched<br>TP2/TP4/P2P/drafter sweeps (folded) |
| [**History & older reports**](#history) | Archive | Chronological stack timeline, HTML reports, and [FIELD_NOTES.md](FIELD_NOTES.md) |

---

<a id="qwen4-35b-a3b-live-since-2026-12-05"></a>
<a id="qwen4-35b-a3b-live-since-2026-12-05-v2-since-2026-12-11"></a>

## Qwen4-35B-A3B (live since 2026-12-05, v2.1 since 2026-12-12)

Replaced Qwen3.8-27B on the same two RTX 3090s on **2026-12-05 07:47**; **v2** live from **2026-12-11 09:51**; **v2.1** live since **2026-12-12 06:18**.

> **v2.1 status:** live since 2026-12-12 06:18: v2 plus three patches (the scheduler-race guard completed, an RTX 3090 tile table for QSA attention, a fitted draft-head correction) and LMCache's in-memory tier at 24 GiB instead of 48. The charts and tables below show v2 of 2026-12-11; v2.1 was measured against v2 only on a sampled replay (next section), so they are not redrawn.
>
> **v2:** its first run on 2026-12-11 (06:05 to 07:54) was rolled back after broken replies; the cause was the prefix cache, not v2's decoding: cached recurrent state is laid out by the draft count (3 in v1, 4 in v2) and the LMCache key does not carry it, so the two builds read each other's state. The store is now emptied at every switch between builds.

- **Architecture & PLE:** 35B MoE (256 routed experts, 8 routed + 1 shared ≈ 3B active), 40 layers (`3 GDN + 1 QSA`), 1 MTP layer, and a 20.5 GB FP8 n-gram table (PLE) read from NVMe every step off the critical path.
- **v1 (previous, 12-05 → 12-11):** the 2026-12-05 stack plus three 12-06 to 12-08 updates—Qwen's 12-07 MTP weights (INT4 like the checkpoint), 3 greedy drafts at 1–2 req / 2 from 3 up, and two LMCache connector fixes.
- **v2 (12-11 09:51 → 12-12 06:18):** same model folder, LMCache, and serving flags; adds 4 probabilistic drafts at 1–2 req / 2 from 3 up (cut to each request's top-k / top-p with block verification), 11 new kernel/lm_head/IPC switches, and a scheduler-race guard (`AssertionError: Chained block copies`). Lossless by construction.
- **v2.1 (live since 12-12 06:18):** v2 plus patches 44–46 (guard completion, sm_86 QSA tile table, draft-head correction folded into the pruned draft lm_head; our fitted file is not published) and LMCache L1 24 GiB. The QSA table is not bit-identical to v2's.
- **Patches & findings:** [llm-engine-qwen-optimization/qwen4-35b-a3b](https://github.com/uraniumchonk/llm-engine-qwen-optimization/tree/main/qwen4-35b-a3b) (v2 and v2.1 patches in [`pr71659-23ead69`](https://github.com/uraniumchonk/llm-engine-qwen-optimization/tree/main/qwen4-35b-a3b/vllm/pr71659-23ead69)) · [FIELD_NOTES §11c](FIELD_NOTES.md#11c-qwen4-35b-a3b-v2-drafting-kernels-and-a-scheduler-race-2026-12-08-to-2026-12-11).

### v2.1 against v2 (2026-12-12, one session)

Both frozen trees in one test session before the swap, each with its production flags, KV pool 561,182 tokens; sampled replay of 81 of our agent requests (not published). Change paired by request, 95% bootstrap interval over requests:

| Build | 1 req<br>*(decode tok/s)* | 1 req<br>*(step)* | 4 req<br>*(per-stream tok/s)* |
|---|---:|---:|---:|
| **v2** | 399.4 | 8.110&nbsp;ms | 217.5 |
| **v2.1** | **408.2**<br>*(+2.2%; −0.4 to +4.9)* | **8.068&nbsp;ms**<br>*(−0.5%; −0.8 to −0.2)* | **225.8**<br>*(+3.8%; +1.6 to +6.1)* |

The 1-request tok/s interval includes zero. Aggregate at 4 requests 676.8 → 689.8 tok/s (+1.9%, one pass each); 0 errors in 81 requests in each of the four passes. The three patches were not timed one by one in the engine ([v2.1 cards](https://github.com/uraniumchonk/llm-engine-qwen-optimization/blob/main/qwen4-35b-a3b/vllm/pr71659-23ead69/README.md#cards-v21-patches-4446-in-production-since-2026-12-12)).

### v2 against v1 (window f35, 2026-12-11)

Test window f35 (2026-12-11 06:15–06:45): v1 first, then v2, each a fresh engine on the production model folder with the same test LMCache pair, emptied before each arm; nothing else loaded on the GPUs. **One run per version** under usual background load (1-minute load ~8–18).

**Sampled replay of our own traffic** (41 recorded agent requests at their own sampling settings, 1 req at a time, no added load; `decode tok/s = output tokens after first / decode time`, pooled):

| Version | Decode tok/s | Step | Accepted drafts / step |
|---|---:|---:|---:|
| v1 *(3 greedy drafts)* | 339.7 | 8.56&nbsp;ms | 1.919 |
| **v2** *(4 sampled drafts)* | **387.9** *(+14.2%)* | **8.24&nbsp;ms** | **2.211** |

v2's step is shorter even though it drafts one token more, and it accepts 15% more draft tokens per step. This replay and the tables below are the v2-vs-v1 comparison; the temperature-0 sweep further down compares with window 37 and undersells v2 on sampled traffic.

![Qwen4-35B-A3B output types (typev2), v1 vs v2: decode tok/s at 1 request](images/qwen4_35b_typev2_v1_to_v2_20261211.svg)

**Output types (`typev2`)**, 256 max tokens, temperature 0, thinking off, 2 repeats in one run (mean shown). `1 req` = per-stream decode tok/s; `4 req` / `8 req` = batch aggregate tok/s (TTFT included):

| Type | 1 req<br>*(v1 → v2)* | 4 req<br>*(v1 → v2)* | 8 req<br>*(v1 → v2)* |
|---|---:|---:|---:|
| **numeric** | 483.2 → **646.4**<br>*(+33.8%)* | 1,090.5 → **1,171.8**<br>*(+7.4%)* | 1,702.7 → **1,869.5**<br>*(+9.8%)* |
| **code** | 435.3 → **534.7**<br>*(+22.8%)* | 800.2 → **863.9**<br>*(+8.0%)* | 1,309.1 → **1,398.3**<br>*(+6.8%)* |
| **prose** | 251.9 → 259.0<br>*(+2.8%)* | 675.3 → 683.6<br>*(+1.2%)* | 1,055.2 → 1,093.2<br>*(+3.6%)* |
| **mixed** | 307.8 → 324.4<br>*(+5.4%)* | 777.8 → 798.7<br>*(+2.7%)* | 1,234.8 → 1,225.7<br>*(−0.7%)* |
| **realjob** † | 315.4 → 337.6<br>*(+7.0%)* | 481.1 → 504.2<br>*(+4.8%)* | 748.9 → 706.6<br>*(−5.6%)* |
| **chitchat** † | 216.5 → 234.6<br>*(+8.4%)* | 389.5 → 343.0<br>*(−11.9%)* | 633.0 → 568.3<br>*(−10.2%)* |

- At 1 request the aggregate (TTFT included) moves `+29.0%` numeric, `+16.5%` code, `+5.0%` mixed, `+2.5%` realjob, `+2.2%` prose, `−8.8%` chitchat (`chitchat` stops at 44–57 tokens, so aggregate is mostly TTFT).
- **† Repeat spread:** in other windows the same build's `realjob` and `chitchat` cells moved by up to ~30% between repeat runs (`code` and `numeric` under 3%), so one run does not separate builds on those two types.

![Qwen4-35B-A3B long prompts, v1 vs v2: decode tok/s at 16K to 254K prompt tokens and 1K to 8K output tokens](images/qwen4_35b_long_prompts_v1_to_v2_20261211.svg)

**Long prompts**, 1 request, prompts of 16,374 / 65,527 / 131,062 / 253,885 tokens, output forced to 1K / 4K / 8K tokens, server-default sampling (temp 0.7, top-p 0.88, top-k 20). Decode tok/s with accepted draft tokens/step below:

| Prompt | Output 1K<br>*(v1 → v2)* | Output 4K<br>*(v1 → v2)* | Output 8K<br>*(v1 → v2)* |
|---:|---:|---:|---:|
| **16K** | 300.0 → **332.0**<br>*(1.58 → 1.84)* | 319.7 → **387.1**<br>*(1.73 → 2.25)* | 333.0 → **371.8**<br>*(1.84 → 2.14)* |
| **64K** | 317.3 → **384.5**<br>*(1.74 → 2.29)* | 355.2 → 347.2<br>*(2.06 → 1.95)* | 360.4 → **425.3**<br>*(2.10 → 2.58)* |
| **128K** | 331.3 → **377.3**<br>*(1.89 → 2.27)* | 353.7 → 361.6<br>*(2.09 → 2.13)* | 379.4 → **419.0**<br>*(2.31 → 2.64)* |
| **254K** | 349.7 → 355.1<br>*(2.11 → 2.16)* | 352.3 → **395.7**<br>*(2.12 → 2.54)* | 348.0 → **429.0**<br>*(2.09 → 2.76)* |

- **Decode stays flat with context length** on both versions: `300–380 tok/s` (v1) and `332–429 tok/s` (v2) from 16K to 254K. v2 leads in 11 of 12 cells (`+1.5%` to `+23.3%`); `64K × 4K` is `−2.3%` where v2 acceptance dipped in this run.
- **One run per cell:** single decode cells moved up to ~20% between repeat runs in other windows (mostly acceptance on sampled output). Read the rows, not one cell.

**Time to first token** (3 requests per prompt size in the same f35 run):

| Prompt | v1 TTFT | v2 TTFT | v1 prefill<br>*(prompt tok/s)* | v2 prefill<br>*(prompt tok/s)* |
|---:|---:|---:|---:|---:|
| **16K** | 1.53–1.60&nbsp;s | 1.59–1.76&nbsp;s | 10,247–10,680 | 9,321–10,329 |
| **64K** | 6.40–6.52&nbsp;s | 6.59–6.96&nbsp;s | 10,050–10,244 | 9,410–9,941 |
| **128K** | 13.19–13.34&nbsp;s | 13.56–13.88&nbsp;s | 9,827–9,938 | 9,444–9,665 |
| **254K** | 27.18–27.46&nbsp;s | 28.13–28.92&nbsp;s | 9,245–9,341 | 8,778–9,024 |

v2 was 2.7–10% slower in this single run (9,200–10,700 prompt tok/s for v1 vs 8,800–10,300 for v2); repeat runs elsewhere were within 2%, so this run makes no claim about prefill speed either way.

### Upstream vs our patches, 1 to 8 requests

![Qwen4-35B-A3B on 2x RTX 3090: upstream build without patches vs our patches, aggregate tok/s at 1-8 requests](images/qwen4_35b_toks_upstream_vs_patches_20261211.svg)

The chart shows the two ends: the upstream build without patches from **window 37** (2026-12-05) and v2 from **window f35** (2026-12-11; live until v2.1 on 2026-12-12, which this sweep did not run), the same six prompts at temperature 0. Machine load differs between the two windows, so the tables below keep each window's arms together and give ratios within one window only. *(The 2026-12-05 chart with all three arms of window 37 remains in [`images/`](images/qwen4_35b_toks_upstream_vs_patches_20261205.svg).)*

**Window 37 (2026-12-05)** — all three arms back-to-back, one run per level. Aggregate tok/s with decode step time below:

| Requests | No patches<br>*(MTP off)* | Third-party README<br>*(MTP 1)* | Our patches<br>*(MTP 2)* | vs no patches | vs third-party |
|---:|---:|---:|---:|---:|---:|
| **1** | 125.1<br>*(7.92&nbsp;ms)* | 173.1<br>*(10.08&nbsp;ms)* | **282.0**<br>*(7.49&nbsp;ms)* | **2.25×** | **1.63×** |
| **2** | 222.3<br>*(8.87&nbsp;ms)* | 293.1<br>*(11.31&nbsp;ms)* | **457.8**<br>*(8.36&nbsp;ms)* | **2.06×** | **1.56×** |
| **4** | 387.1<br>*(10.16&nbsp;ms)* | 523.7<br>*(12.96&nbsp;ms)* | **741.4**<br>*(10.46&nbsp;ms)* | **1.92×** | **1.42×** |
| **8** | 630.7<br>*(12.40&nbsp;ms)* | 779.4<br>*(16.62&nbsp;ms)* | **1,130.3**<br>*(13.61&nbsp;ms)* | **1.79×** | **1.45×** |

- **No patches:** PR #71659 with only the `sm86` fix, NCCL P2P off, no custom all-reduce, MTP off, BF16 KV, upstream synchronous PLE read (short step, 1 token/step).
- **Third-party README:** same build with MTP 1 and settings from [tonyd2wild/Qwen4-35B-A3B-RTX3090](https://github.com/tonyd2wild/Qwen4-35B-A3B-RTX3090) for cards without NVLink; `0.76–0.80` accepted drafts/step.
- **Our patches:** 2026-12-05 production stack with test LMCache attached (`1.15–1.20` accepted drafts/step; without LMCache in the same window: `267.5 / 450.9 / 722.9 / 1,124.2 tok/s`). All three arms read PLE from the same NVMe.

**Window f35 (2026-12-11)** — same temperature-0 sweep on v1 and v2, one run per level. Aggregate tok/s with decode step and accepted drafts/step below:

| Requests | v1<br>*(3 / 2 greedy drafts)* | v2<br>*(4 / 2 sampled drafts)* | v2 vs v1 |
|---:|---:|---:|---:|
| **1** | 322.3<br>*(8.08&nbsp;ms, 1.71)* | **340.1**<br>*(7.39&nbsp;ms, 1.68)* | +5.5% |
| **2** | 488.5<br>*(9.17&nbsp;ms, 1.59)* | 481.0<br>*(8.89&nbsp;ms, 1.63)* | −1.5% |
| **4** | 781.1<br>*(10.38&nbsp;ms, 1.33)* | **817.5**<br>*(9.61&nbsp;ms, 1.27)* | +4.7% |
| **8** | 1,171.2<br>*(13.30&nbsp;ms, 1.32)* | 1,171.2<br>*(12.43&nbsp;ms, 1.20)* | 0.0% |

- **Temperature-0 caveat:** v2's sampled drafts lose ~10% vs greedy drafts at temperature 0 (1.6% of our traffic in the week before the swap). Use this sweep to compare with window 37; use the replay, `typev2`, and long-prompt tables above for v2 on real traffic.
- **Shorter step at every level (−0.3 to −0.9 ms):** holds even while drafting 4 tokens instead of 3 at 1–2 req, driven by the new kernel, `lm_head`, and communication switches (not separated by this sweep).

### Step time per patch stage

![Qwen4-35B-A3B decode step time per patch stage: 9.7 to 7.4 ms (v2)](images/qwen4_35b_step_time_by_stage_20261211.svg)

One request, cumulative stages across test windows (chart labels rounded to 0.1 ms):

| Stage | Window | Step<br>*(ms)* | Accepted<br>/ step | Per&#8209;stream<br>tok/s | Runs |
|---|---:|---:|---:|---:|---:|
| PR build, PCIe IPC all-reduce, MTP 1<br>*(our switches off)* | 3 | 9.67 | 0.94 | 200.3 | 1 |
| + TP sample broadcast, text embeds, short GDN prefill<br>+ NVFP4 draft lm_head, local argmax | 3 | 8.33 | 0.95 | 233.6 | 1 |
| + PLE async read (SN850X, 32 threads),<br>MTP 2 | 10 | 9.02 | 1.20 | 243.4 | 1 |
| + small-M dense GEMM | 10 | 8.35 | 1.20 | 263.9 | 1 |
| + fused MoE (≤ 16 tokens)<br>+ fused epilogues, PLE overlap | 18 | 7.67<br>*(7.66,&nbsp;7.68)* | 1.17–1.18 | 282.2<br>284.7 | 2 |
| + fused MoE rounds 2 &amp; 3 (≤ 32 tokens)<br>+ less host work between graphs | 28 | 7.47<br>*(7.47,&nbsp;7.48)* | 1.12–1.13 | 283.8<br>285.5 | 2 |
| Merged build, serving flags, test LMCache<br>*(2026-12-05 production)* | 37 | 7.49 | 1.17 | 290.2 | 1 |
| **v2: MTP 4 (1–2 req), sampled drafts,**<br>**11 new switches, scheduler guard**<br>*(production 2026-12-11 to 12-12)* | **f35** | **7.39** | **1.68** | **362.7** | **1** |

- Window 3 predated the six-prompt sweep (1-req ran only `code` with PLE on a slower NVMe); windows 10+ cover all six prompts.
- Row 3 changes three things together (async PLE reader, faster NVMe, MTP 1 → 2): MTP 2 lengthens the step slightly while raising per-stream tok/s from 233.6 to 243.4.
- Rows 6 and 7 run the same kernels; row 7 adds serving flags (`--max-num-seqs 8`, `--prefix-match-unit 64`, prefill graphs, LMCache).
- Row 8 also uses Qwen's 2026-12-07 MTP weights and verifies 5 positions/step instead of 3. Like the other rows it comes from the temperature-0 sweep, where v2 accepts fewer drafts than on sampled traffic (`2.21` accepted/step in the replay above).

### Setup & measurement details

<details>
<summary><strong>Production stack configuration (v2.1, since 2026-12-12) &amp; model checkpoints</strong></summary>

```
vLLM PR #71659 (Qwen4 MoE support; approved, not in a release on 2026-12-11), head 23ead69
  torch 2.14 + CUDA 13, FlashInfer 0.7.6
  + sm86 fix: the fused GDN decode kernel gets enable_pdl only when it is set (needed to start)
  ported from the 27B set:
  + TP rank-0 sample broadcast                                VLLM_MEOW_TP_SAMPLE_BCAST=1
  + text-only steps skip the multimodal embedding merge       VLLM_FAST_TEXT_EMBEDS=1
  + short prefill steps run GDN on one recurrent kernel       VLLM_GDN_SHORT_PREFILL_MAX=256
  + MTP draft tokens by local argmax on each TP rank          speculative-config use_local_argmax_reduction
                                                              (v1 only; v2 samples its drafts, below)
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
  new in v2 (2026-12-11):
  + MTP drafts sampled from the draft distribution cut to     VLLM_MEOW_DRAFT_TRUNC=1, VLLM_MEOW_DRAFT_FASTPROB=2,
    the request's top-k / top-p, built in two kernels from    VLLM_MEOW_DRAFT_TOPK=1, VLLM_MEOW_DRAFT_TRUNC_KMAX=32
    the top 32 candidates per TP rank
  + draft lm_head cut to the 65,536 tokens our model emits    VLLM_MEOW_DRAFT_VOCAB=<token id list>
    most (the target still verifies every draft)
  + target lm_head: INT8 screen of all rows, top candidates   VLLM_MEOW_EXACT_HEAD=1
    recomputed in BF16 with a proof, full row as fallback
  + MTP input projections held whole on each TP rank          VLLM_MEOW_MTP_FC_REPL=1
  + decode all-gathers and the rank-0 broadcasts through      VLLM_MEOW_IPC_AG=1
    FlashInfer's PCIe IPC all-gather instead of NCCL
  + TP all-reduce fused into the next hyper-connection        VLLM_MEOW_AR_COMBINE=1
    combine + RMSNorm (bit-identical)
  + GDN multi-token verify split over more CTAs on SM86       VLLM_MEOW_GDN_SPLIT=1
  + fused MoE round 4, build mask 32 (shared-expert           VLLM_MEOW_MOE_FUSED_V4=32
    prefetch in the small-M kernel)
  + a prefix-cache hit ending inside a block taken in the     VLLM_MEOW_COW_GUARD (on by default)
    same schedule call waits one step (Chained block copies)
  new in v2.1 (2026-12-12):
  + the guard also holds a hit on a block given a prefix-     (same switch)
    cache entry in the same call (lookahead allocation)
  + split-K tile table for QSA attention on sm_86             VLLM_MEOW_QSA_SM86 (on by default)
  + a fitted rank-16 correction folded into the pruned        VLLM_MEOW_HEAD_FIX=<fitted file>,
    draft lm_head rows at load (our file is not published)    VLLM_MEOW_HEAD_FIX_MODE=fold
  uncensored switch (E059 card in the patch repo, qwen4-35b-a3b/vllm/pr71659-23ead69;
  production runs it through unpublished research code):
  + refusal directions removed, second model name, a = 1.5    VLLM_MEOW_ABL_VEC=<heretic-ablation.safetensors>
  upstream switches:
  all-reduce: FlashInfer PCIe IPC                             VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1
  MTP draft lm_head in NVFP4                                  speculative-config draft_lm_head_quantization nvfp4
LMCache 0.5.6 built from the sdist, multiprocess server, --separate-object-groups, --chunk-size 1088,
  --l1-size-gb 24 (48 until 2026-12-12; a full KV pool is 12.5 GiB of cached attention objects)
  + the 27B set: E014 (LMCACHE_MEOW_CKPT_K=4), E030, E033, E034
  + read locks taken again on retrieve                        LMCACHE_MEOW_RETRIEVE_RELOCK=1
  + recurrent states released after each store                LMCACHE_MEOW_EVICT_STORED=1
  + connector fixes of 2026-12-06 and 12-08, set in the vLLM  LMCACHE_MEOW_OFFER_PIN=1, LMCACHE_MEOW_HIT_OFFER=1
    process (not published): states are stored only
    from blocks handed over in the same step and pinned until
    written; a request that starts on a GPU prefix hit at a
    chunk boundary also offers the state at that boundary
target   Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE: routed experts INT4 (group 32), PLE table FP8,
         everything else BF16; --engram-config.disk_offload true, PLE table on a WD SN850X NVMe;
         since 2026-12-07 with Qwen's updated MTP weights (experts INT4 group 32 like the rest) and
         the zh_hant component of LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA merged into lm_head
spec     MTP, index_share_for_mtp_iteration true; 4 draft tokens at 1-2 requests, 2 from 3 up
         (num_speculative_tokens_per_batch_size [[1,2,4],[3,512,2]]);
         draft_sample_method probabilistic, rejection_sample_method block
         (2026-12-05: 2 draft tokens; 2026-12-07 to 12-11: 3 at 1-2 requests, 2 from 3 up, greedy)
KV cache BF16; max-model-len 262144 / max-num-seqs 8 / gpu-memory-utilization 0.906 /
         max-num-batched-tokens 4352; VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128
         (0.92 and the 512 MiB default until 2026-12-12 07:46; see Traps on this stack)
prefix   --prefix-match-unit 64, --prefix-cache-retention-interval 4352,
         kv_load_failure_policy recompute
graphs   prefill CUDA graphs at 16 sizes from 1 to 512 tokens
```

| Role | Repo |
|---|---|
| Target | [Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE](https://huggingface.co/Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE) |
| Official release | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) |
| DFlash2 drafter *(typev2 comparison only)* | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) |

The target's code and tokenizer files are the official ones; its `config.json` differs from the BF16 release only in the quantization block and the PLE dtype. The production folder since 2026-12-07 (all three builds) adds two changes: the MTP layer from Qwen's "Update MTP weights (1207)" commit of the official release, quantized the same way, and the `zh_hant` component of [LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) v2.0 merged into `lm_head` (it lowers Simplified-Chinese tokens in Traditional-Chinese answers). The 2026-12-05 numbers on this page come from the checkpoint as published; the v1 and v2 numbers from the production folder.

</details>

<details>
<summary><strong>How these numbers were taken (rig, test windows, speed sweep)</strong></summary>

- **Machine:** 2× RTX 3090 24 GB on PCIe without NVLink, TP2, both cards at a 300 W limit, Ryzen 9 5900X, 125 GB RAM. No other GPU, card count, or machine.
- **GPU interconnect:** P2P on through a PCIe Gen4 switch (Broadcom PEX88096), NVIDIA open kernel modules 610.43.02 with the GeForce P2P patch; about 26 GB/s per direction. Setup, gains and traps: [hardware/pcie-p2p.md](https://github.com/uraniumchonk/llm-engine-qwen-optimization/blob/main/hardware/pcie-p2p.md).
- **Test windows:** each window is one session with the live server stopped and arms run back-to-back, numbered from the evening of 2026-12-04 to 07:33 on 2026-12-05. Changes are compared within a single window where possible. Same-arm variance reached up to 6.6% between windows (windows 2 vs 3, 1 request) and 3.8% within one window (window 18).
- **v2 windows:** the v2 work ran its own series of windows, f1 to f37 (2026-12-10 to 12-11). Window f35 is the public v1-vs-v2 run: 2026-12-11 06:15–06:45, v1 then v2, one run each, no unpublished code switched on. The FIELD_NOTES numbers of other f windows are marked with their window.
- **Speed sweep:** the six prompts from [tonyd2wild/Qwen4-35B-A3B-RTX3090](https://github.com/tonyd2wild/Qwen4-35B-A3B-RTX3090) (code, prose, a list, arithmetic, product text, translation), each behind a random prefix so prefix cache never helps; 512 output tokens, `ignore_eos`, temperature 0, thinking off. At `n` concurrent requests the sweep runs `ceil(6/n)` rounds covering all six prompts. Aggregate tok/s = all output tokens / wall time (TTFT included); one run per level unless noted.
- **Step time:** `1000 × (1 + accepted draft tokens per step) / per-stream decode tok/s`, from the same sweep. MTP 2 verifies 3 positions per step; MTP 1 verifies 2. In the sampled replay, step time = decode time / number of draft steps.
- **Sampled replay (v1 vs v2):** 41 requests recorded from our own agent traffic (prompts and sampling settings as sent; not published), replayed one at a time against a fresh engine; the same 41 for both versions.

</details>

### Output types: 35B vs 27B (`typev2`)

[`typev2`](https://github.com/uraniumchonk/llm-engine-qwen-optimization/blob/main/skills/measurement/references/typev2-method.md) suite sent directly to the test server (256 max tokens, temp 0, 2 repeats, mean shown). 35B arms ran in window 39 (2026-12-05); 27B column is patch set v2 from 2026-11-28 ([Qwen3.8-27B stack](#qwen38-27b-stack-patch-set-v2-2026-11-28--2026-12-05)). `1` = per-stream decode tok/s; `1*` = aggregate tok/s (TTFT included) when content timing was absent; `4` = 4-stream batch aggregate.

| Prompt type | 27B v2<br>*(DFlash2 K=7)*<br>*(1 / 4 streams)* | 35B baseline<br>*(MTP off)*<br>*(1\* / 4 streams)* | 35B DFlash2 K=7†<br>*(public drafter)*<br>*(1\* / 4 streams)* | 35B 12-05 prod<br>*(MTP 2)*<br>*(1 / 1\* / 4)* |
|---|---:|---:|---:|---:|
| **numeric** | 507.4 / 1,088.1 | 124.7 / 396.9 | 602.1 / 1,634.8 | 329.1 / 309.5 / 929.1 |
| **code** | 434.4 / 670.4 | 124.1 / 393.9 | 281.1 / 780.2 | 334.5 / 283.8 / 774.7 |
| **realjob** | 281.6 / 252.4 | 103.8 / 264.0 | 203.7 / 453.8 | **291.7** / 235.9 / **501.7** |
| **mixed** | 164.7 / 419.9 | 123.5 / 393.8 | 258.1 / 661.7 | **299.6** / 284.3 / **787.6** |
| **prose** | 129.6 / 285.8 | 124.2 / 399.3 | 267.2 / 626.4 | **260.2** / 247.2 / **693.1** |
| **chitchat** | 106.2 / 202.8 | 114.2 / 344.2 | 224.5 / 524.0 | **238.1** / 140.3 / **473.3** |

- **MTP 2 is consistent across types:** 238–335 tok/s at 1 stream across all six categories. DFlash2 peaks on predictable text (`numeric` 602 tok/s) and sits at or below MTP 2 on prose, mixed, realjob, and chitchat.
- **† Not like-for-like:** the 35B DFlash2 column used the public uncalibrated drafter (the 27B drafter was calibrated on our traffic) with only ported patches, async PLE, and dense GEMM—without PLE overlap, fused MoE, graph trims, or serving flags.
- **EOS stops:** in the production arm, `code` stopped at 86–87 tokens, `chitchat` at 50–62, and `prose` at 223–244 (suite does not ignore EOS), so their `1*` cells are heavily weighted by TTFT. `realjob` and `chitchat` use our private records.

### FP8 vs BF16 PLE table

**Takeaway:** Same speed warm or cold at 1–8 requests, and quality differences fall inside the same-table rerun spread—so production keeps the **20.5 GB FP8** table (half the bytes of the 38.2 GB official BF16 table).

Test window 41 (2026-12-05). Warm order: FP8, BF16, BF16, FP8; cold arms evicted both tables from the page cache right before running.

| Arm | 1 req | 2 req | 4 req | 8 req | Step (1 req) |
|---|---:|---:|---:|---:|---:|
| FP8, warm, run 1 | 287.6 | 476.9 | 742.8 | 1,114.4 | 7.44&nbsp;ms |
| BF16, warm, run 1 | 283.2 | 462.8 | 732.8 | 1,094.0 | 7.54&nbsp;ms |
| BF16, warm, run 2 | 283.1 | 452.9 | 727.6 | 1,138.8 | 7.51&nbsp;ms |
| FP8, warm, run 2 | 284.8 | 485.3 | 738.6 | 1,148.7 | 7.46&nbsp;ms |
| FP8, cold | 287.1 | 463.4 | 744.8 | 1,091.1 | 7.55&nbsp;ms |
| BF16, cold | 285.2 | 467.3 | 727.0 | 1,128.4 | 7.56&nbsp;ms |

Teacher-forced top-5 logprobs on frozen token IDs (bench: 885 tokens; chat: 7,300 reply tokens across 48 prompts; `VLLM_MEOW_MOE_DET_ALIGN=1` enabled so repeats within one server match, isolating the between-start floor):

| Comparison | Bench KL5 | Bench top-1 | Chat KL5 | Chat top-1 |
|---|---:|---:|---:|---:|
| FP8 start 1 vs FP8 start 2 *(floor)* | 0.0066 | 0.966 | 0.0260 | 0.956 |
| FP8 start 1 vs BF16 start 1 | 0.0078 | 0.965 | 0.0272 | 0.953 |
| FP8 start 1 vs BF16 start 2 | 0.0085 | 0.964 | 0.0266 | 0.955 |
| BF16 start 1 vs BF16 start 2 *(floor)* | 0.0080 | 0.967 | 0.0141 | 0.976 |

### Long conversations with LMCache

**Short agent turns on cached history** — parent builds 16K / 64K / 128K tokens (16,244 / 65,377 / 130,926 prompt tokens); 3 branches add +50 or +200 tokens of text (76–98 or 221–240 prompt tokens with chat template). Server TTFT, median of 3 branches (baseline in window 32 vs production across 4 arms in window 37):

| History | No turn patches<br>*(+50 tok)* | No turn patches<br>*(+200 tok)* | Production (4 runs)<br>*(+50 tok)* | Production (4 runs)<br>*(+200 tok)* |
|---:|---:|---:|---:|---:|
| **16K** | 124.7&nbsp;ms | 120.3&nbsp;ms | **42.9–45.2&nbsp;ms** | **54.3–60.9&nbsp;ms** |
| **64K** | 157.5&nbsp;ms | 161.4&nbsp;ms | **50.4–54.1&nbsp;ms** | **53.5–58.8&nbsp;ms** |
| **128K** | 203.4&nbsp;ms | 203.0&nbsp;ms | **62.3–67.1&nbsp;ms** | **68.9–73.0&nbsp;ms** |

- Production range spans the medians of four window-37 arms with the same flags.
- **Cold prefill (no cache):** 140,905 tokens in **16.4 s** (2 runs, window 22, ~8,570 prompt tok/s); 70,919 tokens in 8.0–8.2 s. By comparison, 27B v2 prefilled 128K at ~1,885 tok/s.

**Concurrent restores under load** — 6 agents × 140K-token prefix, 6 rounds = 36 restores from LMCache (1 run per arm):

| Arm | Failed requests |
|---|---:|
| LMCache with 27B patch set *(window 36)* | 2 of 36 |
| + retrieve relock &amp; kv_load_failure_policy: recompute *(window 36)* | **0 of 36** |
| Production stack *(window 37)* | **0 of 36** |

- **Root cause:** local-skip lookup (`E033`) sent a lookup with a local hit that went stale before retrieve; the server had released read locks on the skipped chunks, another agent evicted them, and retrieve failed with `Some keys not found during retrieve`. Retrieve relock re-acquires locks on retrieve; `kv_load_failure_policy: recompute` replaces vLLM's default `fail` so any missed load recomputes instead of erroring.

### KV pool

| Setup | Model | KV<br>dtype | Max len | Seqs | Util | LMCache | Pool<br>tokens |
|---|---|---|---:|---:|---:|---|---:|
| **35B 12-05**<br>*(window 37)* | Qwen4-35B-A3B | BF16 | 262,144 | 8 | 0.92 | attached | **597,328** |
| **35B v1**<br>*(window f35)* | Qwen4-35B-A3B | BF16 | 262,144 | 8 | 0.92 | attached | 583,418 |
| **35B v2**<br>*(window f35)* | Qwen4-35B-A3B | BF16 | 262,144 | 8 | 0.92 | attached | **561,182** |
| **27B v2**<br>*(2026-12-02)* | Qwen3.8-27B | FP8 | 256,000 | 6 | 0.86 | off | 462,666 |

- Start-log readings (not a controlled comparison; settings differ beyond the model).
- v2 gives up 22,236 tokens (3.8%) against v1 in the same window; memory of its new buffers and the fourth draft position was not broken down.
- **Why BF16 KV on 35B:** FP8 KV expanded the pool to 995,039 tokens (at 0.94 without LMCache, window 25), but slowed decode by **5.6 / 7.5 / 7.9 / 8.8%** at 1 / 2 / 4 / 8 requests (window 20, 2 runs per arm).

### MoE determinism floor

Two runs of the same build diverge far more on 35B MoE than on dense 27B:
- **Two server starts (same build):** top-5 KL **0.0066–0.0080** on bench passages and **0.014–0.026** on chat replies (vs 27B's bit-identical repeats with the same compile cache, or top-20 KL ~4.5e-4 on a fresh cache; metrics differ in scale, but 35B's floor is still 1–2 orders of magnitude higher).
- **Within one server:** upstream MoE alignment places tokens via an atomic counter. With `VLLM_MEOW_MOE_DET_ALIGN=1`, repeats became bit-identical (**560/560** prompt positions, **14/14** generations; window 13), costing **23%** at 1 req and **18%** at 8 req (`253.8 → 196.2` and `1,041.7 → 859.1 tok/s`). Kept off in production.
- **Rule:** compare patches on this model against a same-tool rerun floor, never against zero.

### Not tested

- Other GPUs, NVLink, > 2 cards, or a second machine.
- More than 8 concurrent requests in decision runs; preemption.
- Thinking mode on (every sweep ran with thinking off).
- Task benchmarks (quality here is NLL and KL5 on short passages and chat replies).
- FP8 KV with LMCache in production; DFlash2 with a drafter calibrated on our traffic.
- v1 vs v2 at more than one run per version on public code only (window f35 is one run).
- Most rows are single runs (see spread notes in *How these numbers were taken*).

---

## Traps on this stack

- **LMCache 0.5.6 wheel vs torch 2.14:** PyPI's `lmcache.cuda_ops` is built for torch 2.13, fails to import on 2.14, and silently falls back to plain torch copies. Build 0.5.6 from the sdist against your torch.
- **LMCache blend vs separate object groups:** 0.5.6 cannot combine blend mode with `--separate-object-groups`; GDN hybrids require separate object groups.
- **Stored-state layout changes:** `VLLM_KV_GROUP_SIZE` and the MTP draft count both change what LMCache stores (the cached GDN and PLE state is laid out by the draft count), and its key carries neither. Give each layout a fresh L2 directory, or empty the store at every switch between builds: on 2026-12-11 two builds (3 and 4 drafts) sharing one store restored each other's state and gave broken first replies.
- **QSA prefill workspace on 24 GB cards:** each prefill call asks for `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` (default 512) as one block; with 317–358 MiB free it failed and the engine exited (production 2026-12-06, nine test runs). The start-up profile touches the same budget, so lower both: 128 MiB with utilization 0.906 kept the KV pool at 561,182 tokens for 1.2% of prefill speed at 254K tokens ([numbers](https://github.com/uraniumchonk/llm-engine-qwen-optimization/blob/main/qwen4-35b-a3b/README.md#before-you-change-these-for-your-machine)).
- **`torch.compile` AOT cache keys on source, not env vars:** switches read at trace time stay frozen in the cached graph; read switches at run time.
- **`nsys` node-level tracing distortion:** stretched a 27.6 ms step to 35.7 ms on vLLM 0.28.0. Trust kernel times from `nsys`, take wall step times without the profiler.
- **CPU contention:** check `uptime` and `top` before measuring. On 27B, background CPU load added 2–3 ms per step; on 35B (window f35, [FIELD_NOTES §11c](FIELD_NOTES.md#11c-qwen4-35b-a3b-v2-drafting-kernels-and-a-scheduler-race-2026-12-08-to-2026-12-11)), busy processes on all 24 hardware threads at normal priority lengthened the 1-req step by 20% (v1) and 25% (v2), while 24 at `nice 19` or 12 at normal priority cost 2–3%.
- **Compile-cache & instance variance (27B):** same tree + same compile cache gives bit-identical greedy logits across restarts; a fresh cache reads top-20 KL ~4.5e-4. On 2026-11-28, the same v1 build on live vs test instances also differed (973 tokens, top-1 99.38%, KL 4.52e-4, step 18.08 vs 18.27 ms; cause not examined). Compare two versions on one kind of instance.

---

## Qwen3.8-27B stack (patch set v2, 2026-11-28 → 2026-12-05)

Live stack until Qwen4-35B-A3B replaced it on 2026-12-05 (Qwen3.8-27B-AWQ-INT4 + DFlash2-W4A16-GPTQ K=7 on vLLM 0.33.0 + LMCache 0.5.6). Headline 2026-11-28 gains on Ryzen 9 5900X + 300 W unlocked 3090s: decode step **25.11–26.03 ms → 15.81–15.84 ms** (median 25.42 → 15.83 ms), per-stream decode **+57–65%** at 1 stream and **+29–44%** at 4 streams, GPU KV pool **393,229 → 466,666 tokens**.

All 27B configurations, charts, and tables are preserved below:

<details>
<summary><strong>1. Patch set v2 stack configuration &amp; checkpoints</strong></summary>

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

The ten switches added for v2 are the E042–E053 lines above (E053 is two variables) plus `VLLM_GDN_DECODE_KERNEL=triton`. PCIe IPC all-reduce was already a live flag on 2026-11-28.

| Role | Repo |
|---|---|
| Target | [cyankiwi/Qwen3.8-27B-AWQ-INT4](https://huggingface.co/cyankiwi/Qwen3.8-27B-AWQ-INT4) |
| DFlash2 BF16 | [incoai/Qwen3.8-27B-DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) |
| DFlash2 W4A16 GPTQ | Quantized from BF16 to W4A16 with our own chat text as calibration data, for acceptance rate. |

</details>

<details>
<summary><strong>2. Engine patches v2 benchmarks: decode step time (25.1 → 15.8 ms) &amp; typev2 tok/s (+57–65%)</strong></summary>

Results of the patches in [llm-engine-qwen-optimization](https://github.com/uraniumchonk/llm-engine-qwen-optimization).

#### Decode step time (2026-11-28)

![Decode step time per stage, 25.1 to 15.8 ms](images/step_time_by_stage_20261128.svg)

Bars show the fastest run of each stage; the table has the range. Rows are cumulative. One step is one speculative round (drafter proposes 7 tokens, target verifies). Greedy sampling, 1 request, 300 tokens, LMCache off, test instance; code, prose, and mixed prompts, 2 reps each. Measured 2026-11-28 (Ryzen 9 5900X, 300 W unlocked GPUs, CPU governor `schedutil`).

| Stage | ms per step | Runs |
|---|---:|---:|
| vLLM 0.33.0, no patches, upstream defaults (drafter on FlashInfer) | 25.11–26.03 | 6 |
| + patch set v1: E003, E005, E006a/b/c, E031, FlashInfer PCIe IPC all-reduce | 18.25–18.29 | 6 |
| + E042–E047 and upstream's Triton GDN decode kernel | 16.78–16.89 | 3 |
| + E052, E053 = patch set v2 | **15.81–15.84** | 6 |

Medians of the six runs: 25.42 ms unpatched, 18.27 ms v1 (same-window repeat 18.25–18.31, median 18.27 ms), and 15.83 ms v2. Row 3 comes from an earlier window the same day (v1 18.33–18.36, v2 15.80–15.82 ms).

Long context (one decode request per context, same day), ms per step:

| Context | No patches | v1 | v2 |
|---:|---:|---:|---:|
| 16K | 26.01 | 19.47 | 16.56 |
| 64K | 27.92 | 20.98 | 18.09 |
| 128K | 29.11 | 22.95 | 20.10 |

What v2 costs, leaves unchanged, and leaves open:

- **Numerically vs v1:** top-20 decode logit KL 4.71e-4 over 1,125 greedy tokens (top-1 99.56%, test instance) and 4.42e-4 over 915 tokens (99.45%, live instance). Same tree with a fresh compile cache reads ~4.5e-4.
- **KV pool:** 393,229 tokens unpatched → 486,666 v1 → 466,666 v2 (−20,000 vs v1; E044's own A/B read 489,333 → 470,666, −18,667).
- **Cold prefill unchanged:** 16K / 64K / 128K at 2,748 / 2,166 / 1,888 tok/s unpatched vs 2,764 / 2,174 / 1,885 with v2.
- **First token after prefix hit (+50 tokens on 16K / 64K / 128K):** 166 / 940 / 562 ms unpatched (1,600-token block granularity recomputes 262 / 1,469 / 408 tokens) → 127 / 114 / 223 ms v1 → 83 / 106 / 197 ms v2.
- **Open (4 × 62K repeated, LMCache off):** round 2 served all 4 from prefix cache on unpatched (2.97 s) and v1 (2.46 s), while v2 recomputed one of four (28.3 s, cause not examined). With test LMCache attached, v2 round 2 took 2.20 s.
- **Open (4 concurrent cold 4K prompts, LMCache off):** mean prefill tok/s 1,483.1 unpatched vs 1,218.1 v2 (p99 TTFT 5.836 s vs 5.785 s); v1 also read 1,219 beside them, and 1,218.9 live with LMCache on (cause not examined).
- E041 is not in v2; `kv_probe` not run on v2; > 4 concurrent requests and preemption not measured. Unit groups E042, E043, E044, E047, E052, and E053 passed 6/6 on v2.

#### Earlier step time: 2026-11-03/04 on previous hardware (Ryzen 5 5600, 250 W)

![Decode step time per optimization stage](images/step_time_by_stage_20261107.svg)

Same unpatched 0.33.0 read 27.10–27.47 ms then vs 25.11–26.03 ms on 2026-11-28.

| Stage | ms per step | Date |
|---|---:|---|
| vLLM 0.28.0 + backports (#54165, #50885), drafter on FlashInfer | 27.6–31.0 | 2026-11-03 |
| vLLM 0.33.0 unpatched | 27.10–27.47 | 2026-11-03 |
| + E003 | 21.77–22.10 | 2026-11-03 |
| + E005 | 21.0–21.3 | 2026-11-03 |
| + E006a/b/c | 19.74–19.91 | 2026-11-04 |
| + CPU governor performance | 19.58–19.71 | 2026-11-04 |
| + FlashInfer PCIe IPC all-reduce (2026-11-04 production set) | 19.28–19.42 | 2026-11-04 |
| *Reference: vLLM 0.33.0 without speculative decoding (1 tok/step)* | *14.23–14.31* | *2026-11-03* |

#### Tokens per second: 0.33.0 without patches vs 0.33.0 with patches (v2, 2026-11-28)

![Decode tok/s per stream, 0.33.0 without patches vs 0.33.0 with patches (v2)](images/typev2_toks_033_nopatch_vs_v2_20261128.svg)

Decode tok/s per stream, [`typev2`](https://github.com/uraniumchonk/llm-engine-qwen-optimization/blob/main/skills/measurement/references/typev2-method.md) suite (256 max tokens, temp 0, direct to test instance, LMCache off, 2 repeats each, mean + individual readings):

| Type | Streams | 0.33.0, no patches<br>*(readings)* | 0.33.0 + patches v2<br>*(readings)* | Change |
|---|---:|---:|---:|---:|
| code | 1 | 269.4<br>*(257.3,&nbsp;281.4)* | 434.4<br>*(410.6,&nbsp;458.1)* | +61% |
| code | 4 | 228.6<br>*(226.7,&nbsp;230.4)* | 294.9<br>*(290.2,&nbsp;299.5)* | +29% |
| numeric | 1 | 312.1<br>*(307.7,&nbsp;316.6)* | 507.4<br>*(507.2,&nbsp;507.6)* | +63% |
| numeric | 4 | 262.3<br>*(261.3,&nbsp;263.3)* | 351.1<br>*(348.1,&nbsp;354.2)* | +34% |
| mixed | 1 | 105.1<br>*(102.7,&nbsp;107.4)* | 164.7<br>*(163.0,&nbsp;166.4)* | +57% |
| mixed | 4 | 92.7<br>*(91.8,&nbsp;93.5)* | 122.5<br>*(121.1,&nbsp;124.0)* | +32% |
| prose | 1 | 78.3<br>*(72.1,&nbsp;84.6)* | 129.6<br>*(126.8,&nbsp;132.3)* | +65% |
| prose | 4 | 69.2<br>*(68.7,&nbsp;69.8)* | 90.8<br>*(89.7,&nbsp;91.8)* | +31% |
| realjob | 1 | 177.2<br>*(175.4,&nbsp;178.9)* | 281.6<br>*(281.5,&nbsp;281.6)* | +59% |
| realjob | 4 | 101.3<br>*(87.0,&nbsp;115.6)* | 146.3<br>*(118.3,&nbsp;174.3)* | +44% |
| chitchat | 1 | 65.8<br>*(61.3,&nbsp;70.2)* | 106.2<br>*(99.2,&nbsp;113.2)* | +62% |
| chitchat | 4 | 60.7<br>*(59.0,&nbsp;62.4)* | 83.5<br>*(82.0,&nbsp;84.9)* | +37% |

- "No patches" = PyPI wheel with upstream defaults (drafter on FlashInfer, 1,600-token prefix blocks, no PCIe IPC, no fastokens).
- Whole 4-stream batch aggregate tok/s (TTFT included): numeric 847 → 1,088, code 571 → 670, prose 214 → 286, mixed 324 → 420, realjob 187 → 252, chitchat 144 → 203 (+18% to +41%). The two `realjob` 4-stream readings have wide spread on both sides.
- v1 → v2 through production front end with LMCache on (1 stream, same day): numeric 440.5 → 506.1, code 360.5 → 441.4, mixed 153.6 → 174.6, prose 115.3 → 121.6, realjob 242.4 → 281.2, chitchat 84.3 → 110.0.

#### Earlier tok/s: 0.28.0 without patches vs 0.33.0 with patches (2026-11-04, previous hardware)

![Decode tok/s per stream, 0.28 vs 0.33](images/typev2_toks_028_vs_033_20261107.svg)

Through production front end with LMCache on; 0.28.0 = 2026-08-28 stack (measured 2026-09-11, mean of 3 runs, range in brackets); 0.33.0 + patches = E003/E005/E006 + LMCache 0.5.6 + E014 (measured 2026-11-04, 1 run, before PCIe IPC; both at 250 W).

| Type | Streams | 0.28.0, no patches<br>*(range)* | 0.33.0 + patches | Change |
|---|---:|---:|---:|---:|
| code | 1 | 265.3<br>*(259.6–268.7)* | 374.5 | +41% |
| code | 4 | 176.6<br>*(173.5–180.0)* | 192.4 | +9% |
| numeric | 1 | 290.9<br>*(285.2–293.8)* | 413.7 | +42% |
| numeric | 4 | 215.7<br>*(213.8–218.0)* | 247.2 | +15% |
| mixed | 1 | 97.0<br>*(93.1–101.6)* | 137.0 | +41% |
| mixed | 4 | 76.1<br>*(73.2–79.3)* | 84.8 | +11% |
| prose | 1 | 74.3<br>*(66.0–79.7)* | 103.1 | +39% |
| prose | 4 | 56.3<br>*(54.7–57.3)* | 68.1 | +21% |
| realjob | 1 | 159.1<br>*(142.9–167.6)* | 224.0 | +41% |
| realjob | 4 | 77.9<br>*(72.9–85.1)* | 82.9 | +6% |
| chitchat | 1 | 64.5<br>*(59.3–67.4)* | 89.3 | +39% |
| chitchat | 4 | 62.9<br>*(50.1–88.0)* | 98.2 | +56% |

- `realjob` and `chitchat` resent the same conversation history (no anti-cache nonce), so prefix cache could hit.
- 2026-11-04: ITL p50 19.4–20.3 ms (1 stream), 29.9–32.2 ms (4 streams); draft acceptance 3,911 / 12,397 = 0.315.
- 2026-09-11 setting differences: `gpu-memory-utilization 0.88`, `max-num-seqs 6`, `--mamba-cache-mode align` (±3% across 3 runs).
- Production sampling (`temp 0.7`, `top_p 0.88`, `top_k 20`, 300 tokens, 1 req): vLLM 0.28.0 (2026-11-03) code 207.5–209.3, prose 50.4–52.4, mixed 98.2–102.3 tok/s; vLLM 0.33.0 + patches (2026-11-04) code 266.9–284.2, prose 69.0–72.1, mixed 143.0–144.2 tok/s.

</details>

<details>
<summary><strong>3. LMCache on the 27B stack (2026-11-04) &amp; when speculative decoding loses</strong></summary>

#### When speculative decoding loses

vLLM 0.33.0 on 2026-11-03, prose prompts, before E006c: 1 stream 73.7 tok/s with DFlash2 vs 70.4 without; 4 streams **168.5 tok/s** with DFlash2 vs **240.8** without (aggregate).

#### LMCache on the 27B stack

Measured 2026-11-04 (before E030, E033, E034, and v2; `kv_probe` was not run on v2). Test server with production flags; vLLM prefix cache reset before each request so hits come only from LMCache:

| Metric | Single object group<br>*(blend)* | Separate object groups<br>*(--separate-object-groups)* |
|---|---:|---:|
| 71,899-token prompt, L1 hit (70,400 cached) | 3.02&nbsp;s | **2.15&nbsp;s** |
| Same prompt, cold prefill | 48.6&nbsp;s | 48.6&nbsp;s |
| L2 prefetch after server restart | 1,132.6&nbsp;ms<br>*(88 keys)* | **409.8&nbsp;ms**<br>*(94 keys)* |
| L2 bytes per 1,600-token chunk per rank | 77,414,400 | 26,214,400 attn<br>+ 43,008,000 GDN<br>+ 8,192,000 drafter |

- With E014 (`K=4`), GDN and drafter objects store only at checkpoint chunks: test workload L2 bytes **−43%**, one 25K-token production request **−46%** ([E014 card](https://github.com/uraniumchonk/llm-engine-qwen-optimization/blob/main/qwen3.8-27b/lmcache/v0.5.6/README.md)).
- GPU checksums matched on store and retrieve (**0 mismatches**) across all three object groups.

</details>

<details>
<summary><strong>4. Earlier unpatched setup sweeps (Aug–Sep 2026): INT4 vs INT8, TP2 vs TP4, PCIe P2P, drafters</strong></summary>

**All charts in this block were measured without our engine patches** (E003, E005, E006, E014) and were not re-run on 2026-11-28. Charts omit `numeric` (ceiling at ~100% draft acceptance). Output types follow [`typev2`](https://github.com/uraniumchonk/llm-engine-qwen-optimization/blob/main/skills/measurement/references/typev2-method.md); full tables live in the HTML reports under [History](#history).

#### INT4 vs INT8, TP2 vs TP4

![2 vs 4 GPUs, INT4 vs INT8](images/gpus_int4_int8_decode_20261109.svg)

![2 vs 4 GPUs, INT4 vs INT8 at 8 streams](images/gpus_int4_int8_8streams_20261109.svg)

![2 vs 4 GPUs, INT4 vs INT8 on long prompts](images/gpus_int4_int8_prefill_20261109.svg)

vLLM 0.28.0, 2026-09-16, one run per bar, 256 max tokens, temp 0. 2 GPUs = TP2, 4 GPUs = TP4; INT4 = AWQ-INT4 + DFlash2 K=7; INT8 = W8A16 + DFlash2-W8 K=7. Three 2-GPU runs on 2026-09-11 differed by about ±3%.

#### PCIe P2P

The GeForce cards have no NVLink bridge; P2P comes from a PCIe switch plus NVIDIA's open kernel modules with the GeForce P2P patch ([how, and the traps](https://github.com/uraniumchonk/llm-engine-qwen-optimization/blob/main/hardware/pcie-p2p.md)).

![Host staging vs PCIe P2P, 2 GPUs](images/p2p_vs_host_staging_2gpu_20261109.svg)

vLLM 0.28.0, AWQ-INT4, DFlash2-W4A16-GPTQ K=7, typev2, 2× RTX 3090 on PCIe switch without NVLink (2026-09-11). Means of 2 runs (host staging) vs 3 runs (P2P). `realjob` ranges overlap (140.9–143.7 vs 142.9–167.6 tok/s). ITL p99 averaged across configs: 103.5 → 76.5 ms.

![P2P off vs on, 4 GPUs](images/p2p_prefill_4gpu_20261109.svg)

vLLM 0.28.0, AWQ-INT4, DFlash2 K=7, TP4 on 4× RTX 3090 (2026-09-16, one run per point). P2P off = `NCCL_P2P_DISABLE=1`, no custom all-reduce. Mean decode across 6 types: 164.4 tok/s with P2P on vs 103.8 off.

#### Drafters

![No drafter vs DFlash2, 4 GPUs](images/no_drafter_vs_dflash2_4gpu_20261109.svg)

AWQ-INT4 on 4× RTX 3090, vLLM 0.28.0 (2026-09-16, one run per point). Drafter is slower on prose; no-drafter run has no chitchat result.

![MTP vs DSpark vs DFlash2](images/drafters_mtp_dspark_dflash2_20261109.svg)

AWQ-INT4 target, 2× RTX 3090, same prompts, no LMCache. DFlash2 on vLLM 0.27.1 (2026-08-19), DSpark on 0.27.1 (2026-08-18), MTP on 0.25.1 (2026-08-19). MTP was turned off on 2026-08-19 after output corruption when agents switched ([`FIELD_NOTES.md`](FIELD_NOTES.md)).

</details>

---

## History

Chronological index of stacks and standalone reports:

| Date | Stack | Where |
|---|---|---|
| **2026&#8209;12&#8209;12**<br>06:18 → | Qwen4-35B-A3B **v2.1**: v2 + guard completion,<br>QSA tile table for sm_86, fitted draft-head correction;<br>LMCache L1 24 GiB;<br>07:46: QSA prefill workspace 128 MiB, utilization 0.906 | [v2.1 against v2](#v21-against-v2-2026-12-12-one-session) |
| **2026&#8209;12&#8209;11**<br>09:51 → 12&#8209;12 | Qwen4-35B-A3B **v2**: MTP 4 / 2 sampled drafts + block verify,<br>11 switches (lm_heads, kernels, IPC, MoE v4) + scheduler guard; LMCache 0.5.6, TP2;<br>a first run (06:05 → 07:54) was rolled back: the two builds shared LMCache state | • [v2 against v1](#v2-against-v1-window-f35-2026-12-11)<br>• [FIELD_NOTES §11c](FIELD_NOTES.md#11c-qwen4-35b-a3b-v2-drafting-kernels-and-a-scheduler-race-2026-12-08-to-2026-12-11) |
| **2026&#8209;12&#8209;05**<br>→ 12&#8209;11 | Qwen4-35B-A3B on vLLM PR #71659 + patches, MTP 2, LMCache 0.5.6, TP2;<br>from 12-07 (v1): Qwen's updated MTP weights and 3 / 2 greedy drafts | [Qwen4-35B-A3B](#qwen4-35b-a3b-live-since-2026-12-05-v2-since-2026-12-11) |
| **2026&#8209;11&#8209;28**<br>→ 12&#8209;05 | vLLM 0.33.0 patch set v2 (v1 + E042–E047, E052, E053) + 10 switches,<br>LMCache 0.5.6 + E014/E030/E033/E034, TP2 | [Qwen3.8-27B stack](#qwen38-27b-stack-patch-set-v2-2026-11-28--2026-12-05) |
| **2026&#8209;11&#8209;14**<br>→ 11&#8209;28 | vLLM 0.33.0 + E003/E005/E006/E031,<br>LMCache 0.5.6 + E014/E030/E033/E034, TP2 | [Qwen3.8-27B stack](#qwen38-27b-stack-patch-set-v2-2026-11-28--2026-12-05) |
| **2026&#8209;11&#8209;04**<br>→ 11&#8209;13 | vLLM 0.33.0 + E003/E005/E006, LMCache 0.5.6 + E014, TP2 | [patch cards](https://github.com/uraniumchonk/llm-engine-qwen-optimization) |
| **2026&#8209;09&#8209;16** | INT8 W8A16 on 4× RTX 3090 TP4, DFlash2-W8, 262K context;<br>NCCL symmetric-memory A/B | • [INT8 TP4 suite](reports/qwen38_int8_tp4_suite_20260916.html) ([preview](https://htmlpreview.github.io/?https://raw.githubusercontent.com/uraniumchonk/vllm-hybrid-mamba-notes/main/reports/qwen38_int8_tp4_suite_20260916.html))<br>• [4-card 3-model](reports/4card_3model_20260916.html), [symm-mem A/B](reports/symm_ab_20260916.md) |
| **2026&#8209;09&#8209;11** | PCIe P2P vs host staging: +22% decode on 2× RTX 3090 TP2 | • [report](reports/gpu_p2p_vs_host_staging_20260911.html) ([preview](https://htmlpreview.github.io/?https://raw.githubusercontent.com/uraniumchonk/vllm-hybrid-mamba-notes/main/reports/gpu_p2p_vs_host_staging_20260911.html))<br>• [FIELD_NOTES §11](FIELD_NOTES.md#11-pcie-p2p-vs-host-staging-smh--measured-22-decode-2026-09-11) |
| **2026&#8209;08&#8209;28** | vLLM 0.28.0 + #54165 + #50885 + \_dense_kv_rows(),<br>LMCache 0.5.4rc5, DFlash2 K=7 | • [report](reports/qwen38_0280_dflash2_lmcache_20260828.html) ([preview](https://htmlpreview.github.io/?https://raw.githubusercontent.com/uraniumchonk/vllm-hybrid-mamba-notes/main/reports/qwen38_0280_dflash2_lmcache_20260828.html))<br>• details below |
| **2026&#8209;08&#8209;19** | vLLM 0.27.1, drafter comparison (DFlash2, DSpark, MTP) | [report](reports/qwen38_int4_spec_drafter_compare_20260819.html) ([preview](https://htmlpreview.github.io/?https://raw.githubusercontent.com/uraniumchonk/vllm-hybrid-mamba-notes/main/reports/qwen38_int4_spec_drafter_compare_20260819.html)) |
| **2026&#8209;08&#8209;18** | FP8 on RTX 3090 and RTX 3080 | • [3090](reports/qwen38_fp8_forum_post_3090_20260818.html) ([preview](https://htmlpreview.github.io/?https://raw.githubusercontent.com/uraniumchonk/vllm-hybrid-mamba-notes/main/reports/qwen38_fp8_forum_post_3090_20260818.html))<br>• [3080](reports/qwen38_fp8_forum_post.html) ([preview](https://htmlpreview.github.io/?https://raw.githubusercontent.com/uraniumchonk/vllm-hybrid-mamba-notes/main/reports/qwen38_fp8_forum_post.html)) |
| **≤ 2026&#8209;08** | vLLM 0.25–0.28: MTP + prefix cache + LMCache failure modes,<br>compatibility matrix, symptom lookup | [FIELD_NOTES.md](FIELD_NOTES.md) |

<details>
<summary><strong>The vLLM 0.28.0 TP2 stack (2026-08-28)</strong></summary>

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

`n=1` decode tok/s on 2026-08-28, same INT4 target, 2× RTX 3090:

| Type | No DFlash | DFlash2 W4A16 K=7 | Speedup |
|---|---:|---:|---:|
| code | 71 | **268** | 3.8× |
| realjob | ~70 | **165** | 2.4× |
| mixed | 70 | **97** | 1.4× |
| prose | 70 | 76 | 1.1× |

Do not run stock 0.28.0 with LMCache + DFlash. Do not pass `--kv-offloading-*` next to `LMCacheMPConnector`.

| vLLM | LMCache | Spec | Result |
|---|---|---|---|
| 0.28.0 + #54165 + #50885 | 0.5.4rc5 | DFlash2 K=7 | worked (2026-08-28) |
| 0.28.0 stock | on | DFlash2 | #53505 retrieve salad |
| 0.28.0 stock | off | DFlash2 | PIECEWISE; code/mixed slow |
| 0.27.1 | off | DFlash2 | daily driver before 2026-08-28 (no retrieve) |
| 0.25.1 | 0.5.1 | off | daily driver without spec |

DSpark drafter: [RadixArk/Qwen3.8-27B-DSpark](https://huggingface.co/RadixArk/Qwen3.8-27B-DSpark) (2026-08-19 comparison).

</details>
