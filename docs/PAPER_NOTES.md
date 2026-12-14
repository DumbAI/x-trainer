# Paper notes — Generalized Tensor Parallelism (GTP)

Source: `docs/2611.32057.pdf` — *Generalized Tensor Parallelism: Powering Trillion-Parameter LLM
Training at 10+ EFLOP/s* (Fan, Narayanan, … Korthikanti; NVIDIA, arXiv:2611.32057v2, Dec 2026).
Reference implementation lives in Megatron-Core + Transformer Engine. These notes capture what we
implement and how each idea maps onto x-trainer code.

## 1. The framework (Section 2)

Every linear layer is a GEMM with two inputs: activations `X` (one row per token) and weights `W`.

* **Partition** `W` along a hidden dim over a **t-group** (TP) and `X` along tokens over a **c-group**
  (DP if partitions hold whole sequences, CP if they split sequences). A layer spans `n = t·c` GPUs.
* **Re-materialize** either input with an all-gather just before the GEMM:
  * activations across the t-group → SP;
  * parameters across a **weight group** of `r ≤ c` GPUs → FSDP/ZeRO-3 (`r=c`), HSDP (`1<r<c`), DP (`r=1`).
* **GTP degree** `p = t·r`: each GPU stores `1/(t·r)` of each weight. The `c/r` weight groups are
  replicas and sync gradients once per optimizer step (like DP).

| Scheme | t | c | re-mat activations | re-mat params |
|---|---|---|---|---|
| DP / CP | 1 | n | – | – |
| TP (+SP) | n | 1 | (✓) | – |
| FSDP / ZeRO-3 | 1 | n | – | ✓ r=c |
| HSDP | 1 | n | – | ✓ 1<r<c |
| GTP | t | c | ✓ | ✓ r≤c |

* **MoE**: EP all-to-alls replace TP+SP's AG/RS for experts. **EGTP** applies the same param sharding
  to routed expert weights with its own degree `r_e`, configured independently of dense `r`.
  Small params (norms, router) stay **replicated**.
* Comm model (Eq. 2): param re-mat costs `γ_W = 1.5×` DP's gradient volume per microbatch
  (AG fwd + AG bwd + RS). `t* = sqrt(1.2·(h'/s)·(B_t/B_c))` → many tokens/GPU ⇒ `t*→1`.
  **On one 8×H100 node with thousands of tokens/GPU, `t=1` (pure GTP/EGTP) is the right choice**, so
  x-trainer v1 implements `t=1` and keeps TP/SP/CP as later milestones.
* Overlap budget (Eq. 4): `t_GEMM/t_AG = 2·s_e·B / (b·(1−1/r_e)·F)` — depends on **tokens per expert**,
  not weight size. Larger microbatch / larger EP ⇒ easier to hide expert all-gathers.
* Memory: weights+grads `2hh'/(t·r)`, optimizer state partitioned over all n GPUs.

## 2. Per-GEMM scheduling (Section 3) — the core contribution

Parameter AGs don't depend on prior compute, so they can be issued early. Tradeoffs:
P1 overlap, P2 memory (live views & grad buffers), P3 collective efficiency (latency vs coalescing).

**Consumer interface** (§3.2): each GEMM that reads a sharded weight *requests a view*:
wait for **its own** AG → issue AG of a later consumer's weight (prefetch) → run GEMM.
Forward / recompute / dgrad read `W`; **wgrad does not** (reads X, dY), so the view is released
before wgrad, then the full grad is handed back for **reduce-scatter** into the stored shard.

Three policies (§3.3):
* **C1 — prefetch chains**: a chain says which weight to all-gather next when one is consumed.
  Dense weights share one chain (consuming `W_i` prefetches `W_{i+1}` fwd / `W_{i−1}` bwd).
  Expert GFC1 and GFC2 have **separate chains**, each prefetching the *next MoE block's* GFC1/GFC2,
  giving slow (cross-domain) expert AGs a whole block to complete.
* **C2 — consumer-specific waits**: record an event right after each AG; a GEMM waits only on its
  own event, not on everything queued on the AG stream (FSDP-style module hooks wait for the whole unit).
* **C3 — coalesced expert AGs**: all local experts feeding one grouped GEMM are all-gathered in one
  collective (separately for GFC1 and GFC2).
* In bwd, issue the next AG **before dgrad** so it overlaps dgrad+wgrad; RS of wgrad overlaps later layers.
  AG and RS share one communicator (serialize).
* Ablations (Fig. 20): removing C1/C2/C3 costs 12/16/8 % (DSV4-Pro proxy), not additive.

## 3. Implementation details worth copying (Section 4)

* Groups: TP group, **weight group**, **replica group**, CP group (+ EP, expert weight group).
* GTP splits each (TP partition of a) weight **along rows** (output dim of `[out,in]`).
* **Selective sharding**: tiny weights stay replicated (no AG, no padding).
* **Alignment padding** (Eq. 5): `d̃ = a·r·ceil(d/(a·r))`, `Δd = d̃−d`, `d_local = d̃/r`
  (`a=32` MXFP8, `16` NVFP4, `1` BF16). GEMMs use only logical rows; wgrad writes into a zero-padded
  `d̃`-row buffer that is reduce-scattered; checkpoints store logical rows only; loading re-pads.
* **Low-precision storage**: optimizer updates FP32 master shards, then casts/quantizes each shard
  **once per step**; AGs move the low-precision shard (no per-microbatch re-quantize).
  On H100 we use **BF16 compute shards** (MXFP8/NVFP4 are Blackwell formats).
* **Prefetch-chain registration**: users may register chains; the rest use defaults. During the
  first forward each chain records successors/predecessors; **recomputation uses a separate cursor**
  (it visits layers in reverse but GEMMs within a layer in forward order).
* Buffer reuse via LIFO free lists / symmetric NCCL user buffers / CUDA graphs: performance
  plumbing we skip (PyTorch's caching allocator plays the free-list role).
* **AdamW** works directly on stored shards; grad-norm counts each element once (no replicas, no padding).
* **Muon** needs whole matrices: *duplicated NS* (AG momentum, NS everywhere, exact reference),
  *distributed NS* (Gram all-reduce per NS iter), *layer-sharded NS* (greedy home per matrix,
  packed all-to-all-v there and back). Hybrid: dense → duplicated/distributed, experts → layer-sharded.
* **Checkpointing**: each saved shard records its offset in the full weight → load under any degrees.

## 4. Evaluation highlights (Section 5)

* Loss parity with 3D parallelism over 1T tokens (mean |Δval loss| 0.0022 nats).
* 13.0 EFLOP/s on 12,288 GB300, 98% weak scaling. 1.05–1.55× MFSDP, 1.04× FSDP2, 1.27–1.31× 3D-PP.
* What we will reproduce at 8-GPU scale: (a) numerical parity vs. a single-GPU reference,
  (b) C1/C2/C3 ablations, (c) GTP vs. block-granular (FSDP-like) scheduling vs. DDP, (d) memory scaling.
