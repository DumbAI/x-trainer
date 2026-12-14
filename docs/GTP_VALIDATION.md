# Does x-trainer implement GTP? Validation against arXiv 2611.32057

Date: 2026-12-13. Code state: working tree on `master` (uncommitted). Paper: `docs/2611.32057.pdf` (v2).

## Verdict

**Yes, for the t = 1 slice of GTP:** parameter re-materialization in weight groups, with expert GTP (EGTP) and
expert parallelism (EP). This covers DP, FSDP and HSDP as special cases, plus the paper's main contribution:
per-GEMM scheduling with all three policies (C1/C2/C3), behind the paper's consumer interface. It also
implements alignment padding, AdamW and Muon on sharded weights, and reshardable checkpoints.

Four kinds of evidence support this:

1. **Code mapping:** the table below, with file and line references.
2. **Numerical parity:** 34/34 eight-GPU cases pass (`tests/test_gtp_parity.py`, rerun today). Every layout and
   ablation matches a single-GPU fp32 reference step for step, within reduction-order noise.
3. **Runtime schedule trace:** this records the actual gather, consume and wgrad events and checks them
   against the rules in §3.3 (below).
4. **Performance ablations** on 8× H100, against the paper's Figure 20 and its per-GEMM vs. FSDP comparison
   (below). Dense prefetching (+5%), C2 on dense layers (+3%) and C3 (+29% for MoE) all pay off. C1 and
   per-GEMM-vs-block scheduling show no throughput gain on one NVLink node. The paper attributes those gains
   to all-gathers that cross NVLink domains, so those claims cannot be checked on this machine.

**Not implemented:** everything that needs more than one NVLink domain or other hardware, plus a few runtime
features:

- the TP axis (t > 1) and SP;
- CP and sequence splitting;
- pipeline parallelism (PP);
- MXFP8/NVFP4 weight storage (H100 has no MXFP8 tensor cores; per-tensor E4M3 shards are available: `parallel.fp8`);
- NCCL NVLS user-buffer reduce-scatter;
- full-iteration CUDA graphs;
- optimizer-state partitioning across replicas;
- the distributed/hybrid Muon variants.

So x-trainer is a faithful GTP implementation for one node, not the full t × r design space. The paper's own
cost model (Eq. 3, t* = √(1.2·(h′/s)·(B_t/B_c))) favours t = 1 with thousands of tokens per GPU, which is the
regime here (8–16K tokens per GPU per micro-batch).

## Mechanism-by-mechanism

✅ = implemented and verified. ◐ = implemented differently, or in part. ✗ = not implemented.

### §2: the framework

| Paper | x-trainer | Evidence | |
|---|---|---|---|
| Weights split by rows (output dim) across a weight group of r GPUs. All-gather before each GEMM; reduce-scatter the gradient back to the shard | `ShardedWeight` (`xtrainer/dist/gtp.py:63`) | parity `gtp8`, `gtp4_rep2`, `gtp2_rep4` | ✅ |
| c/r replicas of each shard sync gradients once per step. r = 1 is DP, 1 < r < c is HSDP, r = c is FSDP | weight and replica groups (`dist/mesh.py:91-93`), `sync_grads` (`dist/grads.py:24`) | parity `ddp`, `gtp4_rep2`, `gtp2_rep4` | ✅ |
| Tensor-parallel degree t > 1 (column/row-parallel), SP activation re-materialization | not implemented: t = 1 only | — | ✗ |
| Small weights (norms, router) stay replicated. Small matrices may opt out of sharding (§4.1.1) | `Builder.replicated`; `parallel.replicate_numel` size threshold (`model/layers.py:33`). The paper picks per weight; this uses a size threshold | parity `gtp8_selective_replication` | ✅ |
| MoE: EP dispatch/combine all-to-all | `moe_comm.plan/dispatch/combine` (`dist/moe_comm.py:92-150`), dropless | `tests/test_moe_comm.py`, MoE parity | ✅ |
| EGTP: expert weights sharded over r_e GPUs at the same EP position in different EP groups, with a degree independent of dense r | `mesh.py:95-103`, `Builder.experts` | parity EP8, EP4×EGTP2, EP2×EGTP4, EP1×EGTP8, EP2×EGTP2×rep2 | ✅ |
| Long sequences split within and across weight groups (CP, §4.1.2) | not implemented | — | ✗ |
| Composition with PP (§6.3) | not implemented (the paper treats PP as orthogonal) | — | ✗ |

### §3: per-GEMM scheduling (the core contribution)

| Paper | x-trainer | Evidence | |
|---|---|---|---|
| Consumer interface (§3.2): the GEMM requests its view, waits only for its own weight, starts a later weight's all-gather, and runs. wgrad does not read W, so the view is released before wgrad and the gradient is handed back for reduce-scatter | `Runtime.materialize` / `done_forward` / `done_backward` (`gtp.py:346-366`); the ops in `dist/ops.py` (e.g. `_Linear`, `:35-54`) | trace: 0 of 68 wgrads ran with the view still held | ✅ |
| C1, dense: one chain. Consuming W_i prefetches W_i+1 in forward and W_i−1 in backward, with a short lookahead | `PrefetchChain` (`gtp.py:33-60`), `parallel.lookahead` | trace: wqkv→wo→next wqkv…; with lookahead 2, each consumer issues the weight 2 ahead | ✅ |
| C1, experts: separate GFC1 and GFC2 chains, each prefetching the next MoE block's weights | `chain("expert_fc1"/"expert_fc2")` (`layers.py:44`) | trace: w13→next block's w13, w2→next block's w2; with −C1 one chain alternates w13→w2→w13 | ✅ |
| Backward: the next all-gather is issued *before* dgrad, so it overlaps dgrad and wgrad | `materialize` prefetches before returning the view to dgrad | trace order: gather(W_i−1) → consume(W_i) → wgrad(W_i) | ✅ |
| Chains recorded in the first microbatch; recompute keeps its own order (§4.3) | phases `fwd`/`bwd`/`recompute`, `end_warmup` | trace: three recorded orders per chain. The view gathered for recompute is reused by dgrad (14 rather than 32 backward gathers) | ✅ |
| C2: a GEMM waits only on its own all-gather's completion event | `ShardedWeight.wait` (`gtp.py:156`). The −C2 switch waits on everything queued on the group's communicator (`gtp.py:349`), as the paper's ablation defines | parity `gtp8_no_consumer_waits` | ✅ |
| C3: one coalesced all-gather for all local experts of a grouped GEMM, with GFC1 and GFC2 kept separate | one `ShardedWeight` of shape [E_local, out, in]. The −C3 switch uses `ExpertSet` (one gather per expert) | trace: 1 gather per grouped GEMM (32 per step) vs. 16 per GEMM (512) with −C3 | ✅ |
| AG and RS of a weight group share one communicator; dense and expert collectives use separate streams (Fig. 9a) | one NCCL communicator per process group (`mesh.py` docstring) | — | ✅ |
| Reduce-scatter overlaps later backward GEMMs; gradient buffers are held only while needed (P2) | `enqueue_rs`, `parallel.max_inflight_rs` (`gtp.py:402`) | parity with 1, 2 and 6 in flight | ✅ |
| FSDP-style block hooks as the comparison baseline | `Unit`, `parallel.granularity = "block"` (`gtp.py:244`) | parity `gtp8_block_granularity`; trace: peak live views 9 vs. 4 per-GEMM | ✅ |

### §4: implementation details

| Paper | x-trainer | Evidence | |
|---|---|---|---|
| FP32 master shard; the low-precision shard is formed once per step and all-gathered as is (§4.2.1) | `shard` (fp32) and `compute` (bf16, or E4M3 for FP8 block linears) refreshed in `after_optimizer_step` | `tests/test_fp8.py::test_fp8_weight_shards` | ✅ |
| MXFP8/NVFP4 shard storage, with row-wise and column-wise layouts | Same structure, Hopper format: H100 has no MXFP8/NVFP4 tensor cores, so `parallel.fp8` stores the block linears' shards in per-tensor E4M3 (TE current scaling; amax reduced over the weight group so all shards share the full weight's scale), in a row-wise layout (W, forward) and a column-wise one (W^T, dgrad), both formed once per step. Gathers move the layout the consumer reads: row blocks, or column blocks of W^T via 2D copy-engine copies (`ShardedWeight.prefetch(layout)`). GEMMs are TE's, with E5M2 gradients | `tests/test_fp8.py` (gathered shards byte-identical to TE's quantization of the full weight, NCCL and copy-engine gathers; fused activation quantization byte-identical to TE's; FP8 ops vs BF16 ops; GTP8 FP8 run tracks BF16) | ◐ (per-tensor E4M3, not MXFP8) |
| Alignment padding (Eq. 5): trimmed before the GEMM, wgrad written into a zero-padded buffer, only logical rows in checkpoints (§4.2.2) | `padded_rows` (`gtp.py:83`), `view()`, `grad_out()`/`reduce_grad()`, `checkpoint._piece` | parity `gtp8_align32_padding`, `moe_ep4_egtp2_align32`, `muon_layer_sharded_gtp4_align32` | ✅ |
| Symmetric user buffers (§4.2.3) | AG side ("UB AG"): one symmetric-memory pool per weight group holds the stored shards, and all-gathers read peers' shards directly, moved by copy engines rather than SMs (`dist/copy_engine.py`). RS side: NCCL reduce-scatter in bf16 with FP32 accumulation into the shard gradient. A copy-engine version of the paper's one-shot RS (Fig. 8a: bf16 exchange into pooled staging buffers reused after a completion event, wgrad written straight into the buffer, local FP32 sum) was built and passed parity, but it was no faster than NCCL (57.4% vs. 57.2–57.6% MFU), so it was removed. NVLS in-switch reduction (`NCCL_ALGO=NVLS`) gave no gain | parity `gtp8_copy_engine*`, `gtp4_rep2_copy_engine`, `moe_ep4_egtp2_copy_engine`; +3.1 MFU points on 8B (`RESULTS.md` §4) | ◐ |
| Full-iteration CUDA graphs; capacity-bounded MoE buffers (§4.4) | not implemented: eager execution with `torch.compile` regions, dropless MoE with one host sync per layer | — | ✗ |
| AdamW directly on stored shards (§4.5.1) | `torch.optim.AdamW` fused, or `optim/adamw.py` with bf16 moments | all parity tests | ✅ |
| Global grad norm counts each element once (replicas de-duplicated, padding excluded) | `clip_grad_norm_` (`grads.py:65`): replicas weighted by 1/k; padding gradients are exactly zero | grad norms match the reference in every parity case | ✅ |
| Distributed optimizer: state partitioned over the c/r replicas, so 1/n per GPU | not implemented: each replica keeps full state for its shard (1/(t·r) per GPU). This costs nothing at r = world (all production runs here are GTP8 on 8 GPUs). Replica sync is a bucketed all-reduce after backward, not overlapped with it | — | ◐ |
| Muon, duplicated NS (§4.5.2) | `Muon._duplicated` (`optim/muon.py:122`) | parity `muon_dup_gtp8` | ✅ |
| Muon, layer-sharded NS: greedy cost-balanced homes, packed A2Av out and back | `Muon._layer_sharded` (`muon.py:142`) | parity `muon_layer_sharded_gtp8`, MoE layer-sharded | ✅ |
| Muon, distributed NS (Gram all-reduce), hybrid cost model, assigned-replica updates | not implemented: replicas all-reduce gradients and each runs NS | — | ✗ |
| Checkpoints record each shard's row offset and reload under any TP/GTP/EGTP/EP degree (§4.6) | `checkpoint.py`: offsets into the stacked logical tensor; optimizer state follows | parity GTP8→GTP2 and EP8→EP2×EGTP4 reshard; 30B save→resume reproduced the next step (loss 2.0474 vs. 2.0472) | ✅ |

## Runtime schedule trace

Script: `trace_sched.py` + `check_sched.py` (session scratchpad, not in the repo). It hooks
`ShardedWeight.prefetch`, `Runtime.materialize` and `reduce_grad`. The run is tiny-MoE with 4 layers on
2 GPUs (dense GTP2, EGTP2, 16 experts), traced at a steady-state step of 2 micro-batches. Checks:

1. No exposed gathers: every weight was in flight before its consumer asked for it.
2. Every gather was issued by a chain predecessor within `lookahead`.
3. GFC1 and GFC2 prefetch only along their own chains.
4. No view is held at wgrad.

| Variant | Checks | Gathers / step | Expert gathers | Peak live views + in flight |
|---|---|---|---|---|
| default (C1+C2+C3, lookahead 1) | pass | 68 (= consumes) | 32 | 4 |
| recompute | pass | 68 (fwd 36, recompute 18, bwd 14) | — | 7 |
| −C1 (shared expert chain) | pass; w13→w2→w13 | 68 | 32 | 3 |
| −C3 (per-expert gathers) | ordering pass; 16× gathers | 548 | 512 | 49 |
| block granularity (FSDP-style) | per-block gathers, no chains | 68 | 32 | 9 |
| copy-engine AG (+ the since-removed copy-engine RS), lookahead 2 | pass; consumers issue i+2 | 68 | 32 | 7 |

## Performance ablations (8× H100)

These use the paper's default NCCL path (lookahead 1, 2 reduce-scatters in flight, fp32 gradient reduction),
seq 4096, micro-batch 2, global batch 64. Each figure is the mean MFU over the last 3 of 6–8 steps
(`scripts/sweep.sh`); run-to-run noise is about ±0.5 points. The paper's numbers (Fig. 20) come from 256
GB300 GPUs with GTP64, EGTP4 across NVLink domains, and EP64.

| Removed | Dense Qwen3-8B, GTP8 | MoE 30B-A3B proxy (12 layers), GTP8 + EP4 × EGTP2 | Paper: DSV4-Pro / Internal-2T |
|---|---|---|---|
| nothing (full GTP) | 49.6% (repeat 49.5%) | 24.5% (repeat 24.2%) | 100% / 100% |
| −C1 (one expert chain) | n/a | 24.5% (±0%) | −12.2% / −4.4% |
| −C2 (wait for everything on the communicator) | 48.0% (−3.2%) | 24.5% (±0%) | −15.7% / −2.7% |
| −C3 (one all-gather per expert) | n/a | 17.4% (**−29%**) | −8.3% / −3.4% |
| −C1 −C2 | n/a | 24.4% (−0.4%) | −19.7% / −4.3% |
| −C1 −C2 −C3 | n/a | 17.9% (−27%) | −19.8% / −5.9% |
| no prefetch at all | 47.0% (−5.3%) | — | — |
| block granularity (FSDP-style) instead of per-GEMM | 49.8%, repeat 50.1% (+0.4 to +1.2%) | 25.2%, repeat 24.6% (+1.7 to +2.9%) | GTP 1.05–1.55× Megatron-FSDP (§5.4) |

**Reproduced:**

- Prefetching and consumer-specific waits (C2) pay off for dense layers (+5.3% and +3.2%).
- Coalescing expert all-gathers (C3) is essential: without it, each grouped GEMM issues 32 small
  latency-bound collectives (the paper's P3). That costs more here (−29%) than in the paper (−3 to −8%).

**Not reproducible at this scale:** the gains from C1 and C2 on experts, and per-GEMM scheduling beating
block-level scheduling. Here they are within noise, and block scheduling is even slightly faster. This is
consistent with the paper's own explanation:

- C1 exists to give *cross-domain* expert all-gathers (InfiniBand/RoCE, §4.1.3) a whole MoE block to finish.
  C2 stops GEMMs from queueing behind those slow prefetches.
- On one node every all-gather runs over NVLink and finishes well inside the preceding compute. So there is
  nothing for a longer window or a finer wait to hide, and block-level gathers are already covered.
- Per-GEMM scheduling's memory advantage (P2) is real: the trace shows peak live views of 4 vs. 9. But it is
  under 1 GB on the 8B model, small next to ~54 GB of activations.

Validating the paper's headline throughput claims would need multiple NVLink domains, with expert weight
groups that span them. On this machine, the measurement shows the implementation does not *lose* anything
against block scheduling while keeping per-GEMM memory behaviour, and that C3 and dense prefetch / C2 matter.
