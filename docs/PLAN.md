# x-trainer — plan & design

Goal: a light-weight, modular, readable PyTorch training framework that implements the
**Generalized Tensor Parallelism (GTP)** paper (`docs/PAPER_NOTES.md`), then trains a dense and an MoE
open model on FineWeb-Edu on the local 8×H100 node.

Conventions: `docs/` = plan, memory, progress (read `docs/PROGRESS.md` first when resuming);
`output/` = results, logs, test/bench artifacts; big data = `$XT_DATA_DIR` (default
`/scratch-nvme/x-trainer-data`, local 28 TB NVMe; `/etc/hosts` is a file, `/home` is a 95%-full NFS).

## Choices

* **Model family: Qwen3** — one block implementation covers both architectures
  (GQA + per-head QK-RMSNorm + RoPE θ=1e6 + SwiGLU, Qwen3-MoE swaps the MLP for 128 experts top-8 with
  normalized top-k probs). Dense: **Qwen3-0.6B / 1.7B**. MoE: **Qwen3-30B-A3B** layer dims; a reduced-depth
  proxy (same layer dims, fewer layers — the paper's own proxy methodology) for the 8-GPU run, since
  full 30.5B × 16–18 B/param of weight+grad+Adam state exceeds 8×80 GB with activations.
  Correctness is checked against HF `transformers` (real Qwen3-0.6B weights; tiny random Qwen3-MoE).
* **Data: FineWeb-Edu sample-10BT**, Qwen3 tokenizer, documents joined by `<|endoftext|>`,
  uint32 token files + manifest, memory-mapped and packed to fixed-length sequences.
* **Parallelism on one node**: `t=1` (Eq. 3 ⇒ TP is not worth it with ≥8K tokens/GPU), dense GTP degree
  `r ∈ {1,2,4,8}` (r=1 ⇒ DDP, r=8 ⇒ FSDP-like), experts `EP × EGTP × expert-replica = 8`.
  TP/SP/CP are documented extension points, not v1 scope.
* BF16 compute shards (H100 has no MXFP8), FP32 master shards + optimizer state, FP32 (or BF16) grad RS.
* torch SDPA (flash backend) for attention; `F.grouped_mm` for experts; no CUDA graphs in v1.

## Package layout

```
xtrainer/
  config.py          dataclass configs (model / parallel / optim / data / train), TOML + CLI overrides
  dist/
    mesh.py          process groups: dense weight & replica groups, EP, expert weight & replica groups
    gtp.py           GTP runtime: ShardedWeight (storage, padding, AG, RS), PrefetchChain (C1),
                     consumer waits (C2), Runtime (phases fwd/bwd/recompute, pending-RS queue, flush)
    ops.py           consumer autograd ops: gtp_linear, gtp_grouped_linear (C3), gtp_embedding,
                     linear_cross_entropy (chunked, fused grad)
    moe_comm.py      EP all-to-all dispatch / combine (differentiable)
    grads.py         replica sync, replicated-param all-reduce, global grad-norm & clipping
  model/
    layers.py        RMSNorm, RoPE, Attention, MLP, MoE (router + grouped experts)
    qwen3.py         Transformer, named configs, HF weight import
  optim/             AdamW-on-shards param groups, Muon (duplicated + layer-sharded NS), LR schedules
  data/              prepare.py (download+tokenize), loader.py (memmap packed sequences)
  checkpoint.py      per-rank shards with row offsets → reload under any sharding degrees
  train.py           training loop (torchrun entry point)
configs/*.toml       runs; scripts/ launch + plotting; tests/ unit + multi-GPU parity
```

## Core design: the consumer interface (paper §3.2 → `dist/gtp.py`, `dist/ops.py`)

* `ShardedWeight` owns one logical weight `[rows, cols]` (or, for experts, the *coalesced* local
  experts of one grouped GEMM, viewed as `[E_local·rows, cols]` — C3). Rows are padded to
  `a·r·ceil(d/(a·r))` (Eq. 5) and split over the weight group. It holds an FP32 master shard
  (`nn.Parameter`, what the optimizer sees) and a BF16 compute shard refreshed once per step.
* `materialize()` = wait **only on this weight's own** AG work handle (C2) → ask its `PrefetchChain`
  for the next consumer in the current phase and issue that AG asynchronously (C1) → return the
  logical-row view. AGs are issued from the host before the GEMM is enqueued, so NCCL (one stream per
  communicator) starts them right behind already-queued compute and overlaps the current GEMM.
* Chains record consumption order per phase (`fwd`, `bwd`, `recompute`) during the first microbatch,
  then replay it (cursor per phase). Default chains: `dense` (all dense GEMMs + embedding/head),
  `expert_fc1`, `expert_fc2` (each prefetches the next MoE block's weight). Separate process groups for
  dense and expert weight groups ⇒ separate NCCL streams.
* Autograd functions save **activations only**; backward re-materializes `W` (prefetched by the bwd
  chain, issued before dgrad), releases the view before wgrad, then submits the padded full gradient for
  async reduce-scatter. A bounded in-flight queue waits on old RS handles and accumulates into the FP32
  shard grad, keeping at most a couple of full-size grad buffers alive (P2).
* View lifetime: fwd → released right after the GEMM; recompute → kept until the matching dgrad;
  bwd → released after dgrad.
* Ablation switches (paper §5.7): `separate_expert_chains` (C1), `consumer_waits` (C2, else wait for every
  AG queued on that communicator), `coalesce_experts` (C3), and `granularity="block"` (FSDP-like: whole
  block's weights gathered & waited at block entry) as the MFSDP/FSDP2-style baseline.

## Milestones

| # | Milestone | Done when |
|---|---|---|
| M0 | Env (uv venv, torch 2.15/cu13.2), paper notes, plan, data prep started | docs written, deps import, GPUs visible |
| M1 | Single-GPU core: config, Qwen3 dense+MoE model, data loader, train loop, AdamW, logging | logits match HF; loss falls on FineWeb-Edu on 1 GPU |
| M2 | GTP runtime for dense: mesh, ShardedWeight+padding, linear/embedding/CE consumer ops, chains, waits, RS queue, replica + replicated-param sync, grad clip | 8-GPU loss/grad/param parity vs 1-GPU reference for r∈{1,2,4,8} |
| M3 | MoE: router, EP all-to-all, grouped experts, EGTP with coalesced AG + separate chains | parity for EP8, EP4×EGTP2, EP2×EGTP4, EP1×EGTP8 |
| M4 | Optimizers & state: Muon (duplicated + layer-sharded NS), checkpoint save/load with resharding | Muon parity; resume under different r gives identical loss |
| M5 | Perf: activation recompute w/ separate chain, profiling, C1/C2/C3 + block-granularity ablations, memory/throughput benchmarks | `output/bench/*` tables + traces |
| M6 | Real runs on 8×H100: Qwen3-0.6B dense and Qwen3-30B-A3B proxy MoE on FineWeb-Edu | loss curves, val loss, tokens/s, MFU, memory in `output/runs/*` |
| M7 | Write-up: README usage + results summary | README + `docs/RESULTS.md` |

Stretch: TP+SP (`t>1`), CP (ring attention), FSDP2 external baseline, FP8 (per-tensor) compute shards.
