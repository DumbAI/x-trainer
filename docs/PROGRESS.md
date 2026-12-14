# Progress log

Read this first when resuming. Newest entries at the bottom of each section.

## Current goal (user, 2026-12-13)

Train a **Qwen3 MoE** model — **Qwen/Qwen3-30B-A3B-Base** (full 48 layers, 30.5B total / 3.3B active,
initialized from the released Base weights) — on **FineWeb-Edu** with the x-trainer GTP framework on the local
8×H100 node, and **log the loss curve and MFU** (`output/runs/<run>/metrics.jsonl` → `scripts/plot_run.py`).
Data and weights live on the local NVMe (`/scratch-nvme/x-trainer-data`).

## Status board

| Milestone | Status |
|---|---|
| M0 env + plan + data prep | done |
| M1 single-GPU core (Qwen3 dense+MoE, data, loop, AdamW) | done — HF logits parity incl. released Qwen3-0.6B |
| M2 GTP dense runtime (C1/C2 chains & waits, padding, RS queue, replicas) | done — 8-GPU parity for r ∈ {1,2,4,8} |
| M3 MoE + EP + EGTP (+C3 coalescing) | done — parity EP8, EP4×EGTP2, EP2×EGTP4, EP1×EGTP8, replicas |
| M4 Muon (duplicated + layer-sharded NS) + resharding checkpoints | done — parity + reshard-resume tests |
| M5 perf: compile fusions, profiling, host overhead, MoE dispatch | done (dense 42%, 30B-A3B 20% MFU) |
| M6 Qwen3-30B-A3B-Base continued pretraining on FineWeb-Edu | done — val 1.974 → 1.959, 20.0% MFU |
| M7 write-up (README, docs/RESULTS.md) | done |
| M8 MFU push (dense Qwen3-8B; target relaxed by user from 60% to 55%) | done — 55.0% (copy-engine all-gather) |
| M9 "Medium" 24-layer MoE (proxy24) from-scratch run, no recompute | done — val 12.37 → 2.810 in 3000 steps (1.57B tokens), 26.6% mean MFU |
| M11 MFU push to 60% (goal re-activated) | done: 72.1% sustained on Qwen3-8B with FP8 block linears (user's choice): FP8 weight shards + gathers, fused activation quantization; BF16 57.5% (RESULTS §4, §4b) |
| M10 validate the implementation against the paper | done — `docs/GTP_VALIDATION.md` (code map, parity, schedule trace, C1/C2/C3 + block ablations) |

## Environment facts

* 8× H100 80GB HBM3 (one NVLink domain, NVSwitch, NVLS available), 192 CPUs, 2 TB RAM, driver 580 / CUDA 13.0.
* Project venv `.venv` (uv): torch 2.15.0+cu132, NCCL 2.30.7, transformers 5.27.1. Use `.venv/bin/torchrun`.
* `F.grouped_mm` works for expert fwd/dgrad/wgrad (jagged + empty groups); wgrad output must be bf16.
* `torch.mm(a, b, out_dtype=torch.float32)` works for bf16 inputs (used for fp32 wgrad straight into the RS). fp32 inputs
  cannot write a bf16 `out_dtype` (exactness tests) — `ops._mm` handles that case.
* Under sustained GEMM load the H100s sit at the 700 W cap: 687 TFLOP/s sustained bf16 GEMM vs 730–800 in bursts.
* NCCL kernels share SMs with cuBLAS persistent (nvjet) GEMMs: a concurrent reduce-scatter slows GEMMs ~16–19%
  and cuDNN attention ~60%. SM carveout costs about as much as it saves. Copy-engine peer copies from
  `torch.distributed._symmetric_memory` buffers take no SMs (dense all-gather path).
* Data: `/scratch-nvme/x-trainer-data/fineweb-edu-10BT-qwen3` = FineWeb-Edu sample-10BT, Qwen3 tokenizer,
  9.88B train / 20.8M val tokens (uint32 + manifest.json). `/etc/hosts` is a bind-mounted *file*, not a dir.
* Full FineWeb-Edu: `/scratch-nvme/x-trainer-data/fineweb-edu-qwen3` = all 110 dumps (`data/*/*.parquet`, 2410
  files, 4.5 TB parquet, revision 87f09149ef): 1567.3B train tokens in 25,065 shards of 64 row groups, val 20.3M
  tokens (the last shard). Download ~1.7 GB/s (~45 min);
  tokenizing is CPU-bound at ~43M tok/s on 176 workers (96 cores x SMT), 10.0 h.
* Weights: `/scratch-nvme/x-trainer-data/models/Qwen3-30B-A3B-Base` (57 GB, config == preset `qwen3-30b-a3b`).
* NCCL on this node: AG 8 MB 0.05 ms, 512 MB ~310 GB/s busbw; all-to-all 128 MB/rank 0.46 ms (~240 GB/s).
* c10d host cost ≈ 70 µs per async collective (55 µs with `TORCH_NCCL_TRACE_BUFFER_SIZE=0`, now the default).

## Results so far

* Tests: `tests/test_hf_parity.py` (3) and `tests/test_gtp_parity.py` (29 cases: every layout, C1/C2/C3
  ablations, block granularity, recompute, padding, selective replication, bf16 reduce, Muon dup/layer-sharded,
  checkpoint reshard dense + MoE) — all pass. fp32 parity is reduction-order exact (≤1e-4).
* Qwen3-0.6B dense, 8×H100 GTP8, seq 4096: 46.7K (23.5% MFU) → **83.5K tok/s/GPU, 42% MFU** (mb 8) after compile fusions
  (norm+RoPE, SwiGLU, fused CE chunk), fp32-output wgrad, flight recorder off. Profile: compute 94%, exposed comm 4%.
* Qwen3-30B-A3B full (48 layers) fits 8×80 GB with GTP8 + EP8 + block recompute + bf16 Adam moments.
  Released Base weights load in 6 s (lazy per-rank safetensors); step-0 FineWeb-Edu val loss **2.03**.
* 30B-A3B MoE perf pass (seq 4096, GTP8+EP8, recompute), ms/step at micro-batch 2, accum 1:
  | change | ms/step | MFU | note |
  |---|---|---|---|
  | baseline (dup tokens per expert, scatter-add combine) | 1,480 | 13% | a2a 554 ms/step |
  | dedup dispatch (one row per destination GPU) | 1,550 | 12.5% | a2a 342 ms, but fp32 scatter/convert glue 380 ms |
  | gather-based combine, torch.compile kernels | 1,371 | 13.9% | compiled gather at 0.4–1.3 TB/s (dynamic shapes) |
  | gather-based combine, hand Triton kernels | 1,150 | 16.5% | 2.8 TB/s, no atomics, deterministic |
  | routing plan queued before the host sync + reused in recompute | 1,080 | 17.6% | idle 18% → 13% |
  | micro-batch 4 (accum 2, global 64) | 3,750 / 64 seq | **20.3%** | 8.7K tok/s/GPU, 202 TFLOP/s, 68 GB peak |
  Remaining: all-to-all ~23% (bandwidth + rank skew), GEMM 29%, attention 10%.

## Log

* 2026-12-13 — read paper → `docs/PAPER_NOTES.md`; plan → `docs/PLAN.md`; env; FineWeb-Edu prepared.
* 2026-12-13 — framework core + tests; perf pass on dense; full Qwen3-30B-A3B probe; user goal set to MoE
  training with loss/MFU logging. Implementing deduplicated EP dispatch (DeepEP-style: one row per
  destination GPU, receiver-side weighting) to cut all-to-all volume ~34%.
* 2026-12-13 — MoE exchange rewritten: dedup dispatch, Triton gather kernels (`xtrainer/dist/moe_kernels.py`),
  routing-plan reuse under recompute. 30B-A3B 12.5% → 20.3% MFU. Run config
  `configs/qwen3_30b_a3b_base_fineweb.toml` (2000 steps × 0.52M tokens, lr 1e-5 cosine, ckpt to NVMe),
  launcher `scripts/launch.sh`, plots `scripts/plot_run.py`.
* 2026-12-13 — 30B-A3B run complete: 2000 steps / 1.049B tokens in 4 h 21 min, no restarts. Val loss
  1.9743 → 1.9591; mean MFU 20.0% (198 TFLOP/s, 8.56K tok/s per GPU), 67.3 GB peak. Curves:
  `output/runs/qwen3-30b-a3b-base-fineweb-edu/curves.png`; checkpoints (4 × 228 GB) on NVMe. README + RESULTS written.
  Possible next: proxy12 from-scratch run (docs/MODEL_CONFIG.md), overlap a2a with expert compute, fp8 dispatch.
* 2026-12-13 — MoE all-to-all overlap (token chunks + deferred wgrad) on proxy24: no net gain (21.5% → 20.4%),
  removed. Memory savings kept → proxy24 runs micro-batch 2 without recompute.
* 2026-12-13 — MFU push on dense Qwen3-8B: 49.3% → 55.0% via copy-engine weight all-gathers
  (`parallel.gather_impl="copy_engine"`), lookahead 2, bf16 grad reduce, LM-head grad accumulated in the GEMM.
  User accepted 55%. Debug code and failed experiments removed (MoE chunking/deferred wgrad, one-off bench
  scripts). Parity suite: 30/30 pass. FlashAttention-3 from the HF hub was not used (download blocked).
* 2026-12-13 17:05 — launched proxy24 from scratch: `scripts/launch.sh configs/qwen3_30b_a3b_proxy24_fineweb.toml`
  (3000 steps × 0.52M tokens, lr 6e-4 cosine, aux 0.01, copy-engine all-gather, no recompute; ckpts every 1000
  steps on NVMe). Step-0 val loss 12.37; ~20% MFU early, 64 GB.
* 2026-12-13 19:44 — proxy24 finished: val 12.37 → 2.810 in 3000 steps, 26.6% mean MFU (RESULTS §1b).
* 2026-12-13 — validated against the paper: `docs/GTP_VALIDATION.md`. Covers a code map; parity (34/34); a schedule
  trace checking C1/C2/C3, release before wgrad and recompute order; and perf ablations on 8×H100. C3 −29% and
  dense prefetch / C2 −5% / −3% reproduce. C1 and per-GEMM vs block show no gain on one NVLink node, which the
  paper attributes to cross-domain all-gathers.
* 2026-12-13 — 60% goal re-activated. 55.0% → 57.6% via fused add+norm+GEMM (activation memory −12 GB), then
  micro-batch 4 (bf16 Adam moments, expandable segments by default), one-pass Triton SwiGLU / RMSNorm kernels,
  and a pinned AdamW constant copy. The copy-engine gradient reduce-scatter gave no gain and was removed.
  Ceiling analysis: GEMMs sit at 98% of the power-capped sustained rate, so 60% strict needs a faster attention
  backward (RESULTS §4).
* 2026-12-13 — 8B FineWeb-Edu run (300 steps): 57.5% MFU sustained, val 12.75 → 4.69. Root-caused the remaining
  gap to 60% (RESULTS §4). GEMMs are power-bound at 700 W. ~80 ms of each 1.41 s microbatch is per-microbatch
  cost: ~45 ms is the reduce-scatter's data movement, the same with NCCL ring / NVLS / copy engines, and its
  sync is free. Without any communication the ceiling is 58.6%; seq 2048 gives 58.3%. No code change survived.
* 2026-12-13 — user chose FP8 block linears via Transformer Engine with current scaling, HYBRID E4M3/E5M2 per
  tensor (not delayed scaling). Installed TE 2.21 (torch extension built against torch 2.15/cu13), added
  `dist/fp8.py` + `parallel.fp8`, tests/test_fp8.py; full suite 64/64. 300-step 8B run
  (configs/qwen3_8b_fineweb_fp8.toml): 68.4% MFU (vs BF16 peak), 13.8K tok/s/GPU, val 4.739 vs BF16 4.691.
* 2026-12-14 — fused the FP8 activation quantization into the norm / SwiGLU Triton kernels (dist/fp8.py): FP8
  versions of the linear, add-norm-linear and MLP ops (the MLP became one op so d(gate_up) stays FP8); BF16
  ops reverted to their plain form. Profiled first: TE conversions were 565 ms / step (12%). Fused kernels
  byte-identical to TE's quantization; suite 67/67. 300-step 8B run: 70.9% MFU (was 68.4%), 14.3K tok/s/GPU,
  val 4.712 (BF16 4.691). Earlier FP8 run kept as output/runs/qwen3-8b-fineweb-edu-fp8-unfused.
* 2026-12-14 — FP8 weight shards: block linears store their compute shard in E4M3 in two layouts (rows of W,
  columns of W^T) formed once per step (amax all-reduced over the weight group), replacing the BF16 compute
  shard; GTP gathers the layout the consumer reads (copy engines: 2D strided copies for W^T, benchmarked at
  84-100% of contiguous throughput). Gathered weights byte-identical to TE's quantization of the full weight
  (NCCL and copy-engine gathers); suite 69/69. 300-step 8B run: 72.1% MFU (was 70.9%), memory unchanged,
  val 4.724. Previous run kept as output/runs/qwen3-8b-fineweb-edu-fp8-actfused.
* 2026-12-14 — full FineWeb-Edu. `data/prepare.py` now downloads in parallel and tokenizes each file as it lands,
  writes one token file per 64 row groups (one per row group would be ~1.5M files: the loader's per-file memmaps
  would exceed vm.max_map_count) under the repo path (stems collide across dumps), and pins the dataset
  revision in the manifest. Same tokens as before (one 10BT file byte-identical). Started a 1-day Qwen3-8B FP8
  run on it (configs/qwen3_8b_fineweb_edu_full_fp8.toml: 18k steps = 9.4B tokens, loss logged every 100 steps),
  launched automatically when tokenization finishes. The user chose the 1-day budget; a full epoch of 8B
  would take ~5 months on this node.
