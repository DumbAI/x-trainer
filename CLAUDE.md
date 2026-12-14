# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A minimal PyTorch implementation of **Generalized Tensor Parallelism** (GTP, arXiv:2611.32057, `docs/2611.32057.pdf`)
that trains Qwen3 dense and Qwen3-MoE models on FineWeb-Edu on one 8×H100 NVLink node. Plain PyTorch +
small Triton kernels; Transformer Engine only for the optional FP8 GEMMs.

`docs/` is the planning / memory scratchpad: `PLAN.md` (milestones), `PROGRESS.md` (dated log; append to it),
`GTP_VALIDATION.md` (paper feature → code → test map), `RESULTS.md` (all measurements, incl. "tried with no
gain"), `PAPER_NOTES.md`, `MODEL_CONFIG.md`. `output/` holds results (runs, perf probes, test artifacts).

## Commands

Always use the project venv (`.venv/bin/python`, `.venv/bin/torchrun`).

```bash
uv pip install --python .venv/bin/python -e '.[dev]'
# FP8 (parallel.fp8) needs Transformer Engine; its torch extension compiles against the installed torch:
uv pip install --python .venv/bin/python --no-build-isolation "transformer_engine[pytorch,core_cu13]==2.21.0"

.venv/bin/python -m xtrainer.data.prepare          # FineWeb-Edu sample-10BT -> /scratch-nvme/x-trainer-data (default data.path)
.venv/bin/python -m xtrainer.data.prepare --pattern 'data/*/*.parquet' --workers 176 \
    --out /scratch-nvme/x-trainer-data/fineweb-edu-qwen3   # full FineWeb-Edu (1.57T tokens, 10 h)

# train: TOML config + --section.key=value overrides (dataclasses in xtrainer/config.py, presets in model/qwen3.py)
.venv/bin/torchrun --nproc-per-node 8 -m xtrainer.train configs/qwen3_8b_fineweb.toml --train.steps=20
scripts/launch.sh configs/qwen3_8b_fineweb_fp8.toml   # background; appends to output/runs/<run_name>/{train.log,metrics.jsonl}
.venv/bin/python scripts/plot_run.py output/runs/<run_name>   # -> curves.png

# perf: steady-state MFU of variants; profiler trace; trace breakdown (exposed comm etc.)
scripts/sweep.sh "<base overrides>" "<variant 1 overrides>" "<variant 2>" ...
... --train.profile_steps=3,4      # chrome trace into the run dir
.venv/bin/python scripts/trace_summary.py <trace.json>

# tests (8-GPU parity suite included; ~18 min)
.venv/bin/python -m pytest tests -q
.venv/bin/python -m pytest "tests/test_gtp_parity.py::test_dense_parity[gtp8]"   # one layout case
.venv/bin/python -m pytest "tests/test_fp8.py::test_fp8_ops_track_bf16[mlp]"
```

- `launch.sh` appends to an existing run directory with the same `run_name`: move the old one aside first.
- The 8-GPU tests run `torchrun` subprocesses of `tests/dist/*.py` on a fixed master port (29511): run only one
  at a time, on idle GPUs. Per-case logs and dumps are in `output/tests/parity/`.
- There is no linter or formatter configured.
- Large data and checkpoints belong on `/scratch-nvme/x-trainer-data`, not under `/home` (NFS, nearly full).

## Architecture

**Weight lifecycle** (`dist/gtp.py: ShardedWeight`). Each large weight is row-sharded over a weight group of r GPUs:
- `shard`: the FP32 master shard, an `nn.Parameter` the optimizer updates.
- `stored`: the compute shard (BF16; for FP8 block linears E4M3 in two layouts, `"row"` = rows of W and `"t"` =
  its columns of Wᵀ). It is re-derived once per step in `Runtime.after_optimizer_step` → `Runtime.refresh`.

Every GEMM gathers the full weight just before use and frees it right after; the gradient is reduce-scattered
straight into `shard.grad`.

**Consumer ops** (`dist/ops.py`, and `dist/fp8.py` for FP8). Every op that reads a sharded weight is an
`autograd.Function` following the same protocol:
1. `rt.materialize(w)`: waits for this weight's own gather and prefetches the next weights in its chain.
2. The GEMM.
3. `rt.done_forward(w)` / `rt.done_backward(w)`: releases the gathered weight (before wgrad in backward).
4. `w.reduce_grad(full_grad)`.

Parameter gradients are never returned through autograd. `*w.params()` is passed to `.apply` only so autograd
calls the backward.

**Prefetch chains.** The order of `materialize` calls is recorded during the first micro-batch
(`PrefetchChain`, `Runtime.end_warmup`) and replayed afterwards. Consumption order must therefore be identical
in every micro-batch. `Runtime.begin("fwd"|"bwd")` resets the chains; `rt.recompute()` marks activation
recompute. FP8 weights are gathered in the layout the phase reads: W in fwd/recompute, Wᵀ in bwd
(`Runtime.layout`).

**Gathers** (`parallel.gather_impl`):
- `nccl`: `all_gather_into_tensor`.
- `copy_engine` (`dist/copy_engine.py`): all compute shards of a weight group live in one symmetric-memory pool,
  and gathers are NVLink peer reads by the copy engines (2D strided copies for Wᵀ). Peers read shards directly,
  so anything that rewrites compute shards must be followed by `rt.publish()` (a stream-ordered fence), as
  `after_optimizer_step` and checkpoint loading do.

**Mesh** (`dist/mesh.py`). Dense weight groups (`dense_r`) with replica groups; expert parallelism (`ep`) with
expert weight groups (`expert_r`). Replica / world gradient sync and replica-aware clipping are in `dist/grads.py`.

**Model** (`model/`).
- `Builder` creates every weight with an init seeded by (seed, weight name) only, so every parallel layout trains
  the identical model. The parity tests rely on this.
- Blocks pass `(x, delta)`: the residual add is folded into the next RMSNorm kernel (`add_norm_linear`,
  `ops.mlp`).
- MoE: fp32 router (`router_logits`), EP all-to-all dispatch/combine with per-destination dedup
  (`dist/moe_comm.py`), and grouped GEMMs over coalesced expert weights.
- `model/fused.py` holds eager reference functions. `enable_compile()` (when `train.compile`) swaps in
  torch.compile / Triton versions. Parity tests run fp32 compute through the eager path.

**FP8** (`parallel.fp8`, `dist/fp8.py`). Only the block linears (wqkv, wo, w13, w2) run in FP8:
- `ops.linear`, `ops.add_norm_linear` and `ops.mlp` dispatch to FP8 autograd ops. The MLP is one op, so the
  E5M2 gate_up gradient never crosses an autograd edge.
- GEMMs are TE `general_gemm` on `Float8TensorStorage` (current per-tensor scaling, E4M3 forward / E5M2
  gradients).
- Activation quantization is fused into Triton norm / SwiGLU kernels.
- LM head, embedding, router, attention and MoE experts stay BF16.

**Checkpoints** (`checkpoint.py`) store weights by global row offsets (`ckpt_key`, `global_row_offset`), so any
GTP / EP / EGTP layout can resume from any other. The data loader produces the same global batch for any layout.

## Invariants and conventions

- **Correctness bar:** every layout and scheduling option must train exactly the same model as one GPU
  (`tests/test_gtp_parity.py`, fp32 compute, tight tolerances). A new parallel feature gets a case in
  `DENSE_CASES` / `MOE_CASES`, and a row in `docs/GTP_VALIDATION.md`.
- **MFU:** model FLOPs (6 × matmul params including the LM head, plus causal-halved attention;
  `Transformer.flops_per_token`) divided by the BF16 dense peak of 989.4 TFLOP/s (`train.py`). FP8 runs use the
  same denominator. Keep this convention.
- **No dead code:** negative experiments are recorded in `docs/RESULTS.md` ("Tried with no gain"), not kept as
  code paths or flags.
- **`.gitignore`:** profiler traces (`output/**/trace_*.json`) and `output/tests/` are ignored; run metrics,
  logs and curves are committed.
