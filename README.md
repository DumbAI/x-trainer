# x-trainer

A small, readable PyTorch training framework that implements **Generalized Tensor Parallelism (GTP)**
from *"Generalized Tensor Parallelism: Powering Trillion-Parameter LLM Training at 10+ EFLOP/s"*
([arXiv:2611.32057](docs/2611.32057.pdf), notes in [docs/PAPER_NOTES.md](docs/PAPER_NOTES.md), validation against the paper in
[docs/GTP_VALIDATION.md](docs/GTP_VALIDATION.md)), and uses it to
train Qwen3 dense and Qwen3-MoE models on FineWeb-Edu on one 8×H100 node.

~2.4K lines of framework code, plain PyTorch (`torch.distributed`, `F.grouped_mm`, `torch.compile` for
element-wise fusion, three small Triton kernels). No Megatron / DeepSpeed / FSDP dependency.

## What GTP does here

Every large weight is **row-sharded across a weight group of r GPUs** and re-materialized right before the
GEMM that consumes it. Its gradient is reduce-scattered back into the shard right after the wgrad GEMM.
Activations are never sharded, so there is no TP/SP activation communication and no layer-boundary
bookkeeping. The pieces of the paper that matter for performance are implemented and ablatable:

| Paper | Here | Switch |
|---|---|---|
| Per-GEMM weight all-gather, gradient reduce-scatter (§3) | `dist/gtp.py: ShardedWeight`, `dist/ops.py` | `parallel.granularity = "gemm"` |
| C1 prefetch chains (record once, replay) | `PrefetchChain`, `Runtime` | `parallel.prefetch`, `lookahead` |
| C2 consumer waits on its own all-gather only | `ShardedWeight.wait` | `parallel.consumer_waits` |
| C3 coalesced expert all-gathers | `Builder.experts` | `parallel.coalesce_experts` |
| FSDP-style block granularity baseline | `Unit` | `parallel.granularity = "block"` |
| Independent dense degree r and expert EGTP degree r_e, replica groups | `dist/mesh.py` | `dense_r`, `ep`, `expert_r` |
| Alignment padding d̃ = a·r·⌈d/(a·r)⌉ (Eq. 5) | `ShardedWeight` | `parallel.align` |
| Selective replication of small weights | `Builder.dense` | `parallel.replicate_numel` |
| Muon: duplicated vs layer-sharded Newton–Schulz (§4.5) | `optim/muon.py` | `optim.muon_mode` |
| Resharding checkpoints (any r / EP / r_e layout) | `checkpoint.py` | `train.resume` |
| Copy-engine weight all-gather from symmetric memory (no SMs; NVLink) | `dist/copy_engine.py` | `parallel.gather_impl = "copy_engine"` |
| FP8 block linears: E4M3 weight shards (row-wise + column-wise) formed once per step and all-gathered in FP8; Transformer Engine GEMMs (per-tensor current scaling, E4M3 fwd / E5M2 grads); activation quantization fused into the norm / SwiGLU Triton kernels | `dist/fp8.py`, `dist/gtp.py` | `parallel.fp8 = true` |

MoE layers use expert parallelism (all-to-all token exchange) with EGTP-sharded expert weights consumed by
grouped GEMMs. Tokens are deduplicated per destination GPU, and the combine is a gather-sum Triton kernel
(no atomics, fp32 accumulation). The forward's routing plan is reused during activation recompute.

## Layout

```
xtrainer/
  config.py            dataclass configs, TOML + --section.key=value overrides, model presets
  train.py             Trainer: build, load HF weights, train/eval loop, metrics, checkpoints, profiler
  dist/mesh.py         process groups: dense weight groups, EP, expert weight groups, replicas
  dist/gtp.py          ShardedWeight, prefetch chains, Runtime (phases, RS queue), block-granularity units
  dist/ops.py          autograd ops: linear, grouped linear, embedding, fused linear+cross-entropy
  dist/moe_comm.py     EP dispatch / combine (dedup, routing plans)
  dist/moe_kernels.py  Triton gather kernels for the combine
  dist/grads.py        replica/world gradient sync, replica-aware grad-norm clipping
  model/qwen3.py       Qwen3 / Qwen3-MoE transformer, presets, Hugging Face weight loading
  model/layers.py      attention, MLP, MoE, block; deterministic sharded init
  model/fused.py       compiled RMSNorm+RoPE, SwiGLU, chunked cross-entropy
  optim/               AdamW (fused, or bf16-moment), Muon, LR schedules
  data/prepare.py      download + tokenize FineWeb-Edu into uint32 shards
  data/loader.py       memmap token stream; global batch identical for any parallel layout
configs/               run configs (TOML)
scripts/               launch, plot, benchmarks, trace summary
tests/                 HF parity, 8-GPU GTP parity (every layout/ablation), MoE kernels
docs/                  plan, progress log, paper notes
output/                runs, perf probes, test artifacts
```

## Quick start

```bash
uv venv .venv && uv pip install --python .venv/bin/python -e '.[dev]'

# data: FineWeb-Edu sample-10BT, Qwen3 tokenizer -> /scratch-nvme/x-trainer-data (≈10B tokens, ~5 min)
.venv/bin/python -m xtrainer.data.prepare
# full FineWeb-Edu (all dumps, 4.5 TB parquet -> 1.57T tokens, 10 h on 192 CPUs)
.venv/bin/python -m xtrainer.data.prepare --pattern 'data/*/*.parquet' --workers 176 \
    --out /scratch-nvme/x-trainer-data/fineweb-edu-qwen3

# Qwen3-30B-A3B-Base continued pretraining on 8 GPUs (background; see configs/qwen3_30b_a3b_base_fineweb.toml)
scripts/launch.sh configs/qwen3_30b_a3b_base_fineweb.toml
.venv/bin/python scripts/plot_run.py output/runs/qwen3-30b-a3b-base-fineweb-edu    # -> curves.png

# any config + overrides
.venv/bin/torchrun --nproc-per-node 8 -m xtrainer.train configs/qwen3_0p6b_fineweb.toml \
    --parallel.dense_r=4 --train.micro_batch=8

# tests (8 GPUs for the parity suite; ~30 min)
.venv/bin/python -m pytest tests -q
```

## Results (8× H100 80GB, seq 4096)

| Model | Layout | Throughput | MFU | Memory |
|---|---|---|---|---|
| Qwen3-0.6B dense | GTP8, micro-batch 8 | 83K tok/s/GPU | 42% | 47 GB |
| Qwen3-8B dense, bf16 | GTP8, copy-engine all-gather, lookahead 2, bf16 grad reduce, bf16 Adam moments, micro-batch 4 | 11.6K tok/s/GPU (300-step mean) | **57.5%** | 76 GB |
| Qwen3-8B dense, FP8 block linears | same, `parallel.fp8` (TE current scaling, E4M3 / E5M2; FP8 weight shards and gathers; fused activation quantization) | 14.5K tok/s/GPU (300-step mean) | **72.1%** | 76 GB |
| Qwen3-30B-A3B (48 layers, 30.5B / 3.3B active) | GTP8 + EP8, block recompute, bf16 Adam moments, micro-batch 4 | 8.56K tok/s/GPU (2000-step mean) | 20.0% | 67 GB |

MFU = model FLOPs (6·active params + causal attention, no recompute) / 989 TFLOP/s, the BF16 dense peak, for
every row including FP8. Details, profiles and the run's
loss curve: [docs/RESULTS.md](docs/RESULTS.md). Progress log: [docs/PROGRESS.md](docs/PROGRESS.md).
