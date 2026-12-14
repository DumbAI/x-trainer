# Results

Hardware: one node, 8× H100 80GB HBM3 (NVSwitch), torch 2.15 + CUDA 13.2, NCCL 2.30.
MFU = model FLOPs per token (6 × active params + causal attention; recompute not counted) × tokens/s ÷ 989 TFLOP/s.

## 1. Qwen3-30B-A3B-Base continued pretraining on FineWeb-Edu

**Setup** (`configs/qwen3_30b_a3b_base_fineweb.toml`, launched by `scripts/launch.sh`)

| | |
|---|---|
| Model | Qwen/Qwen3-30B-A3B-Base, all 48 layers, 128 experts top-8: 30.53B total, 3.35B active params |
| Init | released Base weights (lazy per-rank safetensors load, 7 s) |
| Data | FineWeb-Edu sample-10BT, Qwen3 tokenizer (9.88B train tokens); val = held-out 20.8M tokens |
| Parallelism | dense weights GTP8 (r = 8), experts EP8 (16 experts / GPU, EGTP r_e = 1), C1+C2+C3 on |
| Precision | bf16 compute, fp32 master weights + fp32 gradient reduce-scatter, AdamW with bf16 moments |
| Memory | per-block activation recompute, micro-batch 4 × 4096, 67 GB reserved / GPU |
| Batch / schedule | 128 × 4096 = 0.52M tokens per step, 2000 steps (1.05B tokens); lr 1e-5, 100 warmup, cosine to 1e-6; wd 0.1, clip 1.0 |
| Eval | every 100 steps on 1.05M held-out tokens |

**Loss curve and MFU**: `output/runs/qwen3-30b-a3b-base-fineweb-edu/curves.png` (from `metrics.jsonl`).

![loss and MFU](../output/runs/qwen3-30b-a3b-base-fineweb-edu/curves.png)

| | |
|---|---|
| Completed | 2000 / 2000 steps, 1.049B tokens, 08:43 → 13:05 (4 h 21 min incl. 21 evals and 4 checkpoints), no restarts |
| Validation loss | **1.9743 → 1.9591** (−0.0152 nats); −0.010 in the first 100 steps, then a steady monotonic decline |
| Train loss (mean of 100 steps) | 2.0127 (first 100) → 2.0012 (last 100); grad norm mean 0.30, max 0.55; router aux 0.0018 → 0.0017 |
| **MFU** | **20.0% mean** (median 20.3%, range 16.0–20.7%), 198 TFLOP/s/GPU |
| Throughput | 8,560 tok/s/GPU = 68.5K tok/s on the node; 7.66 s per 0.52M-token step |
| Memory | 63.7 GB allocated / 67.3 GB reserved peak per GPU |
| Checkpoints | `ckpt_0000500` … `ckpt_0002000` in `/scratch-nvme/x-trainer-data/checkpoints/qwen3-30b-a3b-base-fineweb-edu` (228 GB each, ~55 s to save) |

The small loss change is expected: the Base model was already pretrained on a corpus that includes
educational web text, and the run re-warms only to lr 1e-5 (≈1B tokens), so it adapts to the FineWeb-Edu
distribution rather than learning from scratch. Train loss sits above validation because training batches are
drawn from the whole shuffled train split while validation is a fixed 1M-token held-out slice.


## 1b. "Medium" Qwen3-30B-A3B proxy (24 layers) from scratch on FineWeb-Edu

![loss and MFU](../output/runs/qwen3-30b-a3b-proxy24-fineweb-edu/curves.png)

| | |
|---|---|
| Model | `qwen3-30b-a3b-proxy24`: the 30B-A3B layer shapes, 24 layers, 128 experts top-8: 15.58B total, 1.99B active |
| Init / data | random init; FineWeb-Edu sample-10BT, Qwen3 tokenizer |
| Parallelism | GTP8 dense with copy-engine all-gather, lookahead 2; EP8 experts; no activation recompute |
| Batch / schedule | 128 × 4096 (0.52M tokens) per step, micro-batch 2; 3000 steps = 1.57B tokens; AdamW lr 6e-4, 200 warmup, cosine to 6e-5; router aux 0.01 |
| Validation loss | **12.37 → 2.810** (step 250: 4.75, 1000: 3.24, 2000: 2.93, 3000: 2.81) |
| MFU | 26.6% mean (27.4–27.7% in steady state), 21.1K tok/s per GPU; 64.6 / 66.7 GB per GPU |
| Wall time | 17:05 → 19:44 (2 h 39 min incl. 13 evals and 3 checkpoints) |
| Checkpoints | `ckpt_0001000`, `ckpt_0002000`, `ckpt_0003000` in `/scratch-nvme/x-trainer-data/checkpoints/qwen3-30b-a3b-proxy24-fineweb-edu` |

## 2. MoE performance work on the full 30B-A3B (seq 4096, GTP8 + EP8, recompute)

Measured on the same model with the Base weights loaded. Micro-batch 2, one micro-step per GPU, unless noted.

| Step | ms / step | MFU | What changed |
|---|---|---|---|
| baseline | 1,480 | 13.0% | one row per (token, expert) through the all-to-all; scatter-add combine |
| dedup dispatch | 1,550 | 12.5% | one row per (token, destination GPU): a2a 554 → 342 ms, but fp32 scatter/convert glue grew to 380 ms |
| gather combine (torch.compile) | 1,371 | 13.9% | no atomics; compiled kernels only reach 0.4–1.3 TB/s with dynamic row counts |
| gather combine (Triton) | 1,150 | 16.5% | hand-written kernels at 2.8 TB/s; deterministic; peak memory −4 GB |
| routing plan before the sync, reused in recompute | 1,080 | 17.6% | idle GPU time 18% → 13% (fewer tiny launches after each host sync) |
| micro-batch 4 (accumulation 4, global 128) | 7,450 / 128 seq | **20.5%** | 8.8K tok/s/GPU, 203 TFLOP/s/GPU, 67 GB |

Profile of the 1,080 ms step (rank 0): GEMM 29%, all-to-all 23% (exposed), other element-wise 15%,
attention 10%, compiled element-wise 8%, weight all-gather 5% (mostly hidden), reduce-scatter 3%, idle 13%.
The remaining all-to-all time is near the isolated NVLink bandwidth (~240 GB/s algbw) plus rank skew.

### Overlapping the all-to-all with expert compute (tried, removed)

On the 24-layer "Medium" proxy (`qwen3-30b-a3b-proxy24`, 15.6B total, GTP8 + EP8, no recompute, micro-batch 2,
global 64) the MoE block was split into token chunks with asynchronous all-to-alls (chunk i+1's dispatch under
chunk i's expert GEMMs), and weight-gradient GEMMs were deferred to run under the backward all-to-alls:

| Variant | ms / step | MFU |
|---|---|---|
| baseline (one exchange per layer) | 1,892–1,940 | **21.3–21.8%** |
| deferred weight gradients | 1,911–2,013 | 20.5–21.6% |
| 2 chunks + deferred weight gradients | ~2,024 | 20.4% |
| 2 chunks | 2,042–2,138 | 19.3–20.2% |

Exposed communication fell (27.6% → 22.5% of the step), but all-to-all kernel time rose 153 → 199 ms and GEMM
time 137 → 154 ms: NCCL kernels share SMs with the persistent GEMMs, the per-chunk GEMMs are smaller, and the
exchange is dominated by rank skew rather than bandwidth. Net loss, so the code was removed.
Kept from that work: routing weights applied before w2 (the combine is a plain sum), fc1 saves the received
rows rather than the per-expert copies, and the router saves bf16 activations. Together these let the proxy run
micro-batch 2 without activation recompute (61 GB).

## 3. Qwen3-0.6B dense, GTP8 (perf)

| Change | tok/s/GPU | MFU |
|---|---|---|
| first working GTP8, micro-batch 4 | 46.7K | 23.5% |
| + compiled norm+RoPE / SwiGLU / chunked fused cross-entropy, fp32-output wgrad into RS, NCCL flight recorder off | 79.3K | 40.0% |
| micro-batch 8 | 83.5K | 42.0% |

Profile: compute busy 94%, exposed communication 4%, GEMMs ~670 TFLOP/s.

## 4. Qwen3-8B dense, GTP8 (MFU push)

Seq 4096, global batch 128 unless noted, no activation recompute, FineWeb-Edu. Each figure is the mean of the
last 3 of 5–7 steps (`scripts/sweep.sh`, `log_every=1`); repeats vary by ±0.3 points. MFU is strict: 6 × matmul
parameters (LM head included, embedding excluded) plus causal attention, 6·L·n_h·d·S per token, against 989.4
TFLOP/s.

| Change | tok/s/GPU | MFU |
|---|---|---|
| GTP8, micro-batch 1 | — | 44.0% |
| micro-batch 2 | 9,950 | 49.3% |
| lookahead 2, 6 reduce-scatters in flight | — | 50.2% |
| + bf16 gradient reduce-scatter | — | 51.0% |
| **copy-engine weight all-gather** (`parallel.gather_impl = "copy_engine"`) | 10,925 | 54.1% |
| LM-head gradient accumulated inside the GEMM; fp32 += bf16 shard-grad accumulation | 11,093 | 55.0% |
| residual add + RMSNorm fused into the next GEMM's op, saving only h (activations at mb2: 63 → 51 GB) | 10,979 | 54.4% |
| micro-batch 3 (global 192), now that it fits | 11,261 | 55.8% |
| micro-batch 4: bf16 Adam moments (−4 GB) + expandable allocator segments (without them: 13%, allocator thrash) | 11,382 | 56.4% |
| one-pass Triton SwiGLU and RMSNorm backward kernels, Triton add+RMSNorm forward, pinned AdamW constants (no stream sync) | **11,612** | **57.6%** |

Tried with no gain:

| Variant | Result | Status |
|---|---|---|
| Copy-engine gradient reduce-scatter (the paper's Fig. 8a one-shot path) | 54.3% vs. 54.4% at mb2; 57.4% vs. 57.2–57.6% at mb4 | removed |
| TunableOp GEMM tuning | 54.3% | — |
| NCCL channel / protocol / NVLS settings | 53.8–54.1% | — |

Copy-engine all-gather: compute shards live in PyTorch symmetric memory and each GPU copies its peers' shards
over NVLink with `cudaMemcpy` on a side stream. Shards only change at the optimizer step (fenced by a barrier),
so no handshake is needed and no SMs are taken from the GEMMs. NCCL's all-gather kernels otherwise share SMs
with cuBLAS's persistent GEMMs (12 GEMMs: 12.4 ms alone, 13.8 ms with 4 concurrent NCCL gathers, 12.8 ms with
4 copy-engine gathers).

**Training run with these settings** (`scripts/launch.sh configs/qwen3_8b_fineweb.toml`, random init, 300 steps ×
0.52M tokens, logging every 10 steps). MFU 57.5% mean (57.2–57.7%), 11.6K tok/s and 569 TFLOP/s per GPU, 75.9 GB.
Val loss 12.75 → 6.36 (step 100) → 5.26 (200) → 4.69 (300). Curves: `output/runs/qwen3-8b-fineweb-edu/curves.png`.

**Where the time goes at 57.6%** (86.0 µs per token; profile of micro-batch 3):

| | µs / token | Rate |
|---|---|---|
| GEMMs | 67.4 | 674 TFLOP/s, 98% of the 687 TFLOP/s a GEMM sustains alone at the 700 W power cap |
| cuDNN attention | ~11 | fwd ~500, bwd ~350–400 TFLOP/s in-situ (bwd ~450 alone) |
| element-wise (SwiGLU, norms, RoPE, CE), optimizer, idle | ~7.6 | element-wise kernels at 2.4–2.9 TB/s |

**Why 60% (strict) is out of reach for this model on this node.** Measured, not estimated:

* GEMMs are power-bound. Sustained alone, every Qwen3-8B GEMM shape runs at 700 W and ~1340 MHz, reaching
  91–96% of its clock-adjusted peak (675–701 TFLOP/s). GEMMs interleaved with memory-bound kernels reach
  ~720 TFLOP/s because the power controller gets headroom.
* Per-microbatch costs, from CUDA-event phase timing at mb2 vs mb4 (forward 31.7 → 30.5 µs/token, backward
  58.0 → 55.3): ~20 ms per forward pass and ~13 ms per backward pass are fixed. The weight waits in them are
  small, 5 ms per forward (mostly the embedding gather) and 0.6 ms per backward. The gradient reduce-scatter
  adds ~45 ms per microbatch.
* The reduce-scatter cost is the data movement itself. Replacing each reduce-scatter with a 1-element
  all-reduce, which keeps the cross-GPU coupling, gives the same 58.7% as removing it. Moving 14 GB per
  microbatch costs ~8.6 ms of full-GPU SM time however it is done: NCCL ring (24 CTAs; capping at 1/2/4 CTAs
  gives 53.5/56.7/57.5%), NVLS in-switch reduction (57.4%), or copy-engine pulls plus a local sum kernel.
  Collective synchronization costs nothing measurable, and neither do the copy-engine all-gathers (local copies
  instead: 57.6%).
* What remains if every per-microbatch cost is removed: with no communication at all, mb2 57.6% → mb4 58.6%.
  The asymptotic per-token cost is ~81.8 µs (60.5%). Larger microbatches would amortize these costs, but mb4
  already uses 76 of 80 GB, and recompute adds FLOPs that MFU does not count.
* Shorter sequences help less than expected: seq 2048, mb8 gives 58.3%. Attention halves, but so do its
  credited FLOPs. A FlashAttention-3-class kernel, if installed, would be worth ~0.8 points (backward ~15%
  faster than cuDNN's).
* Also tried, with no gain: keeping reduce-scatters in flight across microbatch boundaries plus prefetching the
  next microbatch's embedding (57.5%, +2 GB), and cuDNN heuristic mode B (same kernels).

For comparison with published figures: the PaLM / Megatron convention counts attention as 12·L·n_h·d·S per
token, with no causal halving. Under that convention the same run is 61.8%. The numbers here stay strict.

## 4b. Qwen3-8B with FP8 block linears

`parallel.fp8 = true` (`dist/fp8.py`) runs the qkv, o, gate_up and down GEMMs (fprop, dgrad, wgrad) in FP8
through Transformer Engine 2.21. It uses TE's `Float8CurrentScaling` recipe in HYBRID format: per-tensor
current scaling, E4M3 activations and weights, E5M2 output gradients, FP32 accumulation, and the split
accumulator for dgrad / wgrad. GTP shards, all-gathers and gradient reduce-scatters stay BF16; each gathered
weight is quantized just before its GEMM. LM head, embedding, attention, norms and the optimizer are unchanged.

**Fused activation quantization.** Done with TE's quantizers, the conversions cost 565 ms of a 4.7 s step
(12% of GPU time, profiled: amax 207 ms, E5M2 cast-transpose 141, E4M3 cast-transpose 126, E4M3 cast 83).
Most of them now happen inside the Triton kernels that produce the GEMM inputs (`dist/fp8.py`):
* The add + RMSNorm kernel also reduces amax(y) and stores rstd. A second pass writes y in E4M3 straight
  from h, so y never exists in BF16. SwiGLU works the same way (an amax pass, then the E4M3 write).
* The backward's wgrad operands yᵀ and aᵀ are the forward's tensors, recomputed bit-identically. They are
  written transposed in E4M3 in one pass with the forward's scale: no amax pass, no BF16 copy.
* The SwiGLU backward writes d(gate_up) in E5M2 in both layouts after one amax pass, together with aᵀ. For
  that, the MLP (norm, gate_up, SwiGLU, down) is a single autograd op, so its FP8 gradient never crosses an
  autograd edge.
TE still quantizes the weights, the attention output (forward; its transpose is fused) and the E5M2
gradients that come from attention and the residual stream.

Fused vs TE passes, at Qwen3-8B micro-batch 4 sizes (16K tokens, per layer):

| Pass | TE quantizers | fused | saved |
|---|---|---|---|
| add + RMSNorm → E4M3 y (×2: qkv, gate_up) | 312 µs | 215 µs | 98 µs |
| SwiGLU → E4M3 a | 728 µs | 611 µs | 117 µs |
| SwiGLU backward → E5M2 d(gate_up) both layouts, E4M3 aᵀ | 2100 µs | 1202 µs | 897 µs |
| RMSNorm backward + E4M3 yᵀ (×2) | 437 µs | 306 µs | 131 µs |
| attention output → E4M3 oᵀ (scale kept from the forward) | 155 µs | 73 µs | 82 µs |

That is ~1.55 ms per layer per micro-batch, ~220 ms per step. The fused kernels run at 2.4–3.1 TB/s.

**FP8 weight shards.** A weight only changes at the optimizer step, yet each micro-batch re-quantized every
gathered BF16 weight (amax + cast in forward, amax + cast-transpose in backward: ~110 ms per step at 4
micro-batches). Now each GPU quantizes its own shard once per step, after the optimizer:
* max |shard| is all-reduced over the weight group (one collective per step for all 144 block linears), so
  every shard uses the full weight's per-tensor scale. The gathered weight is byte-identical to TE's
  current-scaling quantization of the full FP32 weight (`test_fp8_weight_shards`).
* The shard is written in E4M3 twice: rows of W (forward) and its columns of W^T (dgrad). The two replace the
  BF16 compute shard byte for byte (868M parameters per GPU: 2 × 0.87 GB instead of 1.74 GB), so memory is
  unchanged, and TE's per-GEMM FP8 weight copies are gone.
* GTP gathers the layout the consumer reads (`ShardedWeight.prefetch(layout)`): W as row blocks, W^T as
  column blocks. The copy engines do the latter as one 2D strided copy per peer (`copy_engine.copy_2d`):
  84–100% of contiguous-copy throughput on these shapes (512–3072-byte rows). Gather traffic halves
  (~24 → ~12 GB per GPU per micro-batch).

MFU uses the same model-FLOPs count (6 × matmul params + causal attention) and the same denominator, the
BF16 dense peak of 989.4 TFLOP/s. The FP8 dense peak is twice that, so the figure says how fast the model
trains relative to BF16 hardware capability. It is not the FP8 tensor cores' utilization.

300-step runs on FineWeb-Edu, identical except for `parallel.fp8` (`configs/qwen3_8b_fineweb{,_fp8}.toml`).
The FP8 columns are the three successive versions: TE's quantizers for every conversion; activation
quantization fused into the norm / SwiGLU kernels; and FP8 weight shards gathered in FP8 (current code):

| | BF16 | FP8, TE quantizers | + fused activation quantization | + FP8 weight shards |
|---|---|---|---|---|
| MFU (mean of steps 10–300) | 57.5% (57.2–57.7) | 68.4% (67.9–68.8) | 70.9% (70.3–71.2) | **72.1%** (71.2–72.5) |
| tokens/s per GPU | 11,596 | 13,808 | 14,299 | 14,547 (+25% vs BF16) |
| model TFLOP/s per GPU | 569 | 677 | 701 | 713 |
| peak memory | 75.9 GB | 75.9 GB | 75.9 GB | 75.9 GB |
| val loss at steps 100 / 200 / 300 | 6.360 / 5.258 / 4.691 | 6.358 / 5.323 / 4.739 | 6.369 / 5.280 / 4.712 | 6.368 / 5.302 / 4.724 |

FP8 ends 0.02–0.05 nats (0.5–1%) above BF16 in validation loss in these short from-scratch runs; the three
FP8 versions differ from each other by about as much as they differ from BF16 (run-to-run noise of the
rounding). The fused activation quantization starts from the fp32 norm / SwiGLU outputs and the weight shards
from the FP32 master, skipping the intermediate BF16 rounding.
Curves: `output/runs/qwen3-8b-fineweb-edu-fp8/curves.png` (earlier versions: `...-fp8-unfused/`,
`...-fp8-actfused/`).

## 5. Correctness

* `tests/test_hf_parity.py`: logits match Hugging Face for tiny dense, tiny MoE, and released Qwen3-0.6B.
* `tests/test_gtp_parity.py` (8 GPUs): losses and updated weights of every layout match the single-GPU
  reference (fp32 to ≤1e-4): GTP r ∈ {1,2,4,8} with replicas, alignment padding, selective replication, C1/C2/C3
  ablations, block granularity, recompute, EP8 / EP4×EGTP2 / EP2×EGTP4 / EP1×EGTP8 / EP2×EGTP2×rep2, Muon
  duplicated and layer-sharded, bf16 gradient reduction, copy-engine all-gather (dense GTP8, GTP4×rep2, MoE
  EP4×EGTP2), checkpoint resharding (dense GTP8→GTP2, MoE EP8→EP2×EGTP4).
* `tests/test_moe_comm.py`: Triton gather kernels vs PyTorch references; dispatch/combine values and gradients.
* `tests/test_fp8.py`: the fused norm / SwiGLU quantization kernels give TE's scale and FP8 bytes (norm:
  identical; SwiGLU: ≤0.1% of bytes differ, where torch's and Triton's sigmoid differ by an ulp), and the
  backward's transposed copies equal the forward's; the FP8 linear / add-norm-linear / MLP ops match the BF16
  ops to FP8 precision in output and every gradient; a GTP8 run with FP8 block linears tracks the same run in
  BF16 to within 0.002 loss over 8 steps.
* `tests/test_fused.py`: the hand-written Triton SwiGLU / RMSNorm kernels vs autograd and the reference
  functions; the backward's recomputed RMSNorm output is bit-identical to the forward's.
* Full-scale checkpoint: 30B save (228 GB, ~60 s to NVMe) → resume reproduces the uninterrupted run's next step
  (loss 2.0474 vs 2.0472, gnorm 0.599 vs 0.599).
