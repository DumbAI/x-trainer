**Qwen3-30B-A3B is the smallest official Qwen3 MoE model.** The official Qwen3-0.6B, 1.7B, 4B, 8B and 14B models are all dense transformers. [Qwen](https://qwenlm.github.io/blog/qwen3/?utm_source=chatgpt.com)

However, there are two alternatives.

## 1. Community-released smaller checkpoints

| Model | Total params | Active params | Experts | Top-K |
|---|---:|---:|---:|---:|
| [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B) | 30.5B | 3.3B | 128 | 8 |
| [Qwen3-16B-A3B](https://huggingface.co/kalomaze/Qwen3-16B-A3B) | 16B | ~3.3B | 64 | 8 |
| [Qwen3-REAP-15B-A3B](https://huggingface.co/atbender/Qwen3-REAP-15B-A3B) | 16B | ~3.3B | 64 | 8 |

Both community models prune 50% of the experts from the original model and retain BF16 weights. Neither underwent recovery training after pruning, so expect quality degradation. [Hugging Face](https://huggingface.co/kalomaze/Qwen3-16B-A3B?utm_source=chatgpt.com)

## 2. Create your own smaller Qwen3 MoE for pretraining

**This is what I would recommend for your distributed training research.**

You can preserve the original attention architecture, expert dimensions, and routing mechanism while reducing the number of transformer layers.

| Configuration | Original | Medium | Small | Tiny |
|---|---:|---:|---:|---:|
| Total parameters | 30.5B | 15.6B | 8.1B | 4.5B |
| Layers | 48 | 24 | 12 | 12 |
| Hidden dimension | 2,048 | 2,048 | 2,048 | 2,048 |
| Attention heads | 32 | 32 | 32 | 32 |
| KV heads | 4 | 4 | 4 | 4 |
| Head dimension | 128 | 128 | 128 | 128 |
| Expert intermediate size | 768 | 768 | 768 | 768 |
| Experts | 128 | 128 | 128 | 64 |
| Top-K | 8 | 8 | 8 | 8 |

These are proposed configurations with calculated parameter counts based on the [original Qwen3 MoE configuration](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json). [huggingface.co](https://huggingface.co/Qwen/Qwen3-30B-A3B/raw/main/config.json?utm_source=chatgpt.com)

You can instantiate the 8.1B version directly with Hugging Face Transformers.

```python
import torch
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

config = Qwen3MoeConfig.from_pretrained(
    "Qwen/Qwen3-30B-A3B-Base"
)

config.num_hidden_layers = 12
config.num_experts = 128
config.num_experts_per_tok = 8
config.use_cache = False

with torch.device("meta"):
    model = Qwen3MoeForCausalLM(config)

params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {params / 1e9:.2f}B")
```

This constructs a model for architecture inspection without allocating weight memory. Actual pretraining requires initializing the weights.

## 3. Why I would choose the 8.1B configuration

Reducing layer count while preserving expert count gives you several advantages for infrastructure research.

- Identical per-layer GEMM dimensions to the original Qwen3-30B-A3B.
- Identical routing topology and expert granularity.
- Identical per-layer all-to-all communication shapes for the same token distribution and parallelism configuration.
- Approximately 75% less transformer-block computation.
- Sufficient GPU memory to experiment with different parallelism strategies.

You could benchmark the following configurations on your 8× H100 machine.

| Expert parallelism | Local experts per GPU |
|---|---:|
| EP=1 | 128 |
| EP=2 | 64 |
| EP=4 | 32 |
| EP=8 | 16 |

I would start with **12 layers, 128 experts, top-8 routing**, implement it in [TorchTitan](https://github.com/pytorch/torchtitan), and progressively optimize grouped GEMM, expert parallelism, DeepEP, communication overlap, and FP8 training.

Once the optimizations are validated, scale back to the original 48-layer model to measure end-to-end performance.