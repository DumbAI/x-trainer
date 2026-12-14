"""Typed run configuration: dataclasses, loaded from a TOML file plus `--section.key=value` overrides."""
from __future__ import annotations

import ast
import dataclasses
import tomllib
from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    preset: str = ""                 # e.g. "qwen3-0.6b"; preset values are applied before explicit keys
    vocab_size: int = 151936
    hidden: int = 1024
    n_layers: int = 28
    n_heads: int = 16
    n_kv_heads: int = 8
    head_dim: int = 128
    ffn_hidden: int = 3072           # dense MLP intermediate size
    # Mixture-of-experts (n_experts == 0 -> dense model)
    n_experts: int = 0
    top_k: int = 8
    moe_ffn_hidden: int = 768
    norm_topk_prob: bool = True
    aux_loss_coef: float = 1e-3
    rope_theta: float = 1e6
    norm_eps: float = 1e-6
    tie_embeddings: bool = True
    init_std: float = 0.02

    @property
    def is_moe(self) -> bool:
        return self.n_experts > 0


@dataclass
class ParallelConfig:
    """Generalized tensor parallelism degrees and scheduling policies (paper §2, §3.3). TP degree t = 1."""
    dense_r: int = 8                 # dense re-materialization degree r (weight-group size); 1 == DDP
    ep: int = 1                      # expert-parallel degree
    expert_r: int = 1                # EGTP degree r_e (shards each expert weight across EP groups)
    align: int = 1                   # row alignment `a` of each stored shard (Eq. 5); 1 for BF16
    replicate_numel: int = 0         # weights with fewer elements stay replicated (selective sharding, §4.1.1)
    compute_dtype: str = "bf16"      # dtype of compute shards / all-gathers ("fp32" for exactness tests)
    grad_reduce_dtype: str = "fp32"  # dtype of gradient reduce-scatter
    fp8: bool = False                # block linears (qkv, o, gate_up, down) as FP8 GEMMs via Transformer Engine
                                     # (per-tensor current scaling, E4M3 fwd / E5M2 grads; xtrainer/dist/fp8.py)
    # scheduling (C1/C2/C3) and ablation switches
    prefetch: bool = True
    lookahead: int = 1
    separate_expert_chains: bool = True   # C1: GFC1 and GFC2 prefetch along separate chains
    consumer_waits: bool = True           # C2: each GEMM waits only on its own all-gather
    coalesce_experts: bool = True         # C3: one all-gather for all local experts of a grouped GEMM
    granularity: str = "gemm"             # "gemm" (GTP) | "block" (FSDP-style unit scheduling baseline)
    max_inflight_rs: int = 2              # bound on outstanding gradient reduce-scatters (memory, P2)
    recompute: bool = False               # full activation recomputation per transformer block
    gather_impl: str = "nccl"             # "copy_engine": weight all-gathers as NVLink peer reads by copy engines (no SMs)


@dataclass
class OptimConfig:
    name: str = "adamw"              # "adamw" | "muon" (Muon on hidden matrices, AdamW elsewhere)
    lr: float = 3e-4
    min_lr_ratio: float = 0.1
    schedule: str = "cosine"         # "cosine" | "wsd" | "constant"
    warmup_steps: int = 100
    decay_frac: float = 0.2          # WSD: fraction of steps spent decaying
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    grad_clip: float = 1.0
    state_dtype: str = "fp32"        # AdamW moment dtype; "bf16" halves optimizer memory (xtrainer/optim/adamw.py)
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5
    muon_mode: str = "duplicated"    # "duplicated" | "layer_sharded" Newton-Schulz placement (§4.5.2)


@dataclass
class DataConfig:
    path: str = "/scratch-nvme/x-trainer-data/fineweb-edu-10BT-qwen3"
    seq_len: int = 4096
    seed: int = 1234


@dataclass
class TrainConfig:
    run_name: str = "debug"
    out_dir: str = "output/runs"
    steps: int = 100
    global_batch: int = 64           # sequences per optimizer step (across all GPUs)
    micro_batch: int = 4             # sequences per GPU per microbatch
    seed: int = 0
    log_every: int = 10
    eval_every: int = 0              # 0 disables periodic eval
    eval_batches: int = 20
    ckpt_every: int = 0
    ckpt_dir: str = ""               # where checkpoints go (default: out_dir/run_name); big models -> NVMe
    resume: str = ""                 # checkpoint directory to resume from
    init_from_hf: str = ""           # e.g. "Qwen/Qwen3-0.6B" to start from released weights
    profile_steps: str = ""          # e.g. "10,12" -> torch.profiler trace of steps [10, 12)
    compile: bool = True             # torch.compile the element-wise block pieces (xtrainer/model/fused.py)


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    parallel: ParallelConfig = field(default_factory=ParallelConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _coerce(value: str, current):
    if isinstance(current, bool):
        return value.lower() in ("1", "true", "yes", "on")
    if isinstance(current, (int, float)):
        return type(current)(ast.literal_eval(value))
    return value


def _apply(section, values: dict, strict: bool = True):
    names = {f.name for f in dataclasses.fields(section)}
    for k, v in values.items():
        if k not in names:
            if strict:
                raise KeyError(f"unknown config key {type(section).__name__}.{k}")
            continue
        setattr(section, k, _coerce(v, getattr(section, k)) if isinstance(v, str) else v)


def load_config(path: str | None = None, overrides: list[str] | None = None) -> Config:
    """Build a Config from an optional TOML file and `section.key=value` overrides (CLI style)."""
    from xtrainer.model.qwen3 import PRESETS

    cfg = Config()
    raw: dict = {}
    if path:
        with open(path, "rb") as f:
            raw = tomllib.load(f)
    for item in overrides or []:
        key, _, value = item.lstrip("-").partition("=")
        section, _, name = key.partition(".")
        raw.setdefault(section, {})[name] = value
    model_raw = dict(raw.get("model", {}))
    preset = model_raw.get("preset", "")
    if preset:
        _apply(cfg.model, PRESETS[preset])  # preset first, explicit keys win
    for section in ("model", "parallel", "optim", "data", "train"):
        _apply(getattr(cfg, section), raw.get(section, {}))
    return cfg
