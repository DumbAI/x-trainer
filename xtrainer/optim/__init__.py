"""Optimizers over GTP shards and learning-rate schedules."""
from __future__ import annotations

import math

import torch

from xtrainer.config import OptimConfig
from xtrainer.dist.mesh import Mesh


def lr_at(step: int, total: int, cfg: OptimConfig, base_lr: float) -> float:
    """Linear warmup, then cosine / WSD (warmup-stable-decay) / constant down to min_lr_ratio * lr."""
    if step < cfg.warmup_steps:
        return base_lr * (step + 1) / cfg.warmup_steps
    lo = base_lr * cfg.min_lr_ratio
    if cfg.schedule == "constant":
        return base_lr
    if cfg.schedule == "wsd":
        decay_start = int(total * (1 - cfg.decay_frac))
        if step < decay_start:
            return base_lr
        frac = (step - decay_start) / max(1, total - decay_start)
        return lo + (base_lr - lo) * (1 - frac)
    frac = (step - cfg.warmup_steps) / max(1, total - cfg.warmup_steps)
    return lo + (base_lr - lo) * 0.5 * (1 + math.cos(math.pi * min(1.0, frac)))


def build_optimizer(model: torch.nn.Module, cfg: OptimConfig, mesh: Mesh) -> torch.optim.Optimizer:
    """AdamW updates every stored shard element-wise (paper §4.5.1); with cfg.name == "muon", 2-D hidden
    matrices (attention, MLP, experts) use Muon and everything else (embeddings, head, norms, router) AdamW."""
    params = [p for p in model.parameters() if p.requires_grad]
    if cfg.name == "muon":
        from xtrainer.optim.muon import Muon, is_muon_param

        muon = [p for p in params if is_muon_param(p)]
        rest = [p for p in params if not is_muon_param(p)]
        return Muon(muon, rest, cfg, mesh)
    decay = [p for p in params if p.dim() >= 2]
    no_decay = [p for p in params if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": cfg.weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    if cfg.state_dtype == "bf16":
        from xtrainer.optim.adamw import AdamW
        return AdamW(groups, cfg, torch.bfloat16)
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), eps=cfg.eps, fused=True)


def set_lr(opt: torch.optim.Optimizer, step: int, total: int, cfg: OptimConfig) -> float:
    lr = lr_at(step, total, cfg, cfg.lr)
    for g in opt.param_groups:
        base = g.get("base_lr", cfg.lr)
        g["lr"] = lr_at(step, total, cfg, base)
    return lr
