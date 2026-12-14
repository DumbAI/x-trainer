"""Qwen3 / Qwen3-MoE decoder (https://huggingface.co/Qwen) on top of GTP consumer ops."""
from __future__ import annotations

import contextlib

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from xtrainer.config import ModelConfig
from xtrainer.dist import ops
from xtrainer.dist.gtp import Runtime
from xtrainer.model.layers import Block, Builder, RMSNorm, rope_tables

_QWEN3 = dict(vocab_size=151936, head_dim=128, rope_theta=1e6, norm_eps=1e-6, n_experts=0)
PRESETS: dict[str, dict] = {
    # dense (tied embeddings for the small models, as released)
    "qwen3-0.6b": dict(_QWEN3, hidden=1024, n_layers=28, n_heads=16, n_kv_heads=8, ffn_hidden=3072,
                       tie_embeddings=True),
    "qwen3-1.7b": dict(_QWEN3, hidden=2048, n_layers=28, n_heads=16, n_kv_heads=8, ffn_hidden=6144,
                       tie_embeddings=True),
    "qwen3-4b": dict(_QWEN3, hidden=2560, n_layers=36, n_heads=32, n_kv_heads=8, ffn_hidden=9728,
                     tie_embeddings=True),
    "qwen3-8b": dict(_QWEN3, hidden=4096, n_layers=36, n_heads=32, n_kv_heads=8, ffn_hidden=12288,
                     tie_embeddings=False),
    # MoE: Qwen3-30B-A3B (48 layers, 128 experts, top-8, expert width 768)
    "qwen3-30b-a3b": dict(_QWEN3, hidden=2048, n_layers=48, n_heads=32, n_kv_heads=4, ffn_hidden=6144,
                          n_experts=128, top_k=8, moe_ffn_hidden=768, norm_topk_prob=True,
                          aux_loss_coef=1e-3, tie_embeddings=False),
}
# Reduced-depth proxies keep the layer dimensions unchanged (the paper's proxy-model methodology, Table 3).
PRESETS["qwen3-30b-a3b-proxy12"] = dict(PRESETS["qwen3-30b-a3b"], n_layers=12)
PRESETS["qwen3-30b-a3b-proxy24"] = dict(PRESETS["qwen3-30b-a3b"], n_layers=24)
# Tiny configs for tests.
PRESETS["tiny"] = dict(_QWEN3, vocab_size=1000, hidden=128, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=32,
                       ffn_hidden=320, tie_embeddings=True)
PRESETS["tiny-moe"] = dict(PRESETS["tiny"], n_experts=16, top_k=4, moe_ffn_hidden=96, tie_embeddings=False)


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig, rt: Runtime, seed: int = 0):
        super().__init__()
        self.cfg, self.rt = cfg, rt
        b = Builder(rt, cfg, seed)
        self.embed = b.dense("embed", (cfg.vocab_size, cfg.hidden))
        self.layers = nn.ModuleList(Block(b, i) for i in range(cfg.n_layers))
        self.norm = RMSNorm(b, "norm", cfg.hidden, cfg.norm_eps)
        self.lm_head = self.embed if cfg.tie_embeddings else b.dense("lm_head", (cfg.vocab_size, cfg.hidden))
        if rt.block_mode:  # FSDP-style baseline: each block is one scheduling unit
            per_block = [blk.gtp_weights() for blk in self.layers]
            for ws in per_block:
                for w in ws:
                    w.chain = None
            rt.make_units(per_block)
        self._rope: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def rope(self, seq_len: int):
        if seq_len not in self._rope:
            self._rope[seq_len] = rope_tables(seq_len, self.cfg.head_dim, self.cfg.rope_theta, self.rt.mesh.device)
        return self._rope[seq_len]

    def hidden_states(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rt = self.rt
        x, delta = ops.embedding(ids, rt, self.embed), None   # residual stream, pending block output
        cos, sin = self.rope(ids.shape[1])
        aux = torch.zeros((), device=x.device)
        for i, blk in enumerate(self.layers):
            unit = rt.units[i] if rt.block_mode else None
            x, delta = rt.unit_enter(unit, x, delta)
            if self.rt.cfg.recompute and torch.is_grad_enabled():
                x, delta, a = checkpoint(blk, x, delta, cos, sin, use_reentrant=False,
                                         context_fn=lambda: (contextlib.nullcontext(), rt.recompute()))
            else:
                x, delta, a = blk(x, delta, cos, sin)
            x, delta = rt.unit_exit(unit, x, delta)
            aux = aux + a
        return self.norm(x, delta)[1], aux / max(1, self.cfg.n_layers)

    def forward(self, ids: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (mean token cross-entropy, router load-balancing loss already scaled by its coefficient)."""
        h, aux = self.hidden_states(ids)
        loss = ops.linear_cross_entropy(h, targets, self.rt, self.lm_head)
        return loss, aux * self.cfg.aux_loss_coef

    @torch.no_grad()
    def logits(self, ids: torch.Tensor) -> torch.Tensor:
        h, _ = self.hidden_states(ids)
        return ops.linear(h, self.rt, self.lm_head).float()

    # ------------------------------------------------------------------ accounting
    def flops_per_token(self, seq_len: int) -> float:
        """Model FLOPs per token for forward+backward: 6 * (active matmul params) + causal attention."""
        c = self.cfg
        attn = c.hidden * (c.n_heads + 2 * c.n_kv_heads) * c.head_dim + c.n_heads * c.head_dim * c.hidden
        mlp = (3 * c.hidden * c.moe_ffn_hidden * c.top_k + c.hidden * c.n_experts) if c.is_moe \
            else 3 * c.hidden * c.ffn_hidden
        dense = c.n_layers * (attn + mlp) + c.vocab_size * c.hidden  # + LM head
        attention = 6 * c.n_layers * c.n_heads * c.head_dim * seq_len  # causal: half of 12*L*d*S
        return 6 * dense + attention

    def num_params(self) -> dict:
        c = self.cfg
        attn = c.hidden * (c.n_heads + 2 * c.n_kv_heads) * c.head_dim + c.n_heads * c.head_dim * c.hidden
        expert = 3 * c.hidden * c.moe_ffn_hidden
        mlp_total = (expert * c.n_experts + c.hidden * c.n_experts) if c.is_moe else 3 * c.hidden * c.ffn_hidden
        mlp_active = (expert * c.top_k + c.hidden * c.n_experts) if c.is_moe else mlp_total
        emb = c.vocab_size * c.hidden * (1 if c.tie_embeddings else 2)
        return {"total": c.n_layers * (attn + mlp_total) + emb, "active": c.n_layers * (attn + mlp_active) + emb}


# ---------------------------------------------------------------------- Hugging Face weights
class LazySafetensors:
    """Read-only mapping over a (sharded) safetensors checkpoint that loads a tensor only when indexed."""

    def __init__(self, path):
        import json
        from pathlib import Path
        from safetensors import safe_open

        path = Path(path)
        idx = path / "model.safetensors.index.json"
        if idx.exists():
            self.where = {k: path / f for k, f in json.loads(idx.read_text())["weight_map"].items()}
        else:
            f = path / "model.safetensors"
            with safe_open(str(f), "pt") as h:
                self.where = {k: f for k in h.keys()}
        self._open = lambda f: safe_open(str(f), "pt")
        self._handles = {}

    def __contains__(self, k):
        return k in self.where

    def __getitem__(self, k):
        f = self.where[k]
        if f not in self._handles:
            self._handles[f] = self._open(f)
        return self._handles[f].get_tensor(k)


@torch.no_grad()
def load_hf_state_dict(model: Transformer, sd: dict[str, torch.Tensor]):
    """Load a Qwen3 / Qwen3-MoE HF state dict (fusing q/k/v and gate/up; slicing this rank's experts)."""
    from xtrainer.dist.gtp import ExpertSet

    c, dev = model.cfg, model.rt.mesh.device

    def get(k):
        return sd[k].to(dev, torch.float32)

    def put(w, full):
        if isinstance(w, ExpertSet):
            for e, f in zip(w.experts, full.unbind(0)):
                e.load_full(f)
        else:
            w.load_full(full)

    put(model.embed, get("model.embed_tokens.weight"))
    if not c.tie_embeddings:
        put(model.lm_head, get("lm_head.weight"))
    model.norm.weight.copy_(get("model.norm.weight"))
    for i, blk in enumerate(model.layers):
        p = f"model.layers.{i}."
        blk.attn_norm.weight.copy_(get(p + "input_layernorm.weight"))
        blk.mlp_norm.weight.copy_(get(p + "post_attention_layernorm.weight"))
        a = p + "self_attn."
        put(blk.attn.wqkv, torch.cat([get(a + "q_proj.weight"), get(a + "k_proj.weight"), get(a + "v_proj.weight")]))
        put(blk.attn.wo, get(a + "o_proj.weight"))
        blk.attn.q_norm.weight.copy_(get(a + "q_norm.weight"))
        blk.attn.k_norm.weight.copy_(get(a + "k_norm.weight"))
        m = p + "mlp."
        if not c.is_moe:
            put(blk.mlp.w13, torch.cat([get(m + "gate_proj.weight"), get(m + "up_proj.weight")]))
            put(blk.mlp.w2, get(m + "down_proj.weight"))
            continue
        n_local = c.n_experts // model.rt.mesh.ep
        lo = model.rt.mesh.ep_rank * n_local
        blk.mlp.router.copy_(get(m + "gate.weight"))
        if m + "experts.gate_up_proj" in sd:   # transformers>=5 fused layout [E, 2I, h] / [E, h, I]
            put(blk.mlp.w13, get(m + "experts.gate_up_proj")[lo: lo + n_local])
            put(blk.mlp.w2, get(m + "experts.down_proj")[lo: lo + n_local])
        else:                                   # per-expert checkpoint layout
            ex = [f"{m}experts.{e}." for e in range(lo, lo + n_local)]
            put(blk.mlp.w13, torch.stack([torch.cat([get(x + "gate_proj.weight"), get(x + "up_proj.weight")])
                                          for x in ex]))
            put(blk.mlp.w2, torch.stack([get(x + "down_proj.weight") for x in ex]))
