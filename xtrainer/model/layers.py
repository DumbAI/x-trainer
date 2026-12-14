"""Transformer building blocks. Linear weights are GTP ShardedWeights read through consumer ops;
small weights (norms, router) are ordinary replicated FP32 parameters."""
from __future__ import annotations

import math
import zlib

import torch
import torch.nn as nn
import torch.nn.functional as F

from xtrainer.config import ModelConfig
from xtrainer.dist import moe_comm, ops
from xtrainer.model import fused
from xtrainer.dist.gtp import ExpertSet, Runtime, ShardedWeight


class Builder:
    """Creates weights with sharding decided by the parallel config, and deterministic initialization
    that depends only on (seed, weight name) — never on the parallel layout — so every layout trains the
    same model."""

    def __init__(self, rt: Runtime, cfg: ModelConfig, seed: int = 0):
        self.rt, self.cfg, self.seed = rt, cfg, seed
        self.mesh = rt.mesh

    def randn(self, name: str, shape, std: float) -> torch.Tensor:
        g = torch.Generator(device=self.mesh.device).manual_seed(self.seed * 1_000_003 + zlib.crc32(name.encode()))
        return torch.randn(shape, generator=g, device=self.mesh.device) * std

    def dense(self, name: str, shape: tuple[int, ...], fp8: bool = False) -> ShardedWeight:
        """fp8: a block linear, stored and gathered in FP8 when parallel.fp8 is on."""
        m, p = self.mesh, self.rt.cfg
        shard = m.dense_r > 1 and math.prod(shape) >= p.replicate_numel  # selective sharding (§4.1.1)
        w = ShardedWeight(self.rt, name, shape, m.dense_wg if shard else None, chain=self.rt.chain("dense"),
                          replica_group=m.dense_rep if shard else m.world_group, fp8=fp8 and p.fp8)
        w.load_full(self.randn(name, shape, self.cfg.init_std))
        return w

    def experts(self, name: str, kind: str, shape: tuple[int, int]):
        """Local experts' weights for one grouped GEMM (kind 'fc1' or 'fc2'): [E_local, out, in]."""
        m, p = self.mesh, self.rt.cfg
        n_local = self.cfg.n_experts // m.ep
        first = m.ep_rank * n_local
        chain = self.rt.chain(f"expert_{kind}" if p.separate_expert_chains else "expert")
        rows = shape[0]
        inits = [self.randn(f"{name}.{first + i}", shape, self.cfg.init_std) for i in range(n_local)]
        if p.coalesce_experts:                      # C3: one weight, one all-gather per grouped GEMM
            w = ShardedWeight(self.rt, name, (n_local, *shape), m.expert_wg, chain, m.expert_rep,
                              global_rows=self.cfg.n_experts * rows, global_row_offset=first * rows)
            w.load_full(torch.stack(inits))
            return w
        ws = []
        for i, init in enumerate(inits):
            e = ShardedWeight(self.rt, f"{name}.{first + i}", shape, m.expert_wg, None, m.expert_rep,
                              global_rows=self.cfg.n_experts * rows, global_row_offset=(first + i) * rows,
                              ckpt_key=name)
            e.load_full(init)
            ws.append(e)
        return ExpertSet(ws, chain)

    def replicated(self, name: str, shape, std: float | None = None) -> nn.Parameter:
        t = torch.ones(shape, device=self.mesh.device) if std is None else self.randn(name, shape, std)
        return nn.Parameter(t)


class RMSNorm(nn.Module):
    def __init__(self, b: Builder, name: str, dim: int, eps: float):
        super().__init__()
        self.weight = b.replicated(name, (dim,))
        self.eps = eps

    def forward(self, x: torch.Tensor, delta: torch.Tensor | None = None):
        """(h, rms_norm(h)) for h = x + delta: the pending residual add is fused into the norm."""
        return fused.add_rms_norm(x, delta, self.weight, self.eps)


def rope_tables(seq_len: int, head_dim: int, theta: float, device) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    freqs = torch.outer(torch.arange(seq_len, device=device, dtype=torch.float32), inv)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


class Attention(nn.Module):
    def __init__(self, b: Builder, prefix: str):
        super().__init__()
        c = b.cfg
        self.rt = b.rt
        self.nh, self.nkv, self.hd = c.n_heads, c.n_kv_heads, c.head_dim
        self.wqkv = b.dense(f"{prefix}.wqkv", ((c.n_heads + 2 * c.n_kv_heads) * c.head_dim, c.hidden), fp8=True)
        self.wo = b.dense(f"{prefix}.wo", (c.hidden, c.n_heads * c.head_dim), fp8=True)
        self.wqkv.muon_splits = [c.n_heads * c.head_dim, c.n_kv_heads * c.head_dim, c.n_kv_heads * c.head_dim]
        self.q_norm = RMSNorm(b, f"{prefix}.q_norm", c.head_dim, c.norm_eps)
        self.k_norm = RMSNorm(b, f"{prefix}.k_norm", c.head_dim, c.norm_eps)

    def forward(self, x, delta, norm, cos, sin):
        """(h, attention(norm(h))) for the residual stream h = x + delta."""
        B, S, _ = x.shape
        h, qkv = ops.add_norm_linear(x, delta, norm, self.rt, self.wqkv)
        qkv = qkv.view(B, S, self.nh + 2 * self.nkv, self.hd)
        q, k, v = fused.qkv_norm_rope(qkv, self.q_norm.weight, self.k_norm.weight, self.q_norm.eps, cos, sin,
                                      self.nh, self.nkv)                    # per-head QK-norm + RoPE
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                           is_causal=True, enable_gqa=True)
        return h, ops.linear(o.transpose(1, 2).reshape(B, S, -1), self.rt, self.wo)

    def gtp_weights(self):
        return [self.wqkv, self.wo]


class MLP(nn.Module):
    def __init__(self, b: Builder, prefix: str):
        super().__init__()
        c = b.cfg
        self.rt = b.rt
        self.w13 = b.dense(f"{prefix}.w13", (2 * c.ffn_hidden, c.hidden), fp8=True)   # gate and up fused: one GEMM
        self.w2 = b.dense(f"{prefix}.w2", (c.hidden, c.ffn_hidden), fp8=True)
        self.w13.muon_splits = [c.ffn_hidden, c.ffn_hidden]

    def forward(self, x, delta, norm):
        """(h, mlp(norm(h)), no aux loss) for the residual stream h = x + delta."""
        h, out = ops.mlp(x, delta, norm, self.rt, self.w13, self.w2)
        return h, out, None

    def gtp_weights(self):
        return [self.w13, self.w2]


class MoE(nn.Module):
    """Top-k routed experts (Qwen3-MoE): softmax router, normalized top-k, SwiGLU experts, EP all-to-all,
    and EGTP-sharded expert weights consumed by grouped GEMMs (GFC1 = w13, GFC2 = w2)."""

    def __init__(self, b: Builder, prefix: str):
        super().__init__()
        c = b.cfg
        self.rt, self.mesh = b.rt, b.mesh
        self.E, self.k, self.norm_topk = c.n_experts, c.top_k, c.norm_topk_prob
        assert c.n_experts % b.mesh.ep == 0
        self.router = b.replicated(f"{prefix}.router", (c.n_experts, c.hidden), c.init_std)
        self.w13 = b.experts(f"{prefix}.w13", "fc1", (2 * c.moe_ffn_hidden, c.hidden))
        self.w2 = b.experts(f"{prefix}.w2", "fc2", (c.hidden, c.moe_ffn_hidden))
        for w in (self.w13.experts if isinstance(self.w13, ExpertSet) else [self.w13]):
            w.muon_splits = [c.moe_ffn_hidden, c.moe_ffn_hidden]
        self._routes = []  # routing plans of forwards whose recompute is still pending

    def forward(self, x, delta, norm):
        """(h, moe(norm(h)), router aux loss) for the residual stream h = x + delta."""
        res, x = norm(x, delta)
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        T = x.shape[0]
        probs = ops.router_logits(x, self.router).softmax(dim=-1)
        topv, topi = probs.topk(self.k, dim=-1)
        if self.norm_topk:
            topv = topv / topv.sum(dim=-1, keepdim=True)
        counts = torch.bincount(topi.reshape(-1), minlength=self.E)
        # Switch-style load-balancing loss on this rank's tokens: E * sum_e f_e * P_e
        aux = self.E * torch.dot(counts.float() / (T * self.k), probs.mean(dim=0))

        rt, m = self.rt, self.mesh
        n_local = self.E // m.ep
        # Under activation recompute the forward's routing plan is reused (no host sync, no index pass).
        reuse = self._routes.pop() if rt.phase == "recompute" and self._routes else None
        r = moe_comm.plan(topi, n_local, m.ep, m.ep_group, reuse)
        if rt.phase == "fwd" and rt.cfg.recompute and torch.is_grad_enabled():
            self._routes.append(r)
        x_recv, w_copy = moe_comm.dispatch(x, topv, r, n_local)
        h = ops.grouped_linear(x_recv, r.offs, rt, self.w13, gather=r.copy_pair, slots=r.slots)
        h = fused.swiglu_scaled(h, w_copy)                  # routing weight applied before the (linear) w2
        out = moe_comm.combine(ops.grouped_linear(h, r.offs, rt, self.w2), r)
        return res, out.view(shape), aux

    def gtp_weights(self):
        return [self.w13, self.w2]


class Block(nn.Module):
    def __init__(self, b: Builder, i: int):
        super().__init__()
        c = b.cfg
        p = f"layers.{i}"
        self.attn_norm = RMSNorm(b, f"{p}.attn_norm", c.hidden, c.norm_eps)
        self.attn = Attention(b, f"{p}.attn")
        self.mlp_norm = RMSNorm(b, f"{p}.mlp_norm", c.hidden, c.norm_eps)
        self.mlp = MoE(b, f"{p}.moe") if c.is_moe else MLP(b, f"{p}.mlp")

    def forward(self, x, delta, cos, sin):
        """Residual stream x plus the previous block's pending output delta (added inside the first norm).
        Returns (residual stream, this block's MLP output still to be added, router aux loss)."""
        h, a = self.attn(x, delta, self.attn_norm, cos, sin)
        h, m, aux = self.mlp(h, a, self.mlp_norm)
        if aux is None:
            aux = torch.zeros((), device=x.device)
        return h, m, aux

    def gtp_weights(self):
        return self.attn.gtp_weights() + self.mlp.gtp_weights()
