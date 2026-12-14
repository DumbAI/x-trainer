"""Consumer ops: autograd functions that read sharded weights through the GTP consumer interface (§3.2).

Each op receives the weight object `w` (ShardedWeight / ExpertSet) plus its parameter tensor(s) — the latter
only so autograd always runs our backward (even when the activation input needs no grad, e.g. token ids).
Gradients of the parameters are NOT returned through autograd: the op hands the full gradient to
`w.reduce_grad`, which reduce-scatters it straight into the stored shard's `.grad`.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from xtrainer.dist import moe_kernels
from xtrainer.dist.gtp import Runtime
from xtrainer.model import fused


def _flat(t: torch.Tensor) -> torch.Tensor:
    return t.reshape(-1, t.shape[-1])


def _mm(a: torch.Tensor, b: torch.Tensor, dtype: torch.dtype, acc: torch.Tensor | None = None) -> torch.Tensor:
    """a @ b written straight in `dtype` (fp32 accumulation, no cast kernel), or added to `acc` in place inside
    the GEMM. cuBLAS cannot narrow fp32 inputs (exactness tests) to a bf16 output, so that case casts afterwards."""
    if a.dtype != dtype and dtype != torch.float32:
        y = torch.mm(a, b)
        return acc.add_(y) if acc is not None else y.to(dtype)
    if acc is not None:
        return torch.addmm(acc, a, b, out_dtype=dtype, out=acc)
    return torch.mm(a, b, out_dtype=dtype)


# Dense block linears. With parallel.fp8 the public functions below dispatch to the FP8 versions of these ops
# (dist/fp8.py: Transformer Engine GEMMs, quantization fused into the norm / SwiGLU kernels).
class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, rt: Runtime, w, *params):
        weight = rt.materialize(w)
        y = F.linear(x, weight)
        rt.done_forward(w)
        ctx.save_for_backward(x)
        ctx.rt, ctx.w = rt, w
        return y

    @staticmethod
    def backward(ctx, dy):
        (x,) = ctx.saved_tensors
        rt, w = ctx.rt, ctx.w
        weight = rt.materialize(w)   # prefetches the backward successor *before* dgrad (§3.3)
        dx = dy @ weight
        rt.done_backward(w)          # view released before wgrad
        # wgrad straight into the reduce-scatter dtype (fp32 accumulate, no extra cast kernel)
        w.reduce_grad(_mm(_flat(dy).t(), _flat(x), rt.reduce_dtype))
        return (dx, None, None) + (None,) * len(w.params())


def linear(x: torch.Tensor, rt: Runtime, w) -> torch.Tensor:
    """y = x @ W^T with W re-materialized per GEMM."""
    if rt.fp8 is not None:
        return rt.fp8.linear(x, rt, w)
    return _Linear.apply(x, rt, w, *w.params())


class _AddNormLinear(torch.autograd.Function):
    """(h, z) = (x + delta, rms_norm(x + delta) * g @ W^T) saving only h: the GEMM's normalized input is
    recomputed for the weight gradient by the kernel that forms the norm's backward."""

    @staticmethod
    def forward(ctx, x, delta, g, eps: float, rt: Runtime, w, *params):
        h, y = fused.add_rms_norm(x, delta, g, eps)
        weight = rt.materialize(w)
        z = F.linear(y, weight)
        rt.done_forward(w)
        ctx.save_for_backward(h, g)
        ctx.eps, ctx.rt, ctx.w, ctx.has_delta = eps, rt, w, delta is not None
        return h, z

    @staticmethod
    def backward(ctx, dres, dz):
        h, g = ctx.saved_tensors
        rt, w = ctx.rt, ctx.w
        weight = rt.materialize(w)
        dy = dz @ weight
        rt.done_backward(w)
        y, dh, dg = fused.rms_norm_with_grad(h, g, ctx.eps, dy, dres)
        w.reduce_grad(_mm(_flat(dz).t(), _flat(y), rt.reduce_dtype))
        return (dh, dh if ctx.has_delta else None, dg.to(g.dtype), None, None, None) + (None,) * len(w.params())


def add_norm_linear(x: torch.Tensor, delta: torch.Tensor | None, norm, rt: Runtime, w):
    """(h, z): h = x + delta (residual stream), z = rms_norm(h) @ W^T with W re-materialized per GEMM."""
    if rt.fp8 is not None:
        return rt.fp8.add_norm_linear(x, delta, norm, rt, w)
    return _AddNormLinear.apply(x, delta, norm.weight, norm.eps, rt, w, *w.params())


class _SwiGLULinear(torch.autograd.Function):
    """y = swiglu(h) @ W^T saving only h: the SwiGLU output is recomputed in backward by the same kernel that
    forms its gradient (one extra write of the output, one saved activation fewer)."""

    @staticmethod
    def forward(ctx, h, rt: Runtime, w, *params):
        weight = rt.materialize(w)
        y = F.linear(fused.swiglu(h), weight)
        rt.done_forward(w)
        ctx.save_for_backward(h)
        ctx.rt, ctx.w = rt, w
        return y

    @staticmethod
    def backward(ctx, dy):
        (h,) = ctx.saved_tensors
        rt, w = ctx.rt, ctx.w
        weight = rt.materialize(w)
        da = dy @ weight
        rt.done_backward(w)
        a, dh = fused.swiglu_with_grad(h, da)
        w.reduce_grad(_mm(_flat(dy).t(), _flat(a), rt.reduce_dtype))
        return (dh, None, None) + (None,) * len(w.params())


def mlp(x: torch.Tensor, delta: torch.Tensor | None, norm, rt: Runtime, w13, w2):
    """(h, swiglu(rms_norm(h) @ W13^T) @ W2^T) with h = x + delta: the dense MLP block."""
    if rt.fp8 is not None:
        return rt.fp8.mlp(x, delta, norm, rt, w13, w2)
    h, gate_up = add_norm_linear(x, delta, norm, rt, w13)
    return h, _SwiGLULinear.apply(gate_up, rt, w2, *w2.params())


def _grouped_mm(a, b, offs):
    """F.grouped_mm with a reference fallback for non-bf16 dtypes (exactness tests run in fp32)."""
    if a.dtype == torch.bfloat16:
        return F.grouped_mm(a, b, offs=offs)
    ends = offs.tolist()
    starts = [0] + ends[:-1]
    if a.dim() == 2 and b.dim() == 3:          # [T, K] x [E, K, N] -> [T, N]
        return torch.cat([a[s:e] @ b[i] for i, (s, e) in enumerate(zip(starts, ends))]) if ends[-1] else \
            a.new_zeros(0, b.shape[-1])
    return torch.stack([a[:, s:e] @ b[s:e] for s, e in zip(starts, ends)])  # [K, T] x [T, N] -> [E, K, N]


class _GroupedLinear(torch.autograd.Function):
    """Grouped GEMM over the local experts: token rows of x are grouped by expert via cumulative `offs`.

    gather/slots: the input rows are x[gather] (expert copies of received tokens). Only x is saved and the
    copies are re-gathered for wgrad, and dx sums the copies back (slots: the copies of each x row).
    """

    @staticmethod
    def forward(ctx, x, offs, gather, slots, rt: Runtime, w, *params):
        weight = rt.materialize(w)                       # [E_local, out, in] — one coalesced gather (C3)
        xin = x if gather is None else x.index_select(0, gather)
        y = _grouped_mm(xin, weight.transpose(-2, -1), offs) if xin.shape[0] else x.new_zeros(0, weight.shape[1])
        rt.done_forward(w)
        ctx.save_for_backward(x, offs, gather, slots)
        ctx.rt, ctx.w = rt, w
        return y

    @staticmethod
    def backward(ctx, dy):
        x, offs, gather, slots = ctx.saved_tensors
        rt, w = ctx.rt, ctx.w
        weight = rt.materialize(w)
        rows = x.shape[0] if gather is None else gather.shape[0]
        dxin = _grouped_mm(dy.contiguous(), weight, offs) if rows else dy.new_zeros(0, weight.shape[-1])
        rt.done_backward(w)
        dx = dxin if gather is None else moe_kernels.gather_sum(dxin, slots)
        if rows:
            xin = x if gather is None else x.index_select(0, gather)
            dw = _grouped_mm(dy.t(), xin, offs)           # [E_local, out, in]
        else:                                             # no tokens routed here: still join the collectives
            dw = dy.new_zeros(w.shape)
        w.reduce_grad(dw)
        return (dx, None, None, None, None, None) + (None,) * len(w.params())


def grouped_linear(x: torch.Tensor, offs: torch.Tensor, rt: Runtime, w, gather=None, slots=None) -> torch.Tensor:
    return _GroupedLinear.apply(x, offs, gather, slots, rt, w, *w.params())


class _RouterLinear(torch.autograd.Function):
    """fp32 router logits from bf16 activations; saves the bf16 input instead of an fp32 copy."""

    @staticmethod
    def forward(ctx, x, weight):
        ctx.save_for_backward(x, weight)
        return F.linear(x.float(), weight)

    @staticmethod
    def backward(ctx, g):
        x, weight = ctx.saved_tensors
        return (g @ weight).to(x.dtype), g.t() @ x.float()


def router_logits(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return _RouterLinear.apply(x, weight)


class _Embedding(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ids, rt: Runtime, w, *params):
        weight = rt.materialize(w)
        out = F.embedding(ids, weight)
        rt.done_forward(w)
        ctx.save_for_backward(ids)
        ctx.w = w
        return out

    @staticmethod
    def backward(ctx, dout):
        (ids,) = ctx.saved_tensors
        w = ctx.w
        g = torch.zeros(w.shape, device=dout.device, dtype=torch.float32)   # cast by the reduce-scatter
        g.index_add_(0, ids.reshape(-1), _flat(dout).float())
        w.reduce_grad(g)
        return (None, None, None) + (None,) * len(w.params())


def embedding(ids: torch.Tensor, rt: Runtime, w) -> torch.Tensor:
    return _Embedding.apply(ids, rt, w, *w.params())


class _LinearCrossEntropy(torch.autograd.Function):
    """Mean cross-entropy of logits = x @ W^T, computed in token chunks so [tokens, vocab] logits never
    exist at once. Gradients are formed in the forward pass (the loss is the graph's root), so the
    vocabulary-sized weight is read by exactly one consumer and needs no re-gather in backward."""

    @staticmethod
    def forward(ctx, x, targets, rt: Runtime, w, chunk: int, need_grad: bool, *params):
        weight = rt.materialize(w)                       # [V, h]
        x2, t = _flat(x), targets.reshape(-1)
        valid = t != -100
        n = valid.sum().clamp(min=1)
        scale = valid.float() / n                        # d(mean loss)/d(token loss)
        t = t.clamp(min=0)
        dx = torch.empty_like(x2) if need_grad else None
        dw = None
        loss = torch.zeros((), device=x.device, dtype=torch.float32)
        for s in range(0, x2.shape[0], chunk):
            xc = x2[s: s + chunk]
            loss_c, g = fused.cross_entropy_chunk(xc @ weight.t(), t[s: s + chunk], scale[s: s + chunk], need_grad)
            loss += loss_c
            if need_grad:
                dx[s: s + chunk] = g @ weight
                # chunk weight gradients accumulate inside the GEMM (C += A @ B), in the reduce dtype
                dw = _mm(g.t(), xc, rt.reduce_dtype, acc=dw)
        rt.done_forward(w)
        ctx.save_for_backward(dx, dw)
        ctx.w, ctx.x_shape = w, x.shape
        return loss / n

    @staticmethod
    def backward(ctx, dloss):
        dx, dw = ctx.saved_tensors
        ctx.w.reduce_grad(dw.mul_(dloss))
        return (dx.mul(dloss.to(dx.dtype)).view(ctx.x_shape), None, None, None, None, None) + \
            (None,) * len(ctx.w.params())


def linear_cross_entropy(x: torch.Tensor, targets: torch.Tensor, rt: Runtime, w, chunk: int = 4096):
    need_grad = torch.is_grad_enabled() and x.requires_grad
    return _LinearCrossEntropy.apply(x, targets, rt, w, chunk, need_grad, *w.params())
