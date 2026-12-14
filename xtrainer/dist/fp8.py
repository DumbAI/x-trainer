"""FP8 transformer-block linears (qkv, o, gate_up, down): `parallel.fp8`, GEMMs through Transformer Engine.

Recipe: TE's Float8CurrentScaling with Format.HYBRID: per-tensor current scaling (every tensor is scaled by its
own amax when it is quantized, no amax history); activations and weights E4M3, output gradients E5M2; FP32
accumulation, split accumulator for dgrad / wgrad. The LM head, embedding, router and attention stay BF16.
FP8 GEMMs need every dimension divisible by 16.

Weights: a weight only changes at the optimizer step, so each GPU quantizes its shard once per step
(`refresh_shards`): amax is reduced over the weight group, so all shards share the full weight's scale, and the
shard is written in E4M3 in both layouts (rows of W for fprop, its columns of W^T for dgrad). These E4M3 shards
replace the BF16 compute shard (same bytes) and are what GTP all-gathers, in the layout the consumer reads
(ShardedWeight.prefetch): half the BF16 gather traffic, and no per-micro-batch weight quantization.

    fprop  y  = x  @ W^T   general_gemm(W[E4M3 rowwise],    x[E4M3 rowwise],     "TN")
    dgrad  dx = dy @ W     general_gemm(W[E4M3 columnwise], dy[E5M2 rowwise],    "NN")
    wgrad  dW = dy^T @ x   general_gemm(x[E4M3 columnwise], dy[E5M2 columnwise], "NT")

Activation quantization is fused into the element-wise kernels that produce the GEMM inputs (Triton, below)
rather than run as amax / cast / cast-transpose passes over a BF16 copy:
* forward: the residual-add + RMSNorm kernel also reduces amax(y), and a second pass writes y in E4M3 from h
  (y never exists in BF16). SwiGLU likewise: an amax pass, then the E4M3 write.
* backward: the wgrad operands y^T and a^T are the forward's tensors recomputed bit-identically, so they are
  written transposed in E4M3 in one pass with the forward's scale (no amax pass, no BF16 copy). The SwiGLU
  backward writes d(gate_up) in E5M2 in both layouts after an amax pass, together with a^T. This is why the
  MLP (norm, gate_up, SwiGLU, down) is one autograd op here: its FP8 gradient never crosses an autograd edge.
TE's quantizer still handles the attention output (forward; its transpose for wgrad is fused) and the E5M2
gradients that reach qkv, o and down from attention and the residual stream.
"""
from __future__ import annotations

import torch
import torch.distributed as dist
import transformer_engine.pytorch  # noqa: F401  (loads the transformer_engine_torch extension)
import transformer_engine_torch as tex
import triton
import triton.language as tl
from transformer_engine.pytorch.cpp_extensions import general_gemm
from transformer_engine.pytorch.tensor.float8_tensor import Float8CurrentScalingQuantizer
from transformer_engine.pytorch.tensor.storage.float8_tensor_storage import Float8TensorStorage

from xtrainer.model import fused

_GRAD = Float8CurrentScalingQuantizer(tex.DType.kFloat8E5M2, torch.device("cuda"), rowwise=True, columnwise=True)


# ------------------------------------------------------------------------------------------------- GEMMs
# Weights arrive as FP8 storage from the GTP runtime: W rowwise in forward phases, W^T in backward.
def _fprop(xq, wq, dtype: torch.dtype) -> torch.Tensor:
    y, *_ = general_gemm(wq, xq, out_dtype=dtype, layout="TN", use_split_accumulator=False)
    return y


def _dgrad(gq, wq_t, dtype: torch.dtype) -> torch.Tensor:
    dx, *_ = general_gemm(wq_t, gq, out_dtype=dtype, layout="NN", use_split_accumulator=True)
    return dx


def _wgrad(gq, xq_t, out_dtype: torch.dtype) -> torch.Tensor:
    dw, *_ = general_gemm(xq_t, gq, out_dtype=out_dtype, layout="NT", use_split_accumulator=True)
    return dw


def storage(data, scale_inv, fp8_dtype=tex.DType.kFloat8E4M3, data_t=None) -> Float8TensorStorage:
    """TE view of FP8 bytes (ours, not TE-allocated): rowwise [M, C] and/or columnwise [C, M]."""
    return Float8TensorStorage(data=None if data is None else data.view(torch.uint8),
                               data_transpose=None if data_t is None else data_t.view(torch.uint8),
                               fp8_scale_inv=scale_inv, fp8_dtype=fp8_dtype, fake_dtype=torch.bfloat16)


# ------------------------------------------------------------------------------------------------ kernels
@triton.jit
def _scale(amax_ptr, FMAX: tl.constexpr):
    """TE's current-scaling rule: FMAX / amax, 1 when amax is 0 or inf, FLT_MAX when the quotient overflows."""
    amax = tl.load(amax_ptr)
    scale = tl.minimum(tl.math.div_rn(FMAX, amax), 3.4028234663852886e38)     # IEEE division, as TE
    return tl.where((amax == 0.0) | (amax > 3.4028234663852886e38), 1.0, scale)


@triton.jit
def _value(src_ptr, rstd_ptr, w_ptr, rows, cols, M, C, MODE: tl.constexpr):
    """fp32 tile of the tensor being quantized: MODE 0 x, 1 rms_norm(h) * w (from the stored rstd), 2 swiglu(h)."""
    mask = (rows[:, None] < M) & (cols[None, :] < C)
    r = rows[:, None].to(tl.int64)
    if MODE == 2:
        p = src_ptr + r * (2 * C) + cols[None, :]
        gate = tl.load(p, mask=mask, other=0.0).to(tl.float32)
        v = gate * tl.sigmoid(gate) * tl.load(p + C, mask=mask, other=0.0).to(tl.float32)
    else:
        v = tl.load(src_ptr + r * C + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        if MODE == 1:
            v = v * tl.load(rstd_ptr + rows, mask=rows < M, other=0.0)[:, None] \
                * tl.load(w_ptr + cols, mask=cols < C, other=0.0).to(tl.float32)[None, :]
    return v, mask


@triton.jit
def _amax_kernel(src_ptr, rstd_ptr, w_ptr, amax_ptr, M, C, MODE: tl.constexpr, BM: tl.constexpr, BC: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BC + tl.arange(0, BC)
    v, _ = _value(src_ptr, rstd_ptr, w_ptr, rows, cols, M, C, MODE)
    tl.atomic_max(amax_ptr, tl.max(tl.abs(v)))


@triton.jit
def _cast_kernel(src_ptr, rstd_ptr, w_ptr, amax_ptr, out_ptr, out_t_ptr, scale_inv_ptr, M, C, MODE: tl.constexpr,
                 ROW: tl.constexpr, COL: tl.constexpr, BM: tl.constexpr, BC: tl.constexpr):
    """E4M3 copy with the scale from amax: rowwise [M, C] (ROW) and/or transposed [C, M] (COL)."""
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BC + tl.arange(0, BC)
    v, mask = _value(src_ptr, rstd_ptr, w_ptr, rows, cols, M, C, MODE)
    scale = _scale(amax_ptr, 448.0)
    q = tl.clamp(v * scale, -448.0, 448.0).to(tl.float8e4nv)
    if ROW:
        tl.store(out_ptr + rows[:, None].to(tl.int64) * C + cols[None, :], q, mask=mask)
    if COL:
        tl.store(out_t_ptr + cols[:, None].to(tl.int64) * M + rows[None, :], tl.trans(q), mask=tl.trans(mask))
    if (tl.program_id(0) == 0) & (tl.program_id(1) == 0):
        tl.store(scale_inv_ptr, tl.math.div_rn(1.0, scale))


@triton.jit
def _add_rms_norm_amax_kernel(x_ptr, d_ptr, w_ptr, h_ptr, rstd_ptr, amax_ptr, M, eps, N: tl.constexpr,
                              BLOCK_N: tl.constexpr, ROWS: tl.constexpr, HAS_DELTA: tl.constexpr):
    """fused._add_rms_norm_fwd_kernel that stores rstd and reduces amax(y) instead of writing y."""
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    m = cols < N
    w = tl.load(w_ptr + cols, mask=m, other=0.0).to(tl.float32)
    amax = tl.zeros((), dtype=tl.float32)
    for i in range(ROWS):
        row = pid * ROWS + i
        if row < M:
            off = row.to(tl.int64) * N + cols
            h = tl.load(x_ptr + off, mask=m, other=0.0)
            if HAS_DELTA:
                h = (h.to(tl.float32) + tl.load(d_ptr + off, mask=m, other=0.0).to(tl.float32)).to(h_ptr.dtype.element_ty)
                tl.store(h_ptr + off, h, mask=m)
            hf = h.to(tl.float32)
            rstd = 1.0 / tl.sqrt(tl.sum(hf * hf, axis=0) / N + eps)
            tl.store(rstd_ptr + row, rstd)
            amax = tl.maximum(amax, tl.max(tl.abs(hf * rstd * w)))
    tl.atomic_max(amax_ptr, amax)


@triton.jit
def _swiglu_grad(h_ptr, da_ptr, rows, cols, M, F):
    """a = silu(gate) * up and the gradients (dgate, dup) for a tile; same formulas as fused.py."""
    mask = (rows[:, None] < M) & (cols[None, :] < F)
    r = rows[:, None].to(tl.int64)
    p = h_ptr + r * (2 * F) + cols[None, :]
    gate = tl.load(p, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(p + F, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(da_ptr + r * F + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(gate)
    silu = gate * sig
    return silu * up, g * up * sig * (1 + gate * (1 - sig)), g * silu, mask


@triton.jit
def _swiglu_bwd_amax_kernel(h_ptr, da_ptr, amax_ptr, M, F, BM: tl.constexpr, BF: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BF + tl.arange(0, BF)
    _, dgate, dup, _ = _swiglu_grad(h_ptr, da_ptr, rows, cols, M, F)
    tl.atomic_max(amax_ptr, tl.maximum(tl.max(tl.abs(dgate)), tl.max(tl.abs(dup))))


@triton.jit
def _swiglu_bwd_cast_kernel(h_ptr, da_ptr, amax_ptr, dh_ptr, dh_t_ptr, a_t_ptr, scale_inv_ptr, M, F,
                            BM: tl.constexpr, BF: tl.constexpr):
    """d(gate_up) in E5M2, rowwise [M, 2F] and transposed [2F, M], and a^T [F, M] in E4M3 with the forward's
    scale. amax_ptr / scale_inv_ptr: [a, d(gate_up)]."""
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BF + tl.arange(0, BF)
    a, dgate, dup, mask = _swiglu_grad(h_ptr, da_ptr, rows, cols, M, F)
    sa = _scale(amax_ptr, 448.0)
    sd = _scale(amax_ptr + 1, 57344.0)
    qa = tl.clamp(a * sa, -448.0, 448.0).to(tl.float8e4nv)
    qg = tl.clamp(dgate * sd, -57344.0, 57344.0).to(tl.float8e5)
    qu = tl.clamp(dup * sd, -57344.0, 57344.0).to(tl.float8e5)
    off = rows[:, None].to(tl.int64) * (2 * F) + cols[None, :]
    tl.store(dh_ptr + off, qg, mask=mask)
    tl.store(dh_ptr + off + F, qu, mask=mask)
    off_t = cols[:, None].to(tl.int64) * M + rows[None, :]
    mask_t = tl.trans(mask)
    tl.store(dh_t_ptr + off_t, tl.trans(qg), mask=mask_t)
    tl.store(dh_t_ptr + off_t + F * M, tl.trans(qu), mask=mask_t)
    tl.store(a_t_ptr + off_t, tl.trans(qa), mask=mask_t)
    if (tl.program_id(0) == 0) & (tl.program_id(1) == 0):
        tl.store(scale_inv_ptr, tl.math.div_rn(1.0, sa))
        tl.store(scale_inv_ptr + 1, tl.math.div_rn(1.0, sd))


_BM, _BC = 64, 128       # tile of the amax / cast kernels
_NORM_ROWS = 16


def _amax(src, M: int, C: int, mode: int, amax: torch.Tensor, rstd=None, w=None):
    """amax of the MODE tensor (see _value) into `amax` (zero-initialized)."""
    _amax_kernel[(triton.cdiv(M, _BM), triton.cdiv(C, _BC))](src, rstd if rstd is not None else src,
                                                             w if w is not None else src, amax, M, C, mode, _BM, _BC)


def _cast_into(src, M: int, C: int, mode: int, amax: torch.Tensor, out, out_t, scale_inv, rstd=None, w=None):
    """Write the E4M3 copy of the MODE tensor scaled from `amax` into out [M, C] and / or out_t [C, M]."""
    _cast_kernel[(triton.cdiv(M, _BM), triton.cdiv(C, _BC))](
        src, rstd if rstd is not None else src, w if w is not None else src, amax,
        out if out is not None else scale_inv, out_t if out_t is not None else scale_inv, scale_inv, M, C, mode,
        out is not None, out_t is not None, _BM, _BC)


def _cast(src, M: int, C: int, mode: int, amax: torch.Tensor, rstd=None, w=None, row=False, col=False):
    """E4M3 copy of the MODE tensor scaled from `amax`: rowwise [M, C] (row) and/or columnwise [C, M] (col)."""
    out = torch.empty(M, C, device=src.device, dtype=torch.float8_e4m3fn) if row else None
    out_t = torch.empty(C, M, device=src.device, dtype=torch.float8_e4m3fn) if col else None
    scale_inv = torch.empty(1, device=src.device, dtype=torch.float32)
    _cast_into(src, M, C, mode, amax, out, out_t, scale_inv, rstd, w)
    return storage(out, scale_inv, data_t=out_t)


@torch.no_grad()
def refresh_shards(weights: list):
    """E4M3 compute shards (both layouts) of FP8 ShardedWeights from their FP32 master shards, after an
    optimizer step. Per-tensor current scaling of the full weight: max |shard| is reduced over each weight group
    (one all-reduce per group, all weights at once), so every GPU quantizes its rows with the same scale and the
    gathered weight is exactly TE's current-scaling quantization of the full FP32 weight."""
    amax = torch.stack(torch._foreach_norm([w.shard for w in weights], ord=float("inf")))
    groups: dict = {}
    for i, w in enumerate(weights):
        if w.r > 1:
            groups.setdefault(w.group, []).append(i)
    for group, idx in groups.items():
        sub = amax[idx]
        dist.all_reduce(sub, op=dist.ReduceOp.MAX, group=group)
        amax[idx] = sub
    for i, w in enumerate(weights):
        _cast_into(w.shard, w.local_rows, w.cols, 0, amax[i:], w.stored["row"], w.stored["t"], w.scale_inv)


def _add_rms_norm_amax(x, delta, weight, eps: float, amax: torch.Tensor):
    """h = x + delta [M, N] (BF16, the residual stream), rstd of h, and amax(rms_norm(h) * weight) into amax."""
    N = x.shape[-1]
    x2 = x.contiguous().view(-1, N)
    d2 = delta.contiguous().view(-1, N) if delta is not None else x2
    M = x2.shape[0]
    h = torch.empty_like(x2) if delta is not None else x2
    rstd = torch.empty(M, device=x.device, dtype=torch.float32)
    _add_rms_norm_amax_kernel[(triton.cdiv(M, _NORM_ROWS),)](x2, d2, weight, h, rstd, amax, M, eps, N,
                                                              triton.next_power_of_2(N), _NORM_ROWS, delta is not None,
                                                              num_warps=8)
    return h, rstd


def _swiglu_grad_fp8(gu, da, a_amax: torch.Tensor):
    """From the saved gate_up [M, 2F] and da [M, F]: d(gate_up) in E5M2 (both layouts) and a^T in E4M3."""
    M, F = da.shape
    amax = torch.cat([a_amax, a_amax.new_zeros(1)])          # [a (forward), d(gate_up)]
    grid = (triton.cdiv(M, _BM), triton.cdiv(F, _BC))
    _swiglu_bwd_amax_kernel[grid](gu, da, amax[1:], M, F, _BM, _BC)
    dh = torch.empty(M, 2 * F, device=gu.device, dtype=torch.float8_e5m2)
    dh_t = torch.empty(2 * F, M, device=gu.device, dtype=torch.float8_e5m2)
    a_t = torch.empty(F, M, device=gu.device, dtype=torch.float8_e4m3fn)
    scale_inv = torch.empty(2, device=gu.device, dtype=torch.float32)
    _swiglu_bwd_cast_kernel[grid](gu, da, amax, dh, dh_t, a_t, scale_inv, M, F, _BM, _BC)
    return storage(dh, scale_inv[1:], tex.DType.kFloat8E5M2, dh_t), storage(None, scale_inv[:1], data_t=a_t)


# --------------------------------------------------------------------------------------- consumer ops (§3.2)
def _flat(t: torch.Tensor) -> torch.Tensor:
    return t.reshape(-1, t.shape[-1])


class _Linear(torch.autograd.Function):
    """y = x @ W^T (attention output projection); amax(x) is kept for the transposed copy wgrad reads."""

    @staticmethod
    def forward(ctx, x, rt, w, *params):
        x2 = _flat(x)
        amax = torch.zeros(1, device=x.device, dtype=torch.float32)
        _amax(x2, *x2.shape, 0, amax)
        xq = _cast(x2, *x2.shape, 0, amax, row=True)
        weight = rt.materialize(w)
        y = _fprop(xq, weight, x.dtype)
        rt.done_forward(w)
        ctx.save_for_backward(x, amax)
        ctx.rt, ctx.w = rt, w
        return y.view(*x.shape[:-1], -1)

    @staticmethod
    def backward(ctx, dy):
        x, amax = ctx.saved_tensors
        rt, w = ctx.rt, ctx.w
        gq = _GRAD(_flat(dy))
        weight = rt.materialize(w)
        dx = _dgrad(gq, weight, dy.dtype)
        rt.done_backward(w)
        x2 = _flat(x)
        w.reduce_grad(_wgrad(gq, _cast(x2, *x2.shape, 0, amax, col=True), rt.reduce_dtype))
        return (dx.view(x.shape), None, None) + (None,) * len(w.params())


def linear(x: torch.Tensor, rt, w) -> torch.Tensor:
    return _Linear.apply(x, rt, w, *w.params())


def _norm_grad(h, g, eps, dy, dres):
    return fused.rms_norm_grad(h, g, eps, dy, None if dres is None else _flat(dres))


class _AddNormLinear(torch.autograd.Function):
    """(h, z) = (x + delta, rms_norm(x + delta) * g @ W^T); saves h, rstd and amax(y)."""

    @staticmethod
    def forward(ctx, x, delta, g, eps: float, rt, w, *params):
        amax = torch.zeros(1, device=x.device, dtype=torch.float32)
        h, rstd = _add_rms_norm_amax(x, delta, g, eps, amax)
        yq = _cast(h, *h.shape, 1, amax, rstd, g, row=True)
        weight = rt.materialize(w)
        z = _fprop(yq, weight, x.dtype)
        rt.done_forward(w)
        ctx.save_for_backward(h, g, rstd, amax)
        ctx.eps, ctx.rt, ctx.w, ctx.has_delta = eps, rt, w, delta is not None
        return h.view(x.shape), z.view(*x.shape[:-1], -1)

    @staticmethod
    def backward(ctx, dres, dz):
        h, g, rstd, amax = ctx.saved_tensors
        rt, w = ctx.rt, ctx.w
        gq = _GRAD(_flat(dz))
        weight = rt.materialize(w)
        dy = _dgrad(gq, weight, dz.dtype)
        rt.done_backward(w)
        dh, dg = _norm_grad(h, g, ctx.eps, dy, dres)
        w.reduce_grad(_wgrad(gq, _cast(h, *h.shape, 1, amax, rstd, g, col=True), rt.reduce_dtype))
        dh = dh.view(dz.shape[:-1] + h.shape[-1:])
        return (dh, dh if ctx.has_delta else None, dg.to(g.dtype), None, None, None) + (None,) * len(w.params())


def add_norm_linear(x: torch.Tensor, delta: torch.Tensor | None, norm, rt, w):
    return _AddNormLinear.apply(x, delta, norm.weight, norm.eps, rt, w, *w.params())


class _MLP(torch.autograd.Function):
    """(h, swiglu(rms_norm(h) * g @ W13^T) @ W2^T) with h = x + delta; saves h, rstd, gate_up and amax(y), amax(a)."""

    @staticmethod
    def forward(ctx, x, delta, g, eps: float, rt, w13, w2, *params):
        amax = torch.zeros(2, device=x.device, dtype=torch.float32)    # [y, a]
        h, rstd = _add_rms_norm_amax(x, delta, g, eps, amax[:1])
        yq = _cast(h, *h.shape, 1, amax[:1], rstd, g, row=True)
        weight = rt.materialize(w13)
        gu = _fprop(yq, weight, x.dtype)
        rt.done_forward(w13)
        M, F = gu.shape[0], gu.shape[1] // 2
        _amax(gu, M, F, 2, amax[1:])
        aq = _cast(gu, M, F, 2, amax[1:], row=True)
        weight = rt.materialize(w2)
        out = _fprop(aq, weight, x.dtype)
        rt.done_forward(w2)
        ctx.save_for_backward(h, g, rstd, gu, amax)
        ctx.eps, ctx.rt, ctx.w13, ctx.w2, ctx.has_delta = eps, rt, w13, w2, delta is not None
        return h.view(x.shape), out.view(x.shape)

    @staticmethod
    def backward(ctx, dres, dout):
        h, g, rstd, gu, amax = ctx.saved_tensors
        rt, w13, w2 = ctx.rt, ctx.w13, ctx.w2
        gq = _GRAD(_flat(dout))
        weight = rt.materialize(w2)
        da = _dgrad(gq, weight, dout.dtype)
        rt.done_backward(w2)
        dgu, a_t = _swiglu_grad_fp8(gu, da, amax[1:])
        w2.reduce_grad(_wgrad(gq, a_t, rt.reduce_dtype))
        weight = rt.materialize(w13)
        dy = _dgrad(dgu, weight, dout.dtype)
        rt.done_backward(w13)
        dh, dg = _norm_grad(h, g, ctx.eps, dy, dres)
        w13.reduce_grad(_wgrad(dgu, _cast(h, *h.shape, 1, amax[:1], rstd, g, col=True), rt.reduce_dtype))
        dh = dh.view(dout.shape)
        return (dh, dh if ctx.has_delta else None, dg.to(g.dtype), None, None, None, None) + \
            (None,) * (len(w13.params()) + len(w2.params()))


def mlp(x: torch.Tensor, delta: torch.Tensor | None, norm, rt, w13, w2):
    return _MLP.apply(x, delta, norm.weight, norm.eps, rt, w13, w2, *w13.params(), *w2.params())
