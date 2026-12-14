"""Element-wise pieces of the block (norms, RoPE, SwiGLU). The plain functions are the eager reference;
`enable_compile()` swaps in torch.compile'd versions and, for the residual-add + RMSNorm and the SwiGLU / norm
backward passes, hand-written Triton kernels, so each becomes one pass over HBM. GEMMs and communication stay in
the GTP consumer ops, outside these regions."""
from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    y = F.rms_norm(x.float(), (x.shape[-1],), eps=eps).to(x.dtype)
    return y * weight.to(x.dtype)


def _norm_rope(x: torch.Tensor, weight: torch.Tensor, eps: float, cos: torch.Tensor, sin: torch.Tensor):
    """Per-head RMSNorm followed by rotate-half RoPE; x: [B, S, H, D]."""
    x = _rms_norm(x, weight, eps)
    x1, x2 = x.float().chunk(2, dim=-1)
    rot = torch.cat([-x2, x1], dim=-1)
    c, s = cos[None, :, None, :], sin[None, :, None, :]
    return (x.float() * c + rot * s).to(x.dtype)


def _add_rms_norm(x: torch.Tensor, delta: torch.Tensor, weight: torch.Tensor, eps: float):
    """Residual add folded into the next norm: returns (h = x + delta, rms_norm(h)) (eager reference of
    `_AddRMSNorm`, whose backward adds the residual gradient inside the norm's backward kernel)."""
    h = x + delta
    return h, _rms_norm(h, weight, eps)


def _rms_norm_with_grad(h: torch.Tensor, weight: torch.Tensor, eps: float, dy: torch.Tensor,
                        dres: torch.Tensor | None):
    """Backward of y = rms_norm(h) * weight that also recomputes y (for a weight gradient that did not save it).
    dres: gradient reaching h through the residual stream, added in the same pass.
    Returns (y, dh, dweight) with dweight in fp32."""
    hf = h.float()
    rstd = torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + eps)
    xhat = (hf * rstd).to(h.dtype)
    y = xhat * weight.to(h.dtype)
    xf = xhat.float()
    g = dy.float() * weight.float()
    dh = rstd * (g - hf * rstd * (g * hf * rstd).mean(-1, keepdim=True))
    if dres is not None:
        dh = dh + dres.float()
    return y, dh.to(h.dtype), (dy.float() * xf).reshape(-1, h.shape[-1]).sum(0)


def _qkv_norm_rope(qkv: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor, eps: float,
                   cos: torch.Tensor, sin: torch.Tensor, n_heads: int, n_kv: int):
    """Split the fused QKV projection [B, S, n_heads + 2 n_kv, D] into q, k, v with per-head QK-norm + RoPE on
    q and k. One region, so the backward writes dqkv directly (no concatenation of dq, dk, dv)."""
    q, k, v = qkv.split([n_heads, n_kv, n_kv], dim=2)
    return _norm_rope(q, q_weight, eps, cos, sin), _norm_rope(k, k_weight, eps, cos, sin), v


def _swiglu(h: torch.Tensor) -> torch.Tensor:
    gate, up = h.chunk(2, dim=-1)
    return F.silu(gate) * up


def _swiglu_with_grad(h: torch.Tensor, da: torch.Tensor):
    """SwiGLU output a = silu(gate) * up and dh from da = dL/da, in one pass over h."""
    gate, up = h.float().chunk(2, dim=-1)
    sig = torch.sigmoid(gate)
    silu = gate * sig
    g = da.float()
    dgate = g * up * sig * (1 + gate * (1 - sig))
    return (silu * up).to(h.dtype), torch.cat([dgate, g * silu], dim=-1).to(h.dtype)


def _swiglu_scaled(h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """SwiGLU of expert rows scaled by their routing weight (applied before the down projection, which is
    linear, so the combine is a plain sum and the expert outputs need not be saved for the weight gradient)."""
    gate, up = h.float().chunk(2, dim=-1)
    return (F.silu(gate) * up * w[:, None]).to(h.dtype)


def _ce_eager(logits: torch.Tensor, targets: torch.Tensor, scale: torch.Tensor, need_grad: bool):
    """Cross-entropy of one token chunk: (sum of token losses where scale > 0, dlogits = (softmax - onehot) * scale).
    In-place on a single fp32 copy to keep eager memory at one [chunk, vocab] fp32 buffer."""
    lf = logits.float()
    lse = torch.logsumexp(lf, dim=-1)
    loss = ((lse - lf.gather(1, targets[:, None]).squeeze(1)) * (scale > 0)).sum()
    if not need_grad:
        return loss, None
    p = torch.exp_(lf.sub_(lse[:, None]))
    p[torch.arange(len(targets), device=p.device), targets] -= 1.0
    return loss, p.mul_(scale[:, None]).to(logits.dtype)


def _ce_fused(logits: torch.Tensor, targets: torch.Tensor, scale: torch.Tensor):
    """Same math written for torch.compile: one reduction pass + one pointwise pass over the logits."""
    lf = logits.float()
    lse = torch.logsumexp(lf, dim=-1)
    loss = ((lse - lf.gather(1, targets[:, None]).squeeze(1)) * (scale > 0)).sum()
    onehot = torch.arange(lf.shape[1], device=lf.device)[None, :] == targets[:, None]
    g = (torch.exp(lf - lse[:, None]) - onehot.float()) * scale[:, None]
    return loss, g.to(logits.dtype)


def _ce_loss_only(logits: torch.Tensor, targets: torch.Tensor, scale: torch.Tensor):
    lf = logits.float()
    return ((torch.logsumexp(lf, dim=-1) - lf.gather(1, targets[:, None]).squeeze(1)) * (scale > 0)).sum()


# ---------------------------------------------------------------------------- hand-written backward kernels
# torch.compile splits the backward passes in two (the dh concatenation / the dweight column sum get their own
# kernel and re-read the inputs); one pass each saves ~20% of their HBM traffic. Intermediates stay in fp32 and
# only outputs are rounded. The norm is normalized from the stored (rounded) h in the forward kernel too, so the
# backward's recomputed y is bit-identical to the forward's.

@triton.jit
def _swiglu_bwd_kernel(h_ptr, da_ptr, a_ptr, dh_ptr, F_: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = cols < F_
    gate = tl.load(h_ptr + row * 2 * F_ + cols, mask=m).to(tl.float32)
    up = tl.load(h_ptr + row * 2 * F_ + F_ + cols, mask=m).to(tl.float32)
    g = tl.load(da_ptr + row * F_ + cols, mask=m).to(tl.float32)
    sig = tl.sigmoid(gate)
    silu = gate * sig
    tl.store(a_ptr + row * F_ + cols, (silu * up).to(a_ptr.dtype.element_ty), mask=m)
    tl.store(dh_ptr + row * 2 * F_ + cols, (g * up * sig * (1 + gate * (1 - sig))).to(dh_ptr.dtype.element_ty), mask=m)
    tl.store(dh_ptr + row * 2 * F_ + F_ + cols, (g * silu).to(dh_ptr.dtype.element_ty), mask=m)


def _swiglu_with_grad_triton(h: torch.Tensor, da: torch.Tensor):
    F_ = da.shape[-1]
    h2, da2 = h.reshape(-1, 2 * F_), da.reshape(-1, F_)
    assert h2.is_contiguous() and da2.is_contiguous()
    a, dh = torch.empty_like(da2, dtype=h.dtype), torch.empty_like(h2)
    BLOCK = 1024
    if h2.shape[0]:
        _swiglu_bwd_kernel[(h2.shape[0], triton.cdiv(F_, BLOCK))](h2, da2, a, dh, F_, BLOCK, num_warps=4)
    return a.view(da.shape), dh.view(h.shape)


@triton.jit
def _rms_norm_bwd_kernel(h_ptr, w_ptr, dy_ptr, dres_ptr, y_ptr, dh_ptr, dw_ptr, M, eps, N: tl.constexpr,
                         BLOCK_N: tl.constexpr, ROWS: tl.constexpr, HAS_RES: tl.constexpr, WRITE_Y: tl.constexpr):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    m = cols < N
    w = tl.load(w_ptr + cols, mask=m, other=0.0).to(tl.float32)
    dw = tl.zeros([BLOCK_N], dtype=tl.float32)
    for i in range(ROWS):
        row = pid * ROWS + i
        if row < M:
            off = row.to(tl.int64) * N + cols
            hf = tl.load(h_ptr + off, mask=m, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + off, mask=m, other=0.0).to(tl.float32)
            rstd = 1.0 / tl.sqrt(tl.sum(hf * hf, axis=0) / N + eps)
            xhat = hf * rstd
            if WRITE_Y:                                             # bit-identical to the forward kernel's y
                tl.store(y_ptr + off, (xhat * w).to(y_ptr.dtype.element_ty), mask=m)
            g = dy * w
            dh = rstd * (g - hf * rstd * (tl.sum(g * hf * rstd, axis=0) / N))
            if HAS_RES:
                dh += tl.load(dres_ptr + off, mask=m, other=0.0).to(tl.float32)
            tl.store(dh_ptr + off, dh.to(dh_ptr.dtype.element_ty), mask=m)
            dw += dy * xhat
    tl.store(dw_ptr + pid * N + cols, dw, mask=m)


_ROWS = 16


@triton.jit
def _add_rms_norm_fwd_kernel(x_ptr, d_ptr, w_ptr, h_ptr, y_ptr, M, eps, N: tl.constexpr, BLOCK_N: tl.constexpr,
                             ROWS: tl.constexpr, HAS_DELTA: tl.constexpr):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    m = cols < N
    w = tl.load(w_ptr + cols, mask=m, other=0.0).to(tl.float32)
    for i in range(ROWS):
        row = pid * ROWS + i
        if row < M:
            off = row.to(tl.int64) * N + cols
            h = tl.load(x_ptr + off, mask=m, other=0.0)
            if HAS_DELTA:
                h = (h.to(tl.float32) + tl.load(d_ptr + off, mask=m, other=0.0).to(tl.float32)).to(h_ptr.dtype.element_ty)
                tl.store(h_ptr + off, h, mask=m)
            hf = h.to(tl.float32)                       # normalize the stored (rounded) h: backward recomputes it
            rstd = 1.0 / tl.sqrt(tl.sum(hf * hf, axis=0) / N + eps)
            tl.store(y_ptr + off, (hf * rstd * w).to(y_ptr.dtype.element_ty), mask=m)


def _add_rms_norm_triton(x: torch.Tensor, delta: torch.Tensor | None, weight: torch.Tensor, eps: float):
    N = x.shape[-1]
    x2 = x.contiguous().view(-1, N)
    d2 = delta.contiguous().view(-1, N) if delta is not None else x2
    M = x2.shape[0]
    h = torch.empty_like(x2) if delta is not None else x2
    y = torch.empty_like(x2)
    _add_rms_norm_fwd_kernel[(triton.cdiv(M, _ROWS),)](x2, d2, weight, h, y, M, eps, N, triton.next_power_of_2(N),
                                                        _ROWS, delta is not None, num_warps=8)
    return h.view(x.shape), y.view(x.shape)


def _rms_norm_bwd(h: torch.Tensor, weight: torch.Tensor, eps: float, dy: torch.Tensor, dres: torch.Tensor | None,
                  write_y: bool):
    N = h.shape[-1]
    h2, dy2 = h.contiguous().view(-1, N), dy.contiguous().view(-1, N)
    dres2 = dres.contiguous().view(-1, N) if dres is not None else dy2
    M = h2.shape[0]
    grid = triton.cdiv(M, _ROWS)
    y = torch.empty_like(h2) if write_y else h2
    dh = torch.empty_like(h2)
    partial = torch.empty(grid, N, device=h.device, dtype=torch.float32)
    _rms_norm_bwd_kernel[(grid,)](h2, weight, dy2, dres2, y, dh, partial, M, eps, N, triton.next_power_of_2(N),
                                  _ROWS, dres is not None, write_y, num_warps=8)
    return (y.view(h.shape) if write_y else None), dh.view(h.shape), partial.sum(0)


def _rms_norm_with_grad_triton(h: torch.Tensor, weight: torch.Tensor, eps: float, dy: torch.Tensor,
                               dres: torch.Tensor | None):
    return _rms_norm_bwd(h, weight, eps, dy, dres, write_y=True)


def rms_norm_grad(h: torch.Tensor, weight: torch.Tensor, eps: float, dy: torch.Tensor, dres: torch.Tensor | None):
    """(dh, dweight in fp32) of y = rms_norm(h) * weight, dres added to dh; Triton, y not recomputed (FP8 ops)."""
    _, dh, dw = _rms_norm_bwd(h, weight, eps, dy, dres, write_y=False)
    return dh, dw


class _AddRMSNorm(torch.autograd.Function):
    """(h, y) = (x + delta, rms_norm(x + delta) * w) with the Triton kernels; saves only h."""

    @staticmethod
    def forward(ctx, x, delta, weight, eps: float):
        h, y = _add_rms_norm_triton(x, delta, weight, eps)
        ctx.save_for_backward(h, weight)
        ctx.eps, ctx.has_delta = eps, delta is not None
        return h, y

    @staticmethod
    def backward(ctx, dres, dy):
        h, weight = ctx.saved_tensors
        _, dh, dw = _rms_norm_bwd(h, weight, ctx.eps, dy, dres, write_y=False)
        return dh, (dh if ctx.has_delta else None), dw.to(weight.dtype), None


rms_norm_with_grad = _rms_norm_with_grad
qkv_norm_rope = _qkv_norm_rope
_triton_norm = False          # model-level norms (with the residual add) through the Triton kernels
swiglu = _swiglu
swiglu_with_grad = _swiglu_with_grad
swiglu_scaled = _swiglu_scaled
_compiled_ce = None
_compiled_ce_loss = None


def add_rms_norm(x: torch.Tensor, delta: torch.Tensor | None, weight: torch.Tensor, eps: float):
    """(x + delta, rms_norm(x + delta)); delta None means no pending residual."""
    if _triton_norm:
        return _AddRMSNorm.apply(x, delta, weight, eps)
    if delta is None:
        return x, _rms_norm(x, weight, eps)
    return _add_rms_norm(x, delta, weight, eps)


def cross_entropy_chunk(logits, targets, scale, need_grad: bool):
    if _compiled_ce is None:
        return _ce_eager(logits, targets, scale, need_grad)
    if need_grad:
        return _compiled_ce(logits, targets, scale)
    return _compiled_ce_loss(logits, targets, scale), None


def enable_compile():
    global rms_norm_with_grad, qkv_norm_rope, _triton_norm, swiglu, swiglu_with_grad, swiglu_scaled, _compiled_ce, \
        _compiled_ce_loss
    swiglu_with_grad = _swiglu_with_grad_triton
    qkv_norm_rope = torch.compile(_qkv_norm_rope, dynamic=False)
    rms_norm_with_grad = _rms_norm_with_grad_triton
    _triton_norm = True
    swiglu_scaled = torch.compile(_swiglu_scaled, dynamic=None)
    swiglu = torch.compile(_swiglu, dynamic=None)  # expert token counts vary step to step
    _compiled_ce = torch.compile(_ce_fused, dynamic=None)
    _compiled_ce_loss = torch.compile(_ce_loss_only, dynamic=None)
