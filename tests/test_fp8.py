"""FP8 block linears (parallel.fp8: Transformer Engine GEMMs, current scaling, E4M3 forward / E5M2 gradients,
quantization fused into the norm / SwiGLU kernels)."""
import pytest
import torch

pytest.importorskip("transformer_engine")
import transformer_engine_torch as tex  # noqa: E402
from test_gtp_parity import data_dir, run  # noqa: E402,F401  (8-GPU harness and its synthetic data fixture)
from transformer_engine.pytorch.tensor.float8_tensor import Float8CurrentScalingQuantizer  # noqa: E402

from xtrainer.dist import fp8, ops  # noqa: E402

DEV = torch.device("cuda")


def _assert_matches_te(data, scale_inv, ref: torch.Tensor, e5m2=False, max_mismatch=0.0):
    """Same scale as TE's current-scaling quantizer applied to the fp32 reference, and the same bytes up to
    `max_mismatch` of the elements (where the reference itself is an ulp off the kernel's fp32 value, e.g.
    torch's sigmoid vs Triton's)."""
    q = Float8CurrentScalingQuantizer(tex.DType.kFloat8E5M2 if e5m2 else tex.DType.kFloat8E4M3, DEV,
                                      rowwise=True, columnwise=False)(ref)
    torch.testing.assert_close(scale_inv, q._scale_inv, rtol=1e-6, atol=0)
    differ = (data.view(torch.uint8) != q._data).float().mean().item()
    assert differ <= max_mismatch, f"{differ:.2e} of the FP8 bytes differ from TE's quantization"


def test_norm_quantization_matches_te():
    """add + RMSNorm with amax, then the E4M3 GEMM input written rowwise (forward) and transposed (wgrad):
    exactly TE's current-scaling quantization of rms_norm(h) * w."""
    M, N = 300, 256
    g = torch.Generator(device=DEV).manual_seed(0)
    x, d = (torch.randn(M, N, device=DEV, generator=g).bfloat16() for _ in range(2))
    w = (1 + 0.1 * torch.randn(N, device=DEV, generator=g)).bfloat16()
    amax = torch.zeros(1, device=DEV)
    h, rstd = fp8._add_rms_norm_amax(x, d, w, 1e-6, amax)
    torch.testing.assert_close(h, x + d, rtol=0, atol=0)
    torch.testing.assert_close(rstd, torch.rsqrt(h.float().pow(2).mean(-1) + 1e-6), rtol=1e-6, atol=0)
    y = h.float() * rstd[:, None] * w.float()
    assert amax.item() == y.abs().max().item()
    row = fp8._cast(h, M, N, 1, amax, rstd, w, row=True)
    col = fp8._cast(h, M, N, 1, amax, rstd, w, col=True)
    _assert_matches_te(row._data, row._scale_inv, y)
    assert torch.equal(col._transpose, row._data.t()) and torch.equal(col._scale_inv, row._scale_inv)


def test_swiglu_quantization_matches_te():
    """SwiGLU forward (E4M3 a) and backward (E5M2 d(gate_up) in both layouts, a^T with the forward's scale)."""
    M, F = 200, 384
    g = torch.Generator(device=DEV).manual_seed(1)
    gu = (2 * torch.randn(M, 2 * F, device=DEV, generator=g)).bfloat16()
    da = (1e-3 * torch.randn(M, F, device=DEV, generator=g)).bfloat16()
    gate, up = gu.float().chunk(2, -1)
    sig = torch.sigmoid(gate)
    a = gate * sig * up
    dgu = torch.cat([da.float() * up * sig * (1 + gate * (1 - sig)), da.float() * gate * sig], -1)

    amax = torch.zeros(1, device=DEV)
    fp8._amax(gu, M, F, 2, amax)
    torch.testing.assert_close(amax, a.abs().max().reshape(1), rtol=1e-6, atol=0)
    aq = fp8._cast(gu, M, F, 2, amax, row=True)
    _assert_matches_te(aq._data, aq._scale_inv, a, max_mismatch=1e-3)

    dq, a_t = fp8._swiglu_grad_fp8(gu, da, amax)
    _assert_matches_te(dq._data, dq._scale_inv, dgu, e5m2=True, max_mismatch=1e-3)
    assert torch.equal(dq._transpose, dq._data.t())
    assert torch.equal(a_t._transpose, aq._data.t()) and torch.equal(a_t._scale_inv, aq._scale_inv)


class _Weight:
    """Single-GPU stand-in for a ShardedWeight: the full weight, and the gradient handed to reduce_grad."""

    def __init__(self, t: torch.Tensor):
        self.t, self.grad, self.p = t, None, torch.zeros(1, device=DEV, requires_grad=True)

    def params(self):
        return (self.p,)

    def reduce_grad(self, g):
        self.grad = g.float()


class _Runtime:
    """Single-GPU stand-in for the GTP runtime: materialize returns the full weight, under FP8 as the runtime
    does: E4M3 with its per-tensor scale, W in the forward phase and W^T in the backward."""
    reduce_dtype = torch.float32

    def __init__(self, use_fp8: bool):
        self.fp8 = fp8 if use_fp8 else None
        self.phase = "fwd"

    def materialize(self, w):
        if self.fp8 is None:
            return w.t
        amax = w.t.float().abs().max().reshape(1)
        return fp8._cast(w.t, *w.t.shape, 0, amax, row=self.phase == "fwd", col=self.phase == "bwd")

    def done_forward(self, w):
        pass

    def done_backward(self, w):
        pass


class _Norm:
    def __init__(self, n: int):
        self.weight = (1 + 0.1 * torch.randn(n, device=DEV)).bfloat16().requires_grad_()
        self.eps = 1e-6


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


@pytest.mark.parametrize("op", ["linear", "add_norm_linear", "mlp"])
def test_fp8_ops_track_bf16(op):
    """Output, input / norm gradients and weight gradients of each FP8 op agree with the BF16 op to FP8
    precision: ~4% relative after an E4M3 GEMM, ~6% after an E5M2 gradient, ~9% after the MLP's two chained
    GEMMs (independent rounding errors add in quadrature). A wrong layout or scale gives O(1) errors."""
    torch.manual_seed(0)
    B, S, N, F = 2, 128, 256, 512
    x, delta, dres = (torch.randn(B, S, N, device=DEV).bfloat16() for _ in range(3))
    w13 = (0.05 * torch.randn(2 * F, N, device=DEV)).bfloat16()
    w2 = (0.05 * torch.randn(N, F, device=DEV)).bfloat16()
    norm = _Norm(N)
    dz = torch.randn(B, S, 2 * F, device=DEV).bfloat16()

    def grads(use_fp8: bool):
        rt = _Runtime(use_fp8)
        xs, ds = x.clone().requires_grad_(), delta.clone().requires_grad_()
        norm.weight.grad = None
        if op == "linear":
            ws = [_Weight(w13)]                                      # [2F, N]: o = x @ W^T
            outs, douts = (ops.linear(xs, rt, ws[0]),), (dz,)
        elif op == "add_norm_linear":
            ws = [_Weight(w13)]
            outs, douts = ops.add_norm_linear(xs, ds, norm, rt, ws[0]), (dres, dz)
        else:
            ws = [_Weight(w13), _Weight(w2)]
            outs, douts = ops.mlp(xs, ds, norm, rt, *ws), (dres, dres.flip(0))
        rt.phase = "bwd"
        torch.autograd.backward(outs, douts)
        res = {"out": outs[-1].detach(), "dx": xs.grad}
        if op != "linear":
            res.update(ddelta=ds.grad, dnorm=norm.weight.grad)
        return res | {f"dw{i}": w.grad for i, w in enumerate(ws)}

    got, ref = grads(True), grads(False)
    tol = 0.12 if op == "mlp" else 0.08
    for k in ref:
        assert got[k].shape == ref[k].shape, k
        assert _rel(got[k], ref[k]) < tol, (k, _rel(got[k], ref[k]))


@pytest.mark.skipif(torch.cuda.device_count() < 8, reason="needs 8 GPUs")
@pytest.mark.parametrize("gather", ["nccl", "copy_engine"])
def test_fp8_weight_shards(data_dir, gather):
    """E4M3 weight shards gathered as W and as W^T equal TE's current-scaling quantization of the full FP32
    weight, byte for byte, after initialization and after an optimizer step (tests/dist/fp8_weights_run.py)."""
    res = run(f"fp8_weights_{gather}", 8, ["--model.preset=tiny", "--parallel.dense_r=8", "--parallel.fp8=true",
                                            f"--parallel.gather_impl={gather}"], data_dir, script="fp8_weights_run.py")
    assert res["checked"] == 2 * 2 * 4 * 2        # 2 checks x 2 layouts x 4 linears x 2 layers


@pytest.mark.skipif(torch.cuda.device_count() < 8, reason="needs 8 GPUs")
def test_fp8_gtp_training_tracks_bf16(data_dir):
    """GTP8 with FP8 block linears trains like the same run in BF16 (losses within 1%), and differs from it
    (the FP8 path is active)."""
    args = ["--model.preset=tiny", "--parallel.dense_r=8", "--parallel.compute_dtype=bf16",
            "--parallel.grad_reduce_dtype=bf16", "--train.steps=8"]
    ref = run("fp8_ref_bf16", 8, args, data_dir)
    got = run("fp8_gtp8", 8, args + ["--parallel.fp8=true"], data_dir)
    lr, lg = torch.tensor(ref["losses"]), torch.tensor(got["losses"])
    assert not torch.equal(lr, lg)
    torch.testing.assert_close(lg, lr, rtol=0.01, atol=0.01)
