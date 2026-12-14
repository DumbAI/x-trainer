"""Hand-derived element-wise backward passes (reference, torch.compile'd and hand-written Triton) vs autograd."""
import pytest
import torch

from xtrainer.model import fused

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

IMPLS = ["eager", "triton"]


def _impl(name, ref, triton_fn):
    return {"eager": ref, "triton": triton_fn}[name]


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_swiglu_with_grad_matches_autograd(impl, dtype):
    torch.manual_seed(0)
    h = (3 * torch.randn(512, 2 * 1100, device="cuda")).to(dtype)     # F not a multiple of the block
    da = torch.randn(512, 1100, device="cuda").to(dtype)
    hr = h.float().requires_grad_()
    ref = fused._swiglu(hr)
    (dh_ref,) = torch.autograd.grad(ref, hr, da.float())
    a, dh = _impl(impl, fused._swiglu_with_grad, fused._swiglu_with_grad_triton)(h, da)
    tol = dict(rtol=1e-5, atol=1e-5) if dtype == torch.float32 else dict(rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(a.float(), ref.detach(), **tol)
    torch.testing.assert_close(dh.float(), dh_ref, **tol)


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("with_res", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rms_norm_with_grad_matches_autograd(impl, with_res, dtype):
    torch.manual_seed(0)
    h = torch.randn(3, 67, 320, device="cuda").to(dtype)              # rows not a multiple of the row block
    w = 1 + 0.1 * torch.randn(320, device="cuda")
    dy = torch.randn_like(h)
    dres = torch.randn_like(h) if with_res else None
    hr, wr = h.float().requires_grad_(), w.clone().requires_grad_()
    y_ref = fused._rms_norm(hr, wr, 1e-6)
    dh_ref, dw_ref = torch.autograd.grad(y_ref, [hr, wr], dy.float())
    if with_res:
        dh_ref = dh_ref + dres.float()
    y, dh, dw = _impl(impl, fused._rms_norm_with_grad, fused._rms_norm_with_grad_triton)(h, w, 1e-6, dy, dres)
    tol = dict(rtol=1e-4, atol=1e-4) if dtype == torch.float32 else dict(rtol=2e-2, atol=3e-2)
    torch.testing.assert_close(y.float(), y_ref.detach(), **tol)
    torch.testing.assert_close(dh.float(), dh_ref, **tol)
    # dweight sums dy * xhat; the eager reference rounds xhat to the compute dtype (eager numerics), the Triton
    # kernel keeps it in fp32 (compiled-forward numerics)
    hf = h.double()
    xhat = hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6)
    if impl == "eager":
        xhat = xhat.to(dtype).double()
    torch.testing.assert_close(dw.double(), (dy.double() * xhat).reshape(-1, 320).sum(0), rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_triton_backward_kernels_match_reference(dtype):
    """Outputs agree with the reference functions bit for bit almost everywhere (swiglu), or to rounding
    (rms norm: the reference rounds xhat like eager PyTorch)."""
    torch.manual_seed(1)
    h = torch.randn(2048, 2 * 768, device="cuda").to(dtype)
    da = torch.randn(2048, 768, device="cuda").to(dtype)
    hn, w = torch.randn(2048, 512, device="cuda").to(dtype), 1 + 0.1 * torch.randn(512, device="cuda")
    dy = torch.randn(2048, 512, device="cuda").to(dtype)
    pairs = list(zip(fused._swiglu_with_grad(h, da), fused._swiglu_with_grad_triton(h, da)))
    pairs += list(zip(fused._rms_norm_with_grad(hn, w, 1e-6, dy, dy), fused._rms_norm_with_grad_triton(hn, w, 1e-6, dy, dy)))
    for i, (x, y) in enumerate(pairs):
        if dtype == torch.bfloat16 and i < 2:          # swiglu outputs: identical except rare 1-ulp ties
            assert (x != y).float().mean() < 1e-2, i
        elif dtype == torch.bfloat16:                   # norm: the eager reference also rounds xhat, so its
            if i < 4:                                   # dweight differs by design (checked exactly above)
                torch.testing.assert_close(x.float(), y.float(), rtol=2e-2, atol=0.1)
        else:                                           # fp32: FMA-level differences only
            torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-4)


def test_triton_recompute_matches_forward():
    """The backward kernels recompute exactly what the forward produced (the weight gradient reads it)."""
    torch.manual_seed(2)
    x, d = (torch.randn(4096, 1024, device="cuda", dtype=torch.bfloat16) for _ in range(2))
    w = 1 + 0.1 * torch.randn(1024, device="cuda")
    h, y = fused._add_rms_norm_triton(x, d, w, 1e-6)
    assert torch.equal(h, x + d)
    assert torch.equal(y, fused._rms_norm_with_grad_triton(h, w, 1e-6, d, None)[0])
    hh = 3 * torch.randn(4096, 2 * 768, device="cuda", dtype=torch.bfloat16)
    a = torch.compile(fused._swiglu, dynamic=False)(hh)
    assert (a != fused._swiglu_with_grad_triton(hh, torch.zeros_like(a))[0]).float().mean() < 1e-2


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("with_delta", [False, True])
def test_add_rms_norm_autograd(dtype, with_delta):
    """_AddRMSNorm (Triton forward + backward) vs autograd through the eager reference."""
    torch.manual_seed(3)
    x = torch.randn(2, 100, 384, device="cuda").to(dtype)
    d = torch.randn_like(x) if with_delta else None
    w = 1 + 0.1 * torch.randn(384, device="cuda")
    gh, gy = torch.randn_like(x), torch.randn_like(x)
    ins = [t.clone().requires_grad_() for t in ([x, d, w] if with_delta else [x, w])]
    xr, dr, wr = (ins[0], ins[1], ins[2]) if with_delta else (ins[0], None, ins[1])
    h_ref, y_ref = fused._add_rms_norm(xr, dr, wr, 1e-6) if with_delta else (xr, fused._rms_norm(xr, wr, 1e-6))
    ref = torch.autograd.grad([h_ref, y_ref] if with_delta else [y_ref], ins,
                              [gh, gy] if with_delta else [gy], allow_unused=True)
    ins2 = [t.clone().requires_grad_() for t in ([x, d, w] if with_delta else [x, w])]
    h, y = fused._AddRMSNorm.apply(ins2[0], ins2[1] if with_delta else None, ins2[-1], 1e-6)
    got = torch.autograd.grad([h, y] if with_delta else [y], ins2, [gh, gy] if with_delta else [gy])
    tol = dict(rtol=1e-4, atol=1e-4) if dtype == torch.float32 else dict(rtol=2e-2, atol=0.25)
    torch.testing.assert_close(y.float(), y_ref.float(), **(tol if dtype == torch.float32 else dict(rtol=2e-2, atol=3e-2)))
    for a, b in zip(got, ref):
        torch.testing.assert_close(a.float(), b.float(), **tol)
