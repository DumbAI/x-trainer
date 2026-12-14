"""Single-GPU checks of the MoE exchange: the Triton gather-sum vs its PyTorch reference, and the EP=1
dispatch/combine path vs a per-token dense reference, values and gradients."""
import pytest
import torch

from xtrainer.dist import moe_comm
from xtrainer.dist import moe_kernels as K

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.mark.parametrize("h", [64, 2048, 1000])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gather_sum_matches_reference(h, dtype):
    torch.manual_seed(0)
    n, m, M = 513, 8, 1100
    src = torch.randn(M, h, device="cuda", dtype=dtype)
    slots = torch.full((n * m,), -1, device="cuda", dtype=torch.long)
    slots[torch.randperm(n * m, device="cuda")[:M]] = torch.arange(M, device="cuda")
    slots = slots.view(n, m)
    tol = dict(rtol=1e-5, atol=1e-5) if dtype == torch.float32 else dict(rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(K.gather_sum(src, slots), K.gather_sum_ref(src, slots), **tol)


def test_dispatch_combine_ep1():
    torch.manual_seed(0)
    T, h, E, k = 300, 64, 16, 4
    x = torch.randn(T, h, device="cuda", requires_grad=True)
    logits = torch.randn(T, E, device="cuda", requires_grad=True)
    w_exp = torch.randn(E, h, h, device="cuda", requires_grad=True)
    topv, topi = logits.softmax(-1).topk(k, -1)
    r = moe_comm.plan(topi, E, 1, None)
    x_recv, w_copy = moe_comm.dispatch(x, topv, r, E)
    xe = x_recv[r.copy_pair]
    ends = r.offs.tolist()
    y = torch.cat([xe[a:b] @ w_exp[e] for e, (a, b) in enumerate(zip([0] + ends[:-1], ends))])
    out = moe_comm.combine(y * w_copy[:, None], r)
    g = torch.randn_like(out)
    grads = torch.autograd.grad((out * g).sum(), [x, logits, w_exp])

    xr, lr_, wr = (t.detach().clone().requires_grad_() for t in (x, logits, w_exp))
    tv, ti = lr_.softmax(-1).topk(k, -1)
    ref = torch.stack([(xr[t] @ wr[ti[t]] * tv[t][:, None]).sum(0) for t in range(T)])
    ref_grads = torch.autograd.grad((ref * g).sum(), [xr, lr_, wr])
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
    for a, b in zip(grads, ref_grads):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)
