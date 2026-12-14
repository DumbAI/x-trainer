"""Once-per-step gradient synchronization and global-norm clipping.

After backward, every sharded weight's `.grad` holds its shard summed over its *weight group* (the
per-GEMM reduce-scatters). What remains (paper §2.1, §4.5.1):
  * replicas of the same shard all-reduce across their replica group (r < c, i.e. HSDP-like / DDP),
  * replicated small parameters (norms, router) all-reduce across the whole world.
"""
from __future__ import annotations

from collections import defaultdict

import torch
import torch.distributed as dist

from xtrainer.dist.mesh import Mesh


def _sync_group(p) -> object:
    w = getattr(p, "_gtp", None)
    return w.replica_group if w is not None else "world"


@torch.no_grad()
def sync_grads(params: list[torch.nn.Parameter], mesh: Mesh, bucket_mb: int = 256):
    by_group = defaultdict(list)
    for p in params:
        if p.grad is None:  # every rank must join every collective
            p.grad = torch.zeros_like(p)
        g = _sync_group(p)
        g = mesh.world_group if g == "world" else g
        if g is not None and g.size() > 1:
            by_group[g].append(p)
    for group, ps in by_group.items():
        bucket, nbytes = [], 0
        for p in ps:
            bucket.append(p)
            nbytes += p.grad.numel() * p.grad.element_size()
            if nbytes >= bucket_mb * 2**20:
                _all_reduce(bucket, group)
                bucket, nbytes = [], 0
        if bucket:
            _all_reduce(bucket, group)


def _all_reduce(ps, group):
    flat = torch.cat([p.grad.reshape(-1) for p in ps])
    dist.all_reduce(flat, group=group)
    i = 0
    for p in ps:
        n = p.grad.numel()
        p.grad.copy_(flat[i: i + n].view_as(p.grad))
        i += n


_CONST: dict = {}


def _device_tensor(values: tuple, device) -> torch.Tensor:
    """Cached fp32 device copy of host constants (a fresh pageable H2D copy every step blocks the host)."""
    if (values, device) not in _CONST:
        _CONST[(values, device)] = torch.tensor(values, device=device, dtype=torch.float32)
    return _CONST[(values, device)]


@torch.no_grad()
def clip_grad_norm_(params: list[torch.nn.Parameter], max_norm: float, mesh: Mesh) -> torch.Tensor:
    """Global L2 norm counting every logical element once: shards held by k replicas are down-weighted by
    1/k, padding rows carry zero gradient (paper §4.5.1)."""
    grads = [p.grad for p in params if p.grad is not None]
    dup = [getattr(p, "_gtp").replica_size if hasattr(p, "_gtp") else mesh.world
           for p in params if p.grad is not None]
    norms = torch.stack(torch._foreach_norm(grads)).float()
    sq = (norms.pow(2) / _device_tensor(tuple(dup), norms.device)).sum()
    if mesh.world > 1:
        dist.all_reduce(sq)
    total = sq.sqrt()
    if max_norm > 0:
        coef = torch.clamp(max_norm / (total + 1e-6), max=1.0)
        torch._foreach_mul_(grads, coef)
    return total
