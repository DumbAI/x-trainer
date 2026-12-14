"""AdamW over stored shards with a configurable moment dtype.

AdamW is element-wise, so it runs directly on each GPU's stored shard (paper §4.5.1). Keeping the two moments
in bf16 cuts optimizer state from 8 to 4 bytes/param, which is what lets the full Qwen3-30B-A3B fit on 8x80 GB
(fp32 master 4 + bf16 compute shard 2 + fp32 grad 4 + moments 4 = 14 B/param). The update math runs in fp32
inside one compiled kernel per tensor; only the stored moments are rounded.
"""
from __future__ import annotations

import torch

from xtrainer.config import OptimConfig


def _adamw_update(p, g, m, v, h):
    """h = [lr, weight_decay, beta1, beta2, eps, bias_corr1, bias_corr2] as a device tensor (no recompiles)."""
    lr, wd, b1, b2, eps, bc1, bc2 = h.unbind(0)
    m32 = m.float().lerp(g, 1 - b1)
    v32 = v.float() * b2 + (1 - b2) * g * g
    p.mul_(1 - lr * wd).sub_(lr / bc1 * m32 / ((v32 / bc2).sqrt() + eps))
    m.copy_(m32)
    v.copy_(v32)


_update = torch.compile(_adamw_update, dynamic=True)


class AdamW(torch.optim.Optimizer):
    def __init__(self, groups, cfg: OptimConfig, state_dtype: torch.dtype = torch.bfloat16):
        super().__init__(groups, dict(lr=cfg.lr, weight_decay=cfg.weight_decay))
        self.cfg, self.state_dtype = cfg, state_dtype

    @torch.no_grad()
    def step(self):
        c = self.cfg
        for g in self.param_groups:
            ps = [p for p in g["params"] if p.grad is not None]
            if not ps:
                continue
            for p in ps:
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["exp_avg"] = torch.zeros_like(p, dtype=self.state_dtype)
                    st["exp_avg_sq"] = torch.zeros_like(p, dtype=self.state_dtype)
                st["step"] += 1
            t = self.state[ps[0]]["step"]
            h = torch.tensor([g["lr"], g["weight_decay"], c.beta1, c.beta2, c.eps, 1 - c.beta1 ** t, 1 - c.beta2 ** t],
                             dtype=torch.float32).pin_memory().to(ps[0].device, non_blocking=True)  # pageable: stream sync
            for p in ps:
                st = self.state[p]
                _update(p, p.grad, st["exp_avg"], st["exp_avg_sq"], h)
