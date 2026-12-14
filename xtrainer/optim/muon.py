"""Muon on GTP-sharded weights (paper §4.5.2) + AdamW for everything that is not a hidden matrix.

Muon orthogonalizes each weight's whole (Nesterov) momentum matrix with Newton–Schulz (NS) iterations, but
under GTP every GPU stores only a row shard. Two placements of the NS work within a weight group:

  * duplicated    — all-gather the momentum shards, every GPU runs NS on every matrix and keeps its rows.
                    Exact unsharded Muon; per-GPU NS work does not shrink with r (Fig. 12a).
  * layer_sharded — each matrix gets an NS *home* GPU chosen greedily to balance NS cost; one packed
                    all-to-all-v ships shards to homes, homes run NS once, a second all-to-all-v returns the
                    update shards (Fig. 12b). Same numbers as duplicated, 1/r of the NS work.

Fused GEMM weights (q|k|v, gate|up) are orthogonalized per original matrix (`ShardedWeight.muon_splits`),
experts per expert. Updates use the Moonlight scaling 0.2*sqrt(max(m, n)) so Muon shares AdamW's lr.
"""
from __future__ import annotations

import math

import torch
import torch.distributed as dist

from xtrainer.config import OptimConfig
from xtrainer.dist.mesh import Mesh


def is_muon_param(p) -> bool:
    w = getattr(p, "_gtp", None)
    return w is not None and w.ckpt_key not in ("embed", "lm_head")


def newton_schulz(G: torch.Tensor, steps: int) -> torch.Tensor:
    """Quintic NS iteration (Jordan et al.) on the last two dims, batched over leading dims, in bf16."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    return X.mT if transposed else X


def _orthogonalize_full(w, full_rows: torch.Tensor, steps: int) -> torch.Tensor:
    """[padded_rows, cols] momentum (logical rows first) -> padded update of the same shape."""
    m = full_rows[: w.rows].reshape(w.shape)            # [rows, cols] or [E_local, rows, cols]
    parts = m.split(w.muon_splits, dim=-2) if w.muon_splits else (m,)
    upd = torch.cat([newton_schulz(x, steps) * (0.2 * math.sqrt(max(x.shape[-2:]))) for x in parts], dim=-2)
    out = torch.zeros_like(full_rows, dtype=torch.bfloat16)
    out[: w.rows] = upd.reshape(w.rows, w.cols)
    return out


def _ns_cost(w) -> float:
    m = w.rows // (w.shape[0] if len(w.shape) == 3 else 1)
    return (w.shape[0] if len(w.shape) == 3 else 1) * m * w.cols * min(m, w.cols)


class Muon(torch.optim.Optimizer):
    def __init__(self, muon_params, adam_params, cfg: OptimConfig, mesh: Mesh):
        decay = [p for p in adam_params if p.dim() >= 2]
        no_decay = [p for p in adam_params if p.dim() < 2]
        groups = [{"params": muon_params, "muon": True, "weight_decay": cfg.weight_decay},
                  {"params": decay, "muon": False, "weight_decay": cfg.weight_decay},
                  {"params": no_decay, "muon": False, "weight_decay": 0.0}]
        super().__init__([g for g in groups if g["params"]], dict(lr=cfg.lr))
        self.cfg, self.mesh = cfg, mesh
        self._homes: dict = {}

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            (self._muon_step if g["muon"] else self._adamw_step)(g)

    # ------------------------------------------------------------------ AdamW (embeddings, head, norms, router)
    def _adamw_step(self, g):
        c = self.cfg
        ps = [p for p in g["params"] if p.grad is not None]
        if not ps:
            return
        for p in ps:
            if not self.state[p]:
                self.state[p] = {"step": 0, "exp_avg": torch.zeros_like(p), "exp_avg_sq": torch.zeros_like(p)}
            self.state[p]["step"] += 1
        step = self.state[ps[0]]["step"]
        grads = [p.grad for p in ps]
        m = [self.state[p]["exp_avg"] for p in ps]
        v = [self.state[p]["exp_avg_sq"] for p in ps]
        torch._foreach_mul_(ps, 1 - g["lr"] * g["weight_decay"])
        torch._foreach_lerp_(m, grads, 1 - c.beta1)
        torch._foreach_mul_(v, c.beta2)
        torch._foreach_addcmul_(v, grads, grads, 1 - c.beta2)
        denom = torch._foreach_sqrt(v)
        torch._foreach_div_(denom, math.sqrt(1 - c.beta2 ** step))
        torch._foreach_add_(denom, c.eps)
        torch._foreach_addcdiv_(ps, m, denom, value=-g["lr"] / (1 - c.beta1 ** step))

    # ------------------------------------------------------------------ Muon (hidden matrices)
    def _muon_step(self, g):
        mu = self.cfg.muon_momentum
        items = []
        for p in g["params"]:
            st = self.state[p]
            if "momentum_buffer" not in st:
                st["momentum_buffer"] = torch.zeros_like(p)
            buf = st["momentum_buffer"]
            buf.lerp_(p.grad, 1 - mu)
            items.append((p, p.grad.lerp(buf, mu)))       # Nesterov momentum, still a local shard
        by_group: dict = {}
        for p, u in items:                                 # orthogonalize per weight group
            by_group.setdefault(p._gtp.group, []).append((p, u))
        for group, its in by_group.items():
            if self.cfg.muon_mode == "layer_sharded" and group is not None:
                upds = self._layer_sharded(group, its)
            else:
                upds = [self._duplicated(p._gtp, u) for p, u in its]
            for (p, _), upd in zip(its, upds):
                p.mul_(1 - g["lr"] * g["weight_decay"])
                p.add_(upd.to(p.dtype), alpha=-g["lr"])

    def _duplicated(self, w, u: torch.Tensor) -> torch.Tensor:
        steps = self.cfg.muon_ns_steps
        if w.r == 1:
            return _orthogonalize_full(w, u, steps)
        full = torch.empty(w.padded_rows, w.cols, device=u.device, dtype=torch.bfloat16)
        dist.all_gather_into_tensor(full, u.bfloat16().contiguous(), group=w.group)
        return _orthogonalize_full(w, full, steps)[w.row_start: w.row_start + w.local_rows]

    def _assign_homes(self, group, ws) -> list[int]:
        """Greedy longest-processing-time assignment of matrices to NS homes (balances NS cost)."""
        key = (id(group), tuple(id(w) for w in ws))
        if key not in self._homes:
            load = [0.0] * group.size()
            homes = [0] * len(ws)
            for i in sorted(range(len(ws)), key=lambda i: -_ns_cost(ws[i])):
                h = min(range(len(load)), key=load.__getitem__)
                homes[i], load[h] = h, load[h] + _ns_cost(ws[i])
            self._homes[key] = homes
        return self._homes[key]

    def _layer_sharded(self, group, its) -> list[torch.Tensor]:
        r, me = group.size(), group.rank()
        ws = [p._gtp for p, _ in its]
        homes = self._assign_homes(group, ws)
        numel = [w.local_rows * w.cols for w in ws]
        by_home = [[i for i in range(len(ws)) if homes[i] == h] for h in range(r)]
        # 1) packed all-to-all-v: shard of matrix i -> its home
        send = torch.cat([its[i][1].bfloat16().reshape(-1) for h in range(r) for i in by_home[h]])
        send_splits = [sum(numel[i] for i in by_home[h]) for h in range(r)]
        mine = by_home[me]
        recv_splits = [sum(numel[i] for i in mine)] * r
        recv = send.new_empty(sum(recv_splits))
        dist.all_to_all_single(recv, send, recv_splits, send_splits, group=group)
        # 2) homes run NS once per matrix and cut the update back into per-rank shards
        chunks = list(recv.split(recv_splits))              # one chunk per source rank
        back = [[] for _ in range(r)]
        offs = [0] * r
        for i in mine:
            w = ws[i]
            full = torch.cat([chunks[j][offs[j]: offs[j] + numel[i]].view(w.local_rows, w.cols) for j in range(r)])
            for j in range(r):
                offs[j] += numel[i]
            upd = _orthogonalize_full(w, full, self.cfg.muon_ns_steps)
            for j, part in enumerate(upd.split(w.local_rows)):
                back[j].append(part.reshape(-1))
        send2 = torch.cat([t for j in range(r) for t in back[j]]) if mine else send.new_empty(0)
        recv2 = send.new_empty(sum(send_splits))
        dist.all_to_all_single(recv2, send2, send_splits, recv_splits, group=group)
        # 3) unpack in the order we sent: grouped by home, matrices in order
        out, pos = [None] * len(ws), 0
        for h in range(r):
            for i in by_home[h]:
                out[i] = recv2[pos: pos + numel[i]].view(ws[i].local_rows, ws[i].cols)
                pos += numel[i]
        return out
