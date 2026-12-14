"""Expert-parallel token exchange: dispatch tokens to the GPUs that own their experts and combine them back.

In an MoE block EP's dispatch/combine all-to-alls take the place of TP+SP's activation all-gather /
reduce-scatter (paper §2.1), exchanging only the tokens selected by the router.

* Deduplicated: a token routed to several experts on one GPU travels once; the receiver expands it into one
  row per local expert and sends back one partial sum (128 experts top-8 on EP8: ~5.3 rows/token instead of 8).
* Gather-based: every output row knows the input rows it sums (`slots`), so combines and their gradients are
  gathers (dist/moe_kernels.py) — no atomics, fp32 accumulation, deterministic.
* One host sync per layer (the split sizes), and none in activation recompute, which reuses the forward's
  routing plan.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist

from xtrainer.dist import moe_kernels as K


class _AllToAll(torch.autograd.Function):
    """Variable-size all-to-all of rows; the backward is the reverse exchange."""

    @staticmethod
    def forward(ctx, x, out_splits, in_splits, group):
        ctx.splits, ctx.group = (out_splits, in_splits), group
        out = x.new_empty(sum(out_splits), *x.shape[1:])
        dist.all_to_all_single(out, x.contiguous(), out_splits, in_splits, group=group)
        return out

    @staticmethod
    def backward(ctx, g):
        out_splits, in_splits = ctx.splits
        dx = g.new_empty(sum(in_splits), *g.shape[1:])
        dist.all_to_all_single(dx, g.contiguous(), in_splits, out_splits, group=ctx.group)
        return dx, None, None, None


def _all_to_all(x, out_splits, in_splits, group):
    return x if group is None else _AllToAll.apply(x, out_splits, in_splits, group)


class _Expand(torch.autograd.Function):
    """out[i] = src[parent[i]]. Backward is the transpose: dsrc[n] = sum_j dout[slots[n, j]] (a gather)."""

    @staticmethod
    def forward(ctx, src, parent, slots):
        ctx.save_for_backward(slots)
        return src.index_select(0, parent)

    @staticmethod
    def backward(ctx, g):
        (slots,) = ctx.saved_tensors
        return K.gather_sum(g, slots), None, None


class _GatherSum(torch.autograd.Function):
    """out[n] = sum_j src[slots[n, j]] (slot -1 = empty). Src row i feeds out row parent[i] only, so the
    backward is a plain gather."""

    @staticmethod
    def forward(ctx, src, slots, parent):
        ctx.save_for_backward(parent)
        return K.gather_sum(src, slots)

    @staticmethod
    def backward(ctx, g):
        (parent,) = ctx.saved_tensors
        return g.index_select(0, parent), None, None


@dataclass
class Route:
    """Index plan of one layer's exchange. Depends only on the routing, so recompute reuses the forward's."""
    topi: torch.Tensor         # [T, k] routing it was built for (checked on reuse)
    pair_tok: torch.Tensor     # [n_send] home token of every outgoing row (rank-major)
    home_slots: torch.Tensor   # [T, ep] outgoing row of (token, rank), -1 if the token has no expert there
    on: torch.Tensor           # [n_send, k] slot j of the row's token is an expert on the destination rank
    local_id: torch.Tensor     # [n_send, k] that expert's local id on the destination (-1 if not), fp32
    group: object
    send_splits: list[int] = None   # token rows sent to / received from each EP rank
    recv_splits: list[int] = None
    n_copies: int = 0               # expert rows computed here
    copy_pair: torch.Tensor = None  # [n_copies] received row feeding each expert row (rows sorted by expert)
    copy_flat: torch.Tensor = None  # [n_copies] (received row, slot) position of each expert row, flattened
    slots: torch.Tensor = None      # [n_recv, k] expert row of each (received row, slot), -1 if not local
    offs: torch.Tensor = None       # [n_local] cumulative expert rows per local expert (grouped GEMM offsets)


def plan(topi: torch.Tensor, n_local: int, ep: int, group, reuse: Route | None = None) -> Route:
    """Sender-side routing plan with a single host sync (none when reusing the forward's plan)."""
    if reuse is not None:
        torch._assert_async((reuse.topi == topi).all())   # recompute must route exactly like the forward
        return reuse
    T, k = topi.shape
    dev = topi.device
    dest = topi // n_local                                     # destination EP rank of every (token, slot)
    present = torch.zeros(ep * T, dtype=torch.bool, device=dev)
    present[(dest * T + torch.arange(T, device=dev)[:, None]).reshape(-1)] = True    # [ep, T] rank-major
    # (rank, token) pairs where the token has >= 1 expert on that rank come first, rank-major.
    sel = torch.argsort((~present).to(torch.int8), stable=True)
    pair_rank, pair_tok = sel // T, sel % T
    home = torch.full((T * ep,), -1, dtype=torch.int64, device=dev)
    home[pair_tok * ep + pair_rank] = torch.where(present[sel], torch.arange(T * ep, device=dev), -1)
    on = dest.index_select(0, pair_tok) == pair_rank[:, None]
    local_id = torch.where(on, topi.index_select(0, pair_tok) - pair_rank[:, None] * n_local, -1).float()
    r = Route(topi, pair_tok, home.view(T, ep), on, local_id, group)
    if group is None:
        send, recv = [T], [[T, topi.numel()]]
    else:
        meta = torch.stack([present.view(ep, T).sum(1), torch.bincount(dest.reshape(-1), minlength=ep)], dim=1)
        got = torch.empty_like(meta)                           # [src, 2] = [rows, expert rows]
        dist.all_to_all_single(got, meta, group=group)
        flat = torch.cat([meta[:, 0], got.reshape(-1)]).tolist()          # the one host sync
        send, recv = flat[:ep], [flat[ep + 2 * s: ep + 2 * s + 2] for s in range(ep)]
    n = sum(send)
    r.send_splits, r.recv_splits, r.n_copies = send, [x[0] for x in recv], sum(x[1] for x in recv)
    r.pair_tok, r.on, r.local_id = r.pair_tok[:n], r.on[:n], r.local_id[:n]
    return r


def _plan_recv(r: Route, id_recv: torch.Tensor, n_local: int):
    """Receiver-side indices: one row per (received row, local expert), sorted by expert for the grouped GEMMs."""
    k = id_recv.shape[1]
    key = torch.where(id_recv >= 0, id_recv, n_local).reshape(-1)
    order = torch.argsort(key, stable=True)[: r.n_copies]
    counts = torch.bincount(key.index_select(0, order), minlength=n_local)[:n_local]
    r.offs = torch.cumsum(counts, 0).to(torch.int32)
    r.copy_pair, r.copy_flat = order // k, order
    slots = torch.full((key.numel(),), -1, dtype=torch.int64, device=key.device)
    slots[order] = torch.arange(r.n_copies, device=key.device)
    r.slots = slots.view(-1, k)


def dispatch(x: torch.Tensor, topv: torch.Tensor, r: Route, n_local: int):
    """Send token rows plus [routing weights | local expert ids] rows to the expert owners.
    Returns (received token rows [n_recv, h], routing weight of each expert row [n_copies])."""
    w_rows = topv.index_select(0, r.pair_tok) * r.on                      # differentiable routing weights
    rows = torch.cat([w_rows, r.local_id], dim=1) if r.offs is None else w_rows
    x_recv = _all_to_all(_Expand.apply(x, r.pair_tok, r.home_slots), r.recv_splits, r.send_splits, r.group)
    m_recv = _all_to_all(rows, r.recv_splits, r.send_splits, r.group)
    k = r.on.shape[1]
    if r.offs is None:
        _plan_recv(r, m_recv[:, k:].long(), n_local)
    return x_recv, m_recv[:, :k].reshape(-1).index_select(0, r.copy_flat)


def combine(y: torch.Tensor, r: Route) -> torch.Tensor:
    """Sum each received row's (already weighted) expert outputs, send them home, sum per token."""
    partial = _GatherSum.apply(y, r.slots, r.copy_pair)
    back = _all_to_all(partial, r.send_splits, r.recv_splits, r.group)
    return _GatherSum.apply(back, r.home_slots, r.pair_tok)
