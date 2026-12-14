"""Checkpointing (paper §4.6).

Each rank saves the logical rows of its stored shards (never padding) together with their row offset inside
the full logical tensor — for experts the stacked [n_experts * rows, cols] matrix of a layer. Loading
re-slices those pieces for the *current* layout, so a checkpoint written with GTP8 / EP8 can be resumed with
GTP4, EP4 x EGTP2, uncoalesced experts, etc. Optimizer state tensors with the shard's shape travel the same way.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import torch
import torch.distributed as dist

from xtrainer.dist.gtp import ExpertSet, ShardedWeight
from xtrainer.dist.mesh import Mesh


def sharded_weights(model: torch.nn.Module) -> list[ShardedWeight]:
    seen, out = set(), []
    for m in model.modules():
        if isinstance(m, ShardedWeight) and id(m) not in seen:
            seen.add(id(m))
            out.append(m)
    return out


def replicated_params(model: torch.nn.Module) -> list[tuple[str, torch.nn.Parameter]]:
    return [(n, p) for n, p in model.named_parameters() if not hasattr(p, "_gtp")]


def _piece(w: ShardedWeight, t: torch.Tensor) -> dict:
    return {"start": w.global_row_offset + w.row_start, "tensor": t[: w.valid_local_rows].detach().cpu().clone()}


def save_checkpoint(path, model, opt: torch.optim.Optimizer, mesh: Mesh, step: int):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    pieces, scalars = defaultdict(list), {}

    def add_state(key: str, p: torch.nn.Parameter, w: ShardedWeight | None):
        for name, v in opt.state.get(p, {}).items():
            if torch.is_tensor(v) and v.shape == p.shape:
                pieces[f"{key}::{name}"].append(_piece(w, v) if w else {"start": 0, "tensor": v.detach().cpu().clone()})
            else:
                scalars[f"{key}::{name}"] = v.detach().cpu().clone() if torch.is_tensor(v) else v

    for w in sharded_weights(model):
        if w.replica_group is not None and w.replica_group.rank() != 0:
            continue  # one copy of each shard is enough
        pieces[w.ckpt_key].append(_piece(w, w.shard))
        add_state(w.ckpt_key, w.shard, w)
    if mesh.rank == 0:
        for name, p in replicated_params(model):
            pieces[name].append({"start": 0, "tensor": p.detach().cpu().clone()})
            add_state(name, p, None)
    torch.save({"pieces": dict(pieces), "scalars": scalars}, path / f"rank{mesh.rank:05d}.pt")
    if mesh.rank == 0:
        (path / "meta.json").write_text(json.dumps({"step": step, "world": mesh.world, "dense_r": mesh.dense_r,
                                                    "ep": mesh.ep, "expert_r": mesh.expert_r}))
    if dist.is_initialized():
        dist.barrier()


def load_checkpoint(path, model, opt: torch.optim.Optimizer | None, mesh: Mesh) -> int:
    path = Path(path)
    parts = [torch.load(f, mmap=True, weights_only=True) for f in sorted(path.glob("rank*.pt"))]
    index = defaultdict(list)
    scalars = {}
    for part in parts:
        for k, ps in part["pieces"].items():
            index[k].extend(ps)
        scalars.update(part["scalars"])

    def rows(key: str, a: int, b: int, like: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((b - a,) + tuple(like.shape[1:]), dtype=like.dtype)
        for pc in index[key]:
            s, t = pc["start"], pc["tensor"]
            lo, hi = max(a, s), min(b, s + t.shape[0])
            if lo < hi:
                out[lo - a: hi - a] = t[lo - s: hi - s]
        return out.to(like.device)

    def restore_state(key: str, p: torch.nn.Parameter, a: int, n: int):
        if opt is None:
            return
        st = {}
        for k in [k for k in index if k.startswith(key + "::")]:
            buf = torch.zeros_like(p, dtype=index[k][0]["tensor"].dtype)  # e.g. bf16 Adam moments stay bf16
            buf[:n] = rows(k, a, a + n, buf[:n])
            st[k.split("::", 1)[1]] = buf
        for k, v in scalars.items():
            if k.startswith(key + "::"):
                st[k.split("::", 1)[1]] = v.to(p.device) if torch.is_tensor(v) else v
        if st:
            opt.state[p] = st

    with torch.no_grad():
        for w in sharded_weights(model):
            a, n = w.global_row_offset + w.row_start, w.valid_local_rows
            w.shard.zero_()
            if n:
                w.shard[:n] = rows(w.ckpt_key, a, a + n, w.shard[:n])
            restore_state(w.ckpt_key, w.shard, a, n)
        for name, p in replicated_params(model):
            p.copy_(rows(name, 0, p.shape[0], p))
            restore_state(name, p, 0, p.shape[0])
    for rt in {w.rt for w in sharded_weights(model)}:
        rt.refresh([w for w in sharded_weights(model) if w.rt is rt])
        rt.publish()                   # peers may read these shards directly (copy-engine gathers)
    return json.loads((path / "meta.json").read_text())["step"]


@torch.no_grad()
def full_state_dict(model, mesh: Mesh) -> dict[str, torch.Tensor]:
    """Consolidated logical FP32 weights (all experts stacked), identical on every rank. For tests/export."""
    out = {}
    in_sets = {id(e) for m in model.modules() if isinstance(m, ExpertSet) for e in m.experts}
    seen = set()
    for m in model.modules():
        if id(m) in seen or id(m) in in_sets or not isinstance(m, (ShardedWeight, ExpertSet)):
            continue
        seen.add(id(m))
        if isinstance(m, ExpertSet):
            t, key, expert = torch.stack([e.gather_master() for e in m.experts]), m.experts[0].ckpt_key, True
        else:
            t, key, expert = m.gather_master(), m.ckpt_key, m.global_rows != m.rows
        if expert and mesh.ep > 1:
            full = t.new_empty((t.shape[0] * mesh.ep,) + tuple(t.shape[1:]))
            dist.all_gather_into_tensor(full, t.contiguous(), group=mesh.ep_group)
            t = full
        out[key] = t
    for name, p in replicated_params(model):
        out[name] = p.detach().clone()
    return out
