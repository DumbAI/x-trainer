"""Process groups for GTP on a single tensor-parallel degree t = 1 (paper §4.1).

Dense weights (rank = replica * r + j):
    weight group  : r consecutive ranks that each store 1/r of every dense weight (all-gather / reduce-scatter)
    replica group : the world/r ranks that hold the *same* shard (gradient all-reduce once per step)
Expert weights (rank = (erep * r_e + g) * EP + e, EP innermost so the all-to-all stays on adjacent GPUs):
    EP group             : EP consecutive ranks; each owns n_experts/EP whole experts
    expert weight group  : r_e ranks at the same EP position in different EP groups (EGTP, §4.1.3)
    expert replica group : ranks holding the same expert shard
Every rank holds its own token partition (data parallel over the whole world).
Each group gets its own NCCL communicator, hence its own stream: dense and expert all-gathers never queue
behind each other (paper Fig. 9a: dense AG stream vs. expert AG stream).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup


@dataclass
class Mesh:
    world: int
    rank: int
    device: torch.device
    dense_r: int
    ep: int
    expert_r: int
    dense_wg: ProcessGroup | None = None
    dense_rep: ProcessGroup | None = None
    ep_group: ProcessGroup | None = None
    expert_wg: ProcessGroup | None = None
    expert_rep: ProcessGroup | None = None
    world_group: ProcessGroup | None = None

    @property
    def dense_rep_size(self) -> int:
        return self.world // self.dense_r

    @property
    def expert_rep_size(self) -> int:
        return self.world // (self.ep * self.expert_r)

    @property
    def ep_rank(self) -> int:
        return self.rank % self.ep

    def describe(self) -> str:
        return (f"world={self.world} dense: GTP{self.dense_r} x replica{self.dense_rep_size} | "
                f"experts: EP{self.ep} x EGTP{self.expert_r} x replica{self.expert_rep_size}")


def init_distributed() -> tuple[int, int, torch.device]:
    """Initialize NCCL from torchrun env vars (or run single-process when they are absent)."""
    # The NCCL flight recorder costs ~15 us of host time per collective; GTP issues hundreds per step.
    os.environ.setdefault("TORCH_NCCL_TRACE_BUFFER_SIZE", "0")
    # Near the memory limit (large micro-batches without recompute) the default allocator splits and frees
    # blocks every micro-step (cudaFree syncs the device: 13% MFU vs 56% at the same footprint on Qwen3-8B mb4).
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if world > 1 and not dist.is_initialized():
        dist.init_process_group("nccl", device_id=device)
    return rank, world, device


def _subgroup(all_rank_lists: list[list[int]], rank: int) -> ProcessGroup | None:
    """Create every group in the same order on every rank (required by new_group); return ours."""
    mine = None
    for ranks in all_rank_lists:
        g = dist.new_group(ranks) if len(ranks) > 1 else None
        if rank in ranks:
            mine = g
    return mine


def build_mesh(dense_r: int, ep: int = 1, expert_r: int = 1) -> Mesh:
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    device = torch.device("cuda", torch.cuda.current_device())
    assert world % dense_r == 0, f"dense_r={dense_r} must divide world={world}"
    assert world % (ep * expert_r) == 0, f"EP{ep} x EGTP{expert_r} must divide world={world}"
    mesh = Mesh(world, rank, device, dense_r, ep, expert_r)
    if world == 1:
        return mesh
    mesh.world_group = dist.group.WORLD

    n_rep = world // dense_r
    mesh.dense_wg = _subgroup([[q * dense_r + j for j in range(dense_r)] for q in range(n_rep)], rank)
    mesh.dense_rep = _subgroup([[q * dense_r + j for q in range(n_rep)] for j in range(dense_r)], rank)

    n_erep = world // (ep * expert_r)
    def er(q, g, e):  # rank of (expert replica q, EGTP index g, EP index e)
        return (q * expert_r + g) * ep + e
    mesh.ep_group = _subgroup([[er(q, g, e) for e in range(ep)]
                               for q in range(n_erep) for g in range(expert_r)], rank)
    mesh.expert_wg = _subgroup([[er(q, g, e) for g in range(expert_r)]
                                for q in range(n_erep) for e in range(ep)], rank)
    mesh.expert_rep = _subgroup([[er(q, g, e) for q in range(n_erep)]
                                 for g in range(expert_r) for e in range(ep)], rank)
    return mesh
