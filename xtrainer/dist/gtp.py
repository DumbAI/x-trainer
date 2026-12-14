"""Generalized tensor parallelism runtime (paper §3–4): sharded weight storage + per-GEMM scheduling.

Vocabulary (paper §3):
  * consumer  — a GEMM (or embedding lookup) that reads a sharded weight;
  * view      — the re-materialized (all-gathered) weight the consumer reads;
  * chain     — the order in which a set of weights is consumed; consuming one weight prefetches the next (C1).

Life of a weight W in one microbatch (t = 1):
  fwd : materialize(W) = wait for W's own all-gather (C2) -> issue all-gather of the chain successor (C1)
        -> GEMM -> release the view (activations, not W, are saved for backward)
  bwd : materialize(W) again (prefetched by the backward chain) -> dgrad -> release -> wgrad
        -> async reduce-scatter of the padded full gradient into W's stored shard
  recompute (activation checkpointing): separate chain cursor; the view is kept for the dgrad that follows.
"""
from __future__ import annotations

import importlib
import math
from collections import defaultdict, deque
from contextlib import contextmanager

import torch
import torch.distributed as dist
import torch.nn as nn

from xtrainer.config import ParallelConfig
from xtrainer.dist import copy_engine
from xtrainer.dist.mesh import Mesh

PHASES = ("fwd", "bwd", "recompute")
DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}


class PrefetchChain:
    """Consumption order of a set of weights, recorded per phase during the first microbatch (§4.3) and
    replayed afterwards: consuming entry i prefetches entries i+1 .. i+lookahead (C1)."""

    def __init__(self, name: str, lookahead: int = 1):
        self.name = name
        self.lookahead = lookahead
        self.order: dict[str, list] = {p: [] for p in PHASES}
        self.cursor: dict[str, int] = {p: 0 for p in PHASES}
        self.recording = True

    def head(self, phase: str) -> list:
        return self.order[phase][: self.lookahead]

    def advance(self, phase: str, w) -> list:
        """Record (warmup) or replay the consumption of `w`; return the weights to prefetch next."""
        order = self.order[phase]
        if self.recording:
            order.append(w)
            return []
        i = self.cursor[phase]
        if i >= len(order) or order[i] is not w:  # diverged from the recorded order: resynchronize
            try:
                i = order.index(w, i)
            except ValueError:
                return []
        self.cursor[phase] = i + 1
        return order[i + 1: i + 1 + self.lookahead]


class ShardedWeight(nn.Module):
    """One logical weight sharded by rows across a weight group (paper's DistributedWeight).

    The logical shape (e.g. [out, in], or [E_local, out, in] for the coalesced local experts of one grouped
    GEMM — C3) is viewed as a matrix [rows, cols], rows = prod(shape[:-1]). Rows are zero-padded to
    d~ = a*r*ceil(d / (a*r)) (Eq. 5) and GPU j of the r-GPU weight group stores rows [j*d~/r, (j+1)*d~/r):
      * `shard`   FP32 master shard — the nn.Parameter the optimizer updates, `.grad` = reduced shard grad;
      * `compute` compute-dtype copy refreshed once per optimizer step; this is what all-gathers move.
    FP8 weights (`fp8`, the block linears under parallel.fp8) keep the compute shard in E4M3 instead, in two
    layouts: `stored["row"]` (its rows of W, read by forward GEMMs) and `stored["t"]` ([cols, local_rows]: its
    columns of W^T, read by dgrad), with `scale_inv` the full weight's per-tensor scale. A gather moves the
    layout its consumer reads (`layout`), at half the BF16 bytes, and no GEMM re-quantizes a weight.
    """

    def __init__(self, rt: "Runtime", name: str, shape: tuple[int, ...], group: dist.ProcessGroup | None,
                 chain: PrefetchChain | None = None, replica_group: dist.ProcessGroup | None = None,
                 global_rows: int | None = None, global_row_offset: int = 0, ckpt_key: str | None = None,
                 fp8: bool = False):
        super().__init__()
        self.rt, self.name, self.shape = rt, name, tuple(shape)
        self.cols = shape[-1]
        self.rows = math.prod(shape[:-1])
        self.group = group
        self.r = group.size() if group is not None else 1
        self.rank = group.rank() if group is not None else 0
        a = rt.cfg.align
        self.padded_rows = a * self.r * math.ceil(self.rows / (a * self.r))
        self.local_rows = self.padded_rows // self.r
        self.row_start = self.rank * self.local_rows
        self.replica_group = replica_group        # GPUs holding an identical copy of this shard
        self.replica_size = replica_group.size() if replica_group is not None else 1
        # Position inside the full logical tensor (all experts of a layer stacked), used by checkpoints so that
        # files can be re-sliced for any GTP / EGTP / EP degree or coalescing choice (paper §4.6).
        self.ckpt_key = ckpt_key or name
        self.global_rows = global_rows or self.rows
        self.global_row_offset = global_row_offset
        self.chain = chain
        self.unit = None                           # set when scheduled FSDP-style ("block" granularity)
        self.muon_splits: list[int] | None = None  # row blocks of fused GEMMs (q|k|v, gate|up) for Muon
        dev = rt.mesh.device
        self.shard = nn.Parameter(torch.zeros(self.local_rows, self.cols, device=dev, dtype=torch.float32))
        self.shard._gtp = self
        self.fp8 = fp8
        if fp8:
            self.stored = {"row": torch.empty(self.local_rows, self.cols, device=dev, dtype=torch.float8_e4m3fn),
                           "t": torch.empty(self.cols, self.local_rows, device=dev, dtype=torch.float8_e4m3fn)}
            self.scale_inv = torch.ones(1, device=dev)
        else:
            self.stored = {"row": torch.zeros(self.local_rows, self.cols, device=dev, dtype=rt.compute_dtype)}
        self._full: torch.Tensor | None = None     # materialized buffer: [padded_rows, cols], or W^T for layout "t"
        self._layout = "row"                       # layout of _full / the in-flight gather
        self._buf: torch.Tensor | None = None
        self._work = None                          # in-flight all-gather handle
        self._peers: dict[str, list[torch.Tensor]] | None = None  # peers' stored shards (copy-engine gathers)
        self._comm = None                          # copy_engine.GroupComm of the weight group, if any
        rt.weights.append(self)

    # ---------------------------------------------------------------- storage
    @property
    def compute(self) -> torch.Tensor:
        return self.stored["row"]

    @property
    def valid_local_rows(self) -> int:
        """Stored rows that hold logical data (the rest is alignment padding)."""
        return max(0, min(self.rows, self.row_start + self.local_rows) - self.row_start)

    @torch.no_grad()
    def load_full(self, full: torch.Tensor):
        """Set the weight from its full logical value (same on every rank of the weight group)."""
        flat = full.reshape(self.rows, self.cols)
        n = self.valid_local_rows
        self.shard.zero_()
        if n:
            self.shard[:n].copy_(flat[self.row_start: self.row_start + n])
        self.refresh()

    @torch.no_grad()
    def refresh(self):
        """Re-derive the compute shard from the updated FP32 master shard, once per step (§4.2.1): a cast, or for
        FP8 weights the E4M3 shard in both layouts (a collective over the weight group: the scale is the full
        weight's). Runtime.refresh batches the FP8 weights of a step."""
        if self.fp8:
            self.rt.fp8.refresh_shards([self])
        else:
            self.compute.copy_(self.shard)

    @torch.no_grad()
    def gather_master(self) -> torch.Tensor:
        """Full logical FP32 value (debug / tests); a blocking collective over the weight group."""
        if self.r == 1:
            return self.shard[: self.rows].reshape(self.shape).clone()
        out = torch.empty(self.padded_rows, self.cols, device=self.shard.device, dtype=torch.float32)
        dist.all_gather_into_tensor(out, self.shard.data, group=self.group)
        return out[: self.rows].reshape(self.shape)

    # ---------------------------------------------------------------- consumer interface
    def prefetch(self, layout: str = "row"):
        """Issue this weight's all-gather unless it is already materialized or in flight. FP8 weights are
        gathered in the layout their consumer reads: "row" (W) or "t" (W^T, for dgrad); BF16 ones always "row"."""
        layout = layout if self.fp8 else "row"
        if self._full is not None or self._work is not None:
            if layout == self._layout:
                return
            self.wait()              # the other layout of an FP8 weight (e.g. a recompute's): replace it
            self.release()
        self._layout = layout
        src = self.stored[layout]
        if self.r == 1:
            self._full = src
            return
        # Allocated on the compute stream; the gather waits for already-queued compute, so it starts right
        # behind it and overlaps whatever GEMM is enqueued next.
        shape = (self.cols, self.padded_rows) if layout == "t" else (self.padded_rows, self.cols)
        self._buf = torch.empty(shape, device=src.device, dtype=src.dtype)
        if self._peers is not None:
            self._work = self._comm.gather(self, self._buf, layout)
        else:
            if layout == "t":        # NCCL gathers the transposed shards stacked; wait() interleaves them
                self._buf = torch.empty(self.r, *src.shape, device=src.device, dtype=src.dtype)
            raw = (lambda t: t.view(torch.uint8)) if self.fp8 else (lambda t: t)
            self._work = dist.all_gather_into_tensor(raw(self._buf), raw(src), group=self.group, async_op=True)
        self.rt.track(self.group, self._work)

    def wait(self):
        """Make the compute stream wait for *this* weight's all-gather only (C2)."""
        if self._work is not None:
            self._work.wait()
            buf = self._buf
            if buf.dim() == 3:       # NCCL-gathered transposed shards [r, cols, local_rows] -> W^T [cols, padded_rows]
                buf = buf.view(torch.uint8).transpose(0, 1).reshape(self.cols, self.padded_rows).view(buf.dtype)
            self._full, self._buf, self._work = buf, None, None

    def view(self):
        """The materialized weight, padding rows trimmed (§4.2.2). FP8 weights: TE FP8 storage of W (rowwise) or
        of W^T (its columnwise data), for the FP8 ops' GEMMs."""
        if not self.fp8:
            return self._full[: self.rows].view(self.shape)
        if self._layout == "row":
            return self.rt.fp8.storage(self._full[: self.rows], self.scale_inv)
        return self.rt.fp8.storage(None, self.scale_inv, data_t=self._full[:, : self.rows].contiguous())

    def release(self):
        self._full = None

    def reduce_grad(self, g: torch.Tensor):
        """Hand back the full (logical) gradient; it is zero-padded and reduce-scattered into the shard."""
        g = g.reshape(self.rows, self.cols)
        dt = self.rt.reduce_dtype
        if self.padded_rows != self.rows:
            padded = g.new_zeros(self.padded_rows, self.cols, dtype=dt)
            padded[: self.rows] = g
        else:
            padded = g.to(dt).contiguous()
        if self.r == 1:
            self.rt.accumulate(self.shard, padded)
            return
        out = torch.empty(self.local_rows, self.cols, device=g.device, dtype=dt)
        work = dist.reduce_scatter_tensor(out, padded, group=self.group, async_op=True)
        self.rt.enqueue_rs(work, out, self.shard, self.group)

    def params(self) -> list[nn.Parameter]:
        return [self.shard]

    def extra_repr(self) -> str:
        return (f"{self.name}: logical {list(self.shape)}, rows {self.rows}->{self.padded_rows} padded, "
                f"stored [{self.local_rows}, {self.cols}] x r={self.r}, replicas={self.replica_size}")


class ExpertSet(nn.Module):
    """Local experts of one grouped GEMM kept as separate weights: one all-gather per expert.
    Only used for the paper's "-C3" ablation (default is one coalesced ShardedWeight)."""

    def __init__(self, experts: list[ShardedWeight], chain: PrefetchChain | None):
        super().__init__()
        self.experts = nn.ModuleList(experts)
        self.chain, self.unit = chain, None
        self.shape = (len(experts),) + experts[0].shape
        self.group = experts[0].group

    def prefetch(self, layout: str = "row"):
        for e in self.experts:
            e.prefetch(layout)

    def wait(self):
        for e in self.experts:
            e.wait()

    def view(self) -> torch.Tensor:
        return torch.stack([e.view() for e in self.experts])

    def release(self):
        for e in self.experts:
            e.release()

    def reduce_grad(self, g: torch.Tensor):
        for e, ge in zip(self.experts, g.unbind(0)):
            e.reduce_grad(ge)

    def params(self) -> list[nn.Parameter]:
        return [e.shard for e in self.experts]


class Unit:
    """FSDP-style scheduling unit (one transformer block): all its weights are gathered together, every GEMM
    waits for all of them, and the next unit is prefetched when this one starts. Baseline for ablations."""

    def __init__(self, rt: "Runtime", weights: list):
        self.rt, self.weights = rt, weights
        self.prev: Unit | None = None
        self.next: Unit | None = None
        for w in weights:
            w.unit = self

    def gather(self):
        for w in self.weights:
            w.prefetch(Runtime.layout(self.rt.phase))

    def wait(self):
        for w in self.weights:
            w.wait()

    def release(self):
        for w in self.weights:
            w.release()


class _UnitBoundary(torch.autograd.Function):
    """Identity whose backward runs the unit's pre-backward (gather) or post-backward (release) hook."""

    @staticmethod
    def forward(ctx, x, unit: Unit, kind: str):
        ctx.unit, ctx.kind = unit, kind
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        unit = ctx.unit
        if ctx.kind == "exit":       # gradient reaches the block output: backward of this unit starts
            unit.gather()
            unit.wait()
            if unit.prev is not None:
                unit.prev.gather()
        else:                        # gradient left the block input: unit done
            unit.release()
        return g, None, None


class Runtime:
    """Per-process GTP state: phases, chains, all sharded weights and the pending reduce-scatter queue."""

    def __init__(self, mesh: Mesh, cfg: ParallelConfig):
        self.mesh, self.cfg = mesh, cfg
        self.compute_dtype = DTYPES[cfg.compute_dtype]
        self.reduce_dtype = DTYPES[cfg.grad_reduce_dtype]
        self.fp8 = importlib.import_module("xtrainer.dist.fp8") if cfg.fp8 else None   # Transformer Engine
        self.phase = "fwd"
        self.recording = True
        self.paused = False                        # no chain recording / prefetch (e.g. eval before warmup)
        self.chains: dict[str, PrefetchChain] = {}
        self.weights: list[ShardedWeight] = []
        self.units: list[Unit] = []
        self._pending = deque()
        self._outstanding = defaultdict(list)
        self._comms: list = []                     # copy_engine.GroupComm per weight group
        self.copy_stream = None

    @property
    def block_mode(self) -> bool:
        return self.cfg.granularity == "block"

    @staticmethod
    def layout(phase: str) -> str:
        """Layout of FP8 weights for the consumers of `phase`: dgrad reads W^T ("t"), the rest W ("row")."""
        return "t" if phase == "bwd" else "row"

    def chain(self, name: str) -> PrefetchChain:
        if name not in self.chains:
            self.chains[name] = PrefetchChain(name, self.cfg.lookahead)
        return self.chains[name]

    # ---------------------------------------------------------------- phases
    def begin(self, phase: str):
        """Start a forward or backward pass: reset chain cursors and prefetch each chain's head."""
        self.phase = phase
        phases = ("bwd", "recompute") if phase == "bwd" else (phase,)
        for c in self.chains.values():
            for p in phases:
                c.cursor[p] = 0
                if self.cfg.prefetch and not self.recording and not self.paused:
                    for w in c.head(p):
                        w.prefetch(self.layout(p))

    @contextmanager
    def recompute(self):
        prev, self.phase = self.phase, "recompute"
        try:
            yield
        finally:
            self.phase = prev

    def end_warmup(self):
        """Freeze the recorded consumption orders after the first microbatch."""
        self.recording = False
        for c in self.chains.values():
            c.recording = False

    # ---------------------------------------------------------------- consumers
    def _per_gemm(self, w) -> bool:
        return not (self.block_mode and w.unit is not None)

    def materialize(self, w) -> torch.Tensor:
        """Consumer interface (§3.2): wait for W, prefetch a later consumer's weight, return the view."""
        layout = self.layout(self.phase)
        w.prefetch(layout)  # no-op when prefetched; otherwise an on-demand (exposed) gather
        if not self.cfg.consumer_waits:  # "-C2": wait for everything queued on this communicator
            for work in self._outstanding.pop(w.group, []):
                work.wait()
        w.wait()
        if self.cfg.prefetch and w.chain is not None and self._per_gemm(w) and not self.paused:
            for nxt in w.chain.advance(self.phase, w):
                nxt.prefetch(layout)
        return w.view()

    def done_forward(self, w):
        """After a forward / recompute GEMM. Recompute keeps the view for the dgrad that follows."""
        if self.phase != "recompute" and self._per_gemm(w):
            w.release()

    def done_backward(self, w):
        """After dgrad: wgrad does not read W, so release the view before it (§3.2)."""
        if self._per_gemm(w):
            w.release()

    def track(self, group, work):
        if not self.cfg.consumer_waits:
            self._outstanding[group].append(work)

    # ---------------------------------------------------------------- FSDP-style units (baseline)
    def make_units(self, per_block_weights: list[list]):
        self.units = [Unit(self, ws) for ws in per_block_weights]
        for a, b in zip(self.units, self.units[1:]):
            a.next, b.prev = b, a

    def unit_enter(self, unit: Unit | None, *xs: torch.Tensor | None) -> tuple:
        """Block inputs (residual stream, pending block output); the hooks are idempotent per unit."""
        if unit is None:
            return xs
        unit.gather()
        unit.wait()
        if self.phase == "fwd" and unit.next is not None:
            unit.next.gather()
        return tuple(_UnitBoundary.apply(x, unit, "enter") if x is not None and x.requires_grad else x for x in xs)

    def unit_exit(self, unit: Unit | None, *ys: torch.Tensor | None) -> tuple:
        if unit is None:
            return ys
        if self.phase == "fwd":
            unit.release()
        return tuple(_UnitBoundary.apply(y, unit, "exit") if y is not None and y.requires_grad else y for y in ys)

    # ---------------------------------------------------------------- gradients
    def accumulate(self, p: nn.Parameter, g: torch.Tensor):
        if p.grad is None:
            p.grad = g.float()
        else:
            p.grad.add_(g)       # fp32 += bf16 in one kernel

    def enqueue_rs(self, work, out: torch.Tensor, p: nn.Parameter, group):
        """Keep at most `max_inflight_rs` reduce-scatters outstanding so full-size gradient buffers die early."""
        self._pending.append((work, out, p))
        self.track(group, work)      # AG and RS share the weight group's communicator (stream)
        while len(self._pending) > self.cfg.max_inflight_rs:
            self._finish_rs()

    def _finish_rs(self):
        work, out, p = self._pending.popleft()
        work.wait()
        self.accumulate(p, out)

    def finish_backward(self):
        """Drain pending reduce-scatters and drop any stray views (call after loss.backward())."""
        while self._pending:
            self._finish_rs()
        for w in self.weights:
            w.wait()
            w.release()
        self._outstanding.clear()

    def after_optimizer_step(self):
        self.publish()                 # copy-engine gathers read peers' shards: nobody may still be reading
        self.refresh(self.weights)
        self.publish()                 # ... and every shard is refreshed before anyone reads it again

    def refresh(self, weights: list):
        """ShardedWeight.refresh of many weights; FP8 weights in one batch (one amax all-reduce per group)."""
        for w in weights:
            if not w.fp8:
                w.refresh()
        fp8 = [w for w in weights if w.fp8]
        if fp8:
            self.fp8.refresh_shards(fp8)

    # ---------------------------------------------------------------- copy-engine gathers
    def setup_comm(self):
        """Copy-engine weight all-gathers (gather_impl = "copy_engine"): one symmetric-memory GroupComm per
        weight group (collective, same order on every rank)."""
        if self.cfg.gather_impl != "copy_engine" or self._comms:
            return
        self.copy_stream = torch.cuda.Stream()
        groups: dict = {}
        for w in self.weights:
            if w.r > 1:
                groups.setdefault(w.group, []).append(w)
        for group, ws in groups.items():
            self._comms.append(copy_engine.GroupComm(self, group, ws))
        self.publish()

    def publish(self):
        """Fence after compute shards change (init, checkpoint load, optimizer step) for copy-engine gathers:
        peers read our shards directly, so nobody may read while (or before) they are rewritten."""
        for c in self._comms:
            c.fence()
