"""Copy-engine weight all-gather over symmetric memory (one NVLink domain).

NCCL's all-gather kernels occupy SMs, and cuBLAS's persistent GEMMs use every SM, so the two slow each other
down when they overlap. Here GTP's weight all-gathers are plain NVLink peer copies done by the GPU's copy
engines: every GPU's compute shards live in one symmetric-memory pool per weight group, and a gather is r reads
of the peers' shards. Shards only change at the optimizer step; `fence` (stream memory operations,
cuStreamWriteValue32 / cuStreamWaitValue32, executed by the stream front-end) keeps every peer from reading
while they are rewritten. Neither the copies nor the fence take an SM.

FP8 weights (parallel.fp8) also store their shard transposed, for the backward's W^T. Each peer's transposed
shard is a column block of W^T, so that gather is one 2D strided copy per peer (cuMemcpy2DAsync, also a
copy-engine transfer): 84-100% of the contiguous copies' throughput on Qwen3-8B's shapes (512-3072 B rows).

(A copy-engine gradient reduce-scatter on the same machinery, the paper's one-shot Fig. 8a path, measured no
faster than NCCL's on Qwen3-8B, 57.4% vs 57.2-57.6% MFU, and was removed.)
"""
from __future__ import annotations

import ctypes

import torch
import torch.distributed as dist

_CU = None


class _Memcpy2D(ctypes.Structure):
    """CUDA_MEMCPY2D."""
    _fields_ = [("srcXInBytes", ctypes.c_size_t), ("srcY", ctypes.c_size_t), ("srcMemoryType", ctypes.c_int),
                ("srcHost", ctypes.c_void_p), ("srcDevice", ctypes.c_uint64), ("srcArray", ctypes.c_void_p),
                ("srcPitch", ctypes.c_size_t), ("dstXInBytes", ctypes.c_size_t), ("dstY", ctypes.c_size_t),
                ("dstMemoryType", ctypes.c_int), ("dstHost", ctypes.c_void_p), ("dstDevice", ctypes.c_uint64),
                ("dstArray", ctypes.c_void_p), ("dstPitch", ctypes.c_size_t), ("WidthInBytes", ctypes.c_size_t),
                ("Height", ctypes.c_size_t)]


def _cu():
    global _CU
    if _CU is None:
        lib = ctypes.CDLL("libcuda.so.1")
        for name in ("cuStreamWriteValue32_v2", "cuStreamWaitValue32_v2"):
            f = getattr(lib, name)
            f.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint]
            f.restype = ctypes.c_int
        lib.cuMemcpy2DAsync_v2.argtypes = [ctypes.POINTER(_Memcpy2D), ctypes.c_void_p]
        lib.cuMemcpy2DAsync_v2.restype = ctypes.c_int
        _CU = lib
    return _CU


def write_flag(stream: torch.cuda.Stream, addr: int, value: int):
    """Store `value` at device address `addr` once all prior work on `stream` is done (and visible)."""
    err = _cu().cuStreamWriteValue32_v2(stream.cuda_stream, addr, value, 0)
    assert err == 0, f"cuStreamWriteValue32 failed: {err}"


def wait_flag(stream: torch.cuda.Stream, addr: int, value: int):
    """Hold `stream` until the 32-bit word at `addr` is >= `value`."""
    err = _cu().cuStreamWaitValue32_v2(stream.cuda_stream, addr, value, 0)   # CU_STREAM_WAIT_VALUE_GEQ
    assert err == 0, f"cuStreamWaitValue32 failed: {err}"


def copy_2d(stream: torch.cuda.Stream, dst: int, dst_pitch: int, src: int, src_pitch: int, width: int, height: int):
    """Copy `height` rows of `width` bytes between pitched device buffers (peer pointers allowed)."""
    p = _Memcpy2D(srcMemoryType=4, srcDevice=src, srcPitch=src_pitch, dstMemoryType=4, dstDevice=dst,
                  dstPitch=dst_pitch, WidthInBytes=width, Height=height)   # CU_MEMORYTYPE_UNIFIED
    err = _cu().cuMemcpy2DAsync_v2(ctypes.byref(p), stream.cuda_stream)
    assert err == 0, f"cuMemcpy2DAsync failed: {err}"


class CopyWork:
    """Work-like handle of copies queued on a side stream."""

    def __init__(self, stream: torch.cuda.Stream):
        self.done = torch.cuda.Event()
        self.done.record(stream)

    def wait(self):
        torch.cuda.current_stream().wait_event(self.done)


class GroupComm:
    """Copy-engine all-gather for the sharded weights of one weight group."""

    def __init__(self, rt, group: dist.ProcessGroup, weights: list):
        import torch.distributed._symmetric_memory as symm_mem
        self.rt, self.group, self.weights = rt, group, weights
        self.r, self.rank = group.size(), group.rank()
        dev = rt.mesh.device
        stored = [(w, layout) for w in weights for layout in w.stored]   # move every compute shard into one pool
        offs, total = [], 0
        for w, layout in stored:
            t = w.stored[layout]
            offs.append(total)
            total += -(-t.numel() * t.element_size() // 256) * 256      # 256-byte aligned views
        pool = symm_mem.empty(total, dtype=torch.uint8, device=dev)
        hdl = symm_mem.rendezvous(pool, group)
        for w in weights:
            w._peers, w._comm = {}, self
        for (w, layout), off in zip(stored, offs):
            t = w.stored[layout]
            n = t.numel() * t.element_size()
            view = pool[off: off + n].view(t.dtype).view(t.shape)
            view.copy_(t)
            w.stored[layout] = view
            w._peers[layout] = [hdl.get_buffer(p, (n,), torch.uint8, storage_offset=off).view(t.dtype).view(t.shape)
                                for p in range(self.r)]
        self._pool = (pool, hdl)
        self._fence = symm_mem.empty(self.r, dtype=torch.int32, device=dev)   # [src] last fence epoch seen
        self._fence.zero_()
        fh = symm_mem.rendezvous(self._fence, group)
        self._fence_ptrs = [fh.buffer_ptrs[p] for p in range(self.r)]
        self._fence_epoch = 0
        torch.cuda.synchronize()
        dist.barrier(group=group)                         # flags are zero everywhere before first use

    def fence(self):
        """Stream-ordered barrier of the weight group (no host sync): work queued after it on the current
        stream starts only once every peer has queued and reached its own fence."""
        self._fence_epoch += 1
        cur = torch.cuda.current_stream()
        for p in range(self.r):
            if p != self.rank:
                write_flag(cur, self._fence_ptrs[p] + 4 * self.rank, self._fence_epoch)
        for p in range(self.r):
            if p != self.rank:
                wait_flag(cur, self._fence_ptrs[self.rank] + 4 * p, self._fence_epoch)

    def gather(self, w, buf: torch.Tensor, layout: str = "row") -> CopyWork:
        """All-gather w's shards into buf: W [padded_rows, cols] from row blocks ("row"), or W^T [cols, padded_rows]
        from the transposed shards, each a column block of it ("t", FP8 weights)."""
        cs = self.rt.copy_stream
        cs.wait_stream(torch.cuda.current_stream())
        lr, es = w.local_rows, buf.element_size()
        with torch.cuda.stream(cs):
            for i in range(self.r):
                p = (self.rank + i) % self.r
                src = w._peers[layout][p]
                if layout == "row":
                    buf[p * lr:(p + 1) * lr].copy_(src)
                else:
                    copy_2d(cs, buf.data_ptr() + p * lr * es, buf.stride(0) * es, src.data_ptr(), lr * es, lr * es,
                            w.cols)
            return CopyWork(cs)
