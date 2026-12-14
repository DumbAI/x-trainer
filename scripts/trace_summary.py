"""Summarize a torch.profiler chrome trace (one rank): GPU time by kernel category and *exposed communication*
(time when a communication kernel runs and no compute kernel does — the paper's §5.1 metric).

    python scripts/trace_summary.py output/perf/<run>/trace_step16-18_rank0.json [--steps 2]
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict


def category(name: str) -> str:
    n = name.lower()
    if "nccl" in n:
        if "allgather" in n:
            return "comm:all_gather"
        if "reducescatter" in n:
            return "comm:reduce_scatter"
        if "alltoall" in n or "sendrecv" in n:
            return "comm:all_to_all"
        if "allreduce" in n:
            return "comm:all_reduce"
        return "comm:other"
    if "flash" in n or "fmha" in n or "attention" in n or "sdpa" in n:
        return "attention"
    if re.search(r"gemm|cutlass|sm90_xmma|nvjet|cublas|_mm_|matmul|grouped", n):
        return "gemm"
    if "triton" in n:
        return "fused elementwise (triton)"
    if "memcpy" in n or "memset" in n:
        return "memcpy/memset"
    if "adam" in n or "foreach" in n or "multi_tensor" in n:
        return "optimizer"
    return "other elementwise"


def union_len(intervals):
    total, end = 0.0, -1.0
    for s, e in sorted(intervals):
        if e <= end:
            continue
        total += e - max(s, end)
        end = e
    return total


def main():
    path = sys.argv[1]
    steps = int(sys.argv[sys.argv.index("--steps") + 1]) if "--steps" in sys.argv else 1
    ev = json.load(open(path))["traceEvents"]
    kern = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    by_cat = defaultdict(float)
    comp, comm = [], []
    for e in kern:
        c = category(e["name"])
        by_cat[c] += e["dur"]
        (comm if c.startswith("comm") else comp).append((e["ts"], e["ts"] + e["dur"]))
    t0 = min(s for s, _ in comp + comm)
    t1 = max(e for _, e in comp + comm)
    span = t1 - t0
    busy_comp = union_len(comp)
    # exposed comm = |comm ∪ comp| - |comp|
    exposed = union_len(comp + comm) - busy_comp
    print(f"trace span {span / 1e3:.1f} ms ({steps} step(s) -> {span / 1e3 / steps:.1f} ms/step)")
    print(f"compute busy {busy_comp / span * 100:.1f}% | exposed communication {exposed / span * 100:.1f}% | "
          f"idle {(span - busy_comp - exposed) / span * 100:.1f}%")
    print(f"{'category':32s} {'ms/step':>9s} {'% span':>7s}")
    for c, d in sorted(by_cat.items(), key=lambda x: -x[1]):
        print(f"{c:32s} {d / 1e3 / steps:9.1f} {d / span * 100:6.1f}%")
    top = defaultdict(float)
    for e in kern:
        top[e["name"][:90]] += e["dur"]
    print("\ntop kernels:")
    for n, d in sorted(top.items(), key=lambda x: -x[1])[:15]:
        print(f"  {d / 1e3 / steps:8.1f} ms  {n}")


if __name__ == "__main__":
    main()
