"""Throughput / memory sweeps over parallel layouts and scheduling ablations (paper §5.4, §5.7).

    python scripts/bench.py dense       # GTP degrees vs DDP vs FSDP-style block scheduling, Qwen3-0.6B / 1.7B
    python scripts/bench.py moe         # EP x EGTP layouts and C1/C2/C3 ablations, Qwen3-30B-A3B proxy

Each case runs `xtrainer.train` for a few steps on 8 GPUs; the mean of the logged intervals after warmup is
reported. Results: output/bench/<sweep>.{json,md}; per-case logs/metrics under output/bench/runs/.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "bench"

BASE = ["--train.steps=30", "--train.log_every=10", "--train.eval_every=0", "--train.ckpt_every=0",
        "--optim.warmup_steps=5"]

SWEEPS: dict[str, dict[str, list[str]]] = {
    "dense": {
        "0.6b_gtp8": ["--model.preset=qwen3-0.6b", "--parallel.dense_r=8", "--train.global_batch=64",
                      "--train.micro_batch=8"],
        "0.6b_gtp4": ["--model.preset=qwen3-0.6b", "--parallel.dense_r=4", "--train.global_batch=64",
                      "--train.micro_batch=8"],
        "0.6b_ddp": ["--model.preset=qwen3-0.6b", "--parallel.dense_r=1", "--train.global_batch=64",
                     "--train.micro_batch=8"],
        "0.6b_gtp8_block": ["--model.preset=qwen3-0.6b", "--parallel.dense_r=8", "--parallel.granularity=block",
                            "--train.global_batch=64", "--train.micro_batch=8"],
        "0.6b_gtp8_noprefetch": ["--model.preset=qwen3-0.6b", "--parallel.dense_r=8", "--parallel.prefetch=false",
                                 "--train.global_batch=64", "--train.micro_batch=8"],
        "1.7b_gtp8": ["--model.preset=qwen3-1.7b", "--parallel.dense_r=8", "--train.global_batch=64",
                      "--train.micro_batch=4"],
        "1.7b_ddp": ["--model.preset=qwen3-1.7b", "--parallel.dense_r=1", "--train.global_batch=64",
                     "--train.micro_batch=4"],
        "1.7b_gtp8_block": ["--model.preset=qwen3-1.7b", "--parallel.dense_r=8", "--parallel.granularity=block",
                            "--train.global_batch=64", "--train.micro_batch=4"],
    },
    "moe": {
        "ep8": ["--parallel.ep=8", "--parallel.expert_r=1"],
        "ep4_egtp2": ["--parallel.ep=4", "--parallel.expert_r=2"],
        "ep2_egtp4": ["--parallel.ep=2", "--parallel.expert_r=4"],
        "ep4_egtp2_no_c1": ["--parallel.ep=4", "--parallel.expert_r=2", "--parallel.separate_expert_chains=false"],
        "ep4_egtp2_no_c2": ["--parallel.ep=4", "--parallel.expert_r=2", "--parallel.consumer_waits=false"],
        "ep4_egtp2_no_c3": ["--parallel.ep=4", "--parallel.expert_r=2", "--parallel.coalesce_experts=false"],
        "ep4_egtp2_no_c1c2c3": ["--parallel.ep=4", "--parallel.expert_r=2", "--parallel.separate_expert_chains=false",
                                "--parallel.consumer_waits=false", "--parallel.coalesce_experts=false"],
        "ep4_egtp2_block": ["--parallel.ep=4", "--parallel.expert_r=2", "--parallel.granularity=block"],
    },
}
SWEEP_BASE = {
    "dense": ["--data.seq_len=4096"],
    "moe": ["--model.preset=qwen3-30b-a3b-proxy12", "--parallel.dense_r=8", "--data.seq_len=4096",
            "--train.global_batch=32", "--train.micro_batch=4"],
}


def run_case(sweep: str, name: str, args: list[str], extra: list[str]) -> dict:
    run_dir = OUT / "runs" / sweep
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc-per-node=8", "-m", "xtrainer.train",
           *BASE, *SWEEP_BASE[sweep], *args, *extra, f"--train.out_dir={run_dir}", f"--train.run_name={name}"]
    (run_dir / name).mkdir(parents=True, exist_ok=True)
    metrics = run_dir / name / "metrics.jsonl"
    metrics.unlink(missing_ok=True)
    log = run_dir / name / "stdout.log"
    with open(log, "w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT,
                            env={**os.environ, "OMP_NUM_THREADS": "1"}).returncode
    if rc != 0:
        tail = log.read_text().splitlines()[-5:]
        oom = any("OutOfMemory" in line or "out of memory" in line for line in log.read_text().splitlines())
        return {"name": name, "status": "OOM" if oom else f"failed rc={rc}", "detail": tail[-1] if tail else ""}
    recs = [json.loads(line) for line in metrics.read_text().splitlines() if "tokens_per_s" in line]
    steady = [r for r in recs if r["step"] > 10] or recs
    mean = lambda k: sum(r[k] for r in steady) / len(steady)
    return {"name": name, "status": "ok", "tokens_per_s_per_gpu": mean("tokens_per_s_per_gpu"),
            "tflops_per_gpu": mean("tflops_per_gpu"), "mfu": mean("mfu"), "step_time": mean("step_time"),
            "mem_alloc_gb": max(r["mem_alloc_gb"] for r in recs), "mem_reserved_gb": max(r["mem_reserved_gb"] for r in recs),
            "final_loss": recs[-1]["loss"]}


def main():
    sweep = sys.argv[1]
    only = [a for a in sys.argv[2:] if not a.startswith("--")]
    extra = [a for a in sys.argv[2:] if a.startswith("--")]
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for name, args in SWEEPS[sweep].items():
        if only and name not in only:
            continue
        r = run_case(sweep, name, args, extra)
        print(json.dumps(r), flush=True)
        results.append(r)
    tag = sweep + ("_" + "_".join(a.strip("-").replace("=", "-").replace(".", "-") for a in extra) if extra else "")
    (OUT / f"{tag}.json").write_text(json.dumps(results, indent=1))
    lines = [f"| case | tok/s/GPU | TFLOP/s/GPU | MFU | step (s) | peak alloc GB | reserved GB | loss@30 |",
             "|---|---|---|---|---|---|---|---|"]
    for r in results:
        if r["status"] != "ok":
            lines.append(f"| {r['name']} | {r['status']} | | | | | | |")
            continue
        lines.append(f"| {r['name']} | {r['tokens_per_s_per_gpu']:,.0f} | {r['tflops_per_gpu']:.0f} | "
                     f"{r['mfu'] * 100:.1f}% | {r['step_time']:.3f} | {r['mem_alloc_gb']:.1f} | "
                     f"{r['mem_reserved_gb']:.1f} | {r['final_loss']:.3f} |")
    (OUT / f"{tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
