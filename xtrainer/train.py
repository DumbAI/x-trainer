"""Training entry point.

    torchrun --nproc-per-node 8 -m xtrainer.train configs/qwen3_0p6b.toml [--section.key=value ...]
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

from xtrainer.config import Config, load_config
from xtrainer.data.loader import Batches, TokenStream
from xtrainer.dist.grads import clip_grad_norm_, sync_grads
from xtrainer.dist.gtp import Runtime
from xtrainer.dist.mesh import build_mesh, init_distributed
from xtrainer.model.qwen3 import Transformer
from xtrainer.optim import build_optimizer, set_lr

H100_BF16_PEAK = 989.4e12  # dense FLOP/s per GPU


def all_mean(t: torch.Tensor, world: int) -> float:
    t = t.detach().float().clone()
    if world > 1:
        dist.all_reduce(t)
    return t.item() / world


class Trainer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.rank, self.world, self.device = init_distributed()
        p, t = cfg.parallel, cfg.train
        self.mesh = build_mesh(p.dense_r, p.ep, p.expert_r)
        torch.manual_seed(t.seed)
        if t.compile:
            from xtrainer.model import fused
            fused.enable_compile()
        self.rt = Runtime(self.mesh, p)
        self.model = Transformer(cfg.model, self.rt, seed=t.seed)
        if t.init_from_hf and not t.resume:      # a resumed run gets its weights from the checkpoint
            self._load_hf(t.init_from_hf)
        self.params = [q for q in self.model.parameters() if q.requires_grad]
        self.opt = build_optimizer(self.model, cfg.optim, self.mesh)
        self.train_data = Batches(TokenStream(cfg.data.path, "train"), cfg.data.seq_len, t.micro_batch,
                                  self.world, self.rank, t.global_batch, seed=cfg.data.seed)
        self.val_data = Batches(TokenStream(cfg.data.path, "val"), cfg.data.seq_len, t.micro_batch,
                                self.world, self.rank, shuffle=False)
        self.step = 0
        self.out = Path(t.out_dir) / t.run_name
        if t.resume:
            from xtrainer.checkpoint import load_checkpoint
            self.step = load_checkpoint(t.resume, self.model, self.opt, self.mesh)
        self.rt.setup_comm()
        if self.rank == 0:
            self.out.mkdir(parents=True, exist_ok=True)
            (self.out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=1))
            self.metrics = open(self.out / "metrics.jsonl", "a")
            n = self.model.num_params()
            self.log(f"{self.mesh.describe()} | params total {n['total'] / 1e9:.3f}B active {n['active'] / 1e9:.3f}B"
                     f" | global batch {t.global_batch} x {cfg.data.seq_len} tokens, micro {t.micro_batch},"
                     f" accum {self.train_data.accum}"
                     + (" | FP8 block linears (TE current scaling); MFU is vs the BF16 dense peak" if cfg.parallel.fp8
                        else ""))

    def _load_hf(self, repo: str):
        """Load released weights; each rank reads only the tensors it needs (dense + its own experts)."""
        from xtrainer.model.qwen3 import LazySafetensors, load_hf_state_dict
        path = Path(repo)
        if not path.exists():
            from huggingface_hub import snapshot_download
            path = Path(snapshot_download(repo, allow_patterns=["*.safetensors", "*.json"]))
        t0 = time.time()
        load_hf_state_dict(self.model, LazySafetensors(path))
        self.log(f"loaded {repo} in {time.time() - t0:.0f}s")

    def log(self, msg: str):
        if self.rank == 0:
            print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    # ------------------------------------------------------------------ one optimizer step
    def train_step(self) -> dict:
        rt, model, accum = self.rt, self.model, self.train_data.accum
        lr = set_lr(self.opt, self.step, self.cfg.train.steps, self.cfg.optim)
        loss_sum = torch.zeros((), device=self.device)
        aux_sum = torch.zeros((), device=self.device)
        for micro in range(accum):
            ids, targets = self.train_data.get(self.step, micro)
            rt.begin("fwd")
            loss, aux = model(ids, targets)
            rt.begin("bwd")
            # Every gradient reduction is a SUM over ranks, so scale to the mean over the global batch.
            ((loss + aux) / (accum * self.world)).backward()
            rt.finish_backward()
            if rt.recording:
                rt.end_warmup()
            loss_sum += loss.detach()
            aux_sum += aux.detach()
        sync_grads(self.params, self.mesh)
        gnorm = clip_grad_norm_(self.params, self.cfg.optim.grad_clip, self.mesh)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        rt.after_optimizer_step()
        return {"loss": loss_sum / accum, "aux": aux_sum / accum, "gnorm": gnorm, "lr": lr}

    @torch.no_grad()
    def evaluate(self) -> float:
        total = torch.zeros((), device=self.device)
        n = self.cfg.train.eval_batches
        self.rt.paused = self.rt.recording  # before the first training step: don't record eval into the chains
        for b in range(n):
            ids, targets = self.val_data.get(b, 0)
            self.rt.begin("fwd")
            loss, _ = self.model(ids, targets)
            self.rt.finish_backward()
            total += loss
        self.rt.paused = False
        return all_mean(total / n, self.world)

    def fit(self):
        t = self.cfg.train
        tokens_per_step = t.global_batch * self.cfg.data.seq_len
        flops_per_step = self.model.flops_per_token(self.cfg.data.seq_len) * tokens_per_step
        prof = self._profiler()
        if t.eval_every and self.step == 0:
            val = self.evaluate()
            self._record({"step": 0, "val_loss": val, "tokens": 0})
            self.log(f"step      0 | val loss {val:.4f}")
        torch.cuda.synchronize()
        t_last, steps_since = time.perf_counter(), 0
        while self.step < t.steps:
            m = self.train_step()
            self.step += 1
            steps_since += 1
            if prof is not None:
                prof.step()
            if self.step % t.log_every == 0 or self.step == t.steps or self.step == 1:
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t_last) / steps_since
                rec = {"step": self.step, "loss": all_mean(m["loss"], self.world),
                       "aux": all_mean(m["aux"], self.world), "gnorm": m["gnorm"].item(), "lr": m["lr"],
                       "step_time": dt, "tokens_per_s": tokens_per_step / dt,
                       "tokens_per_s_per_gpu": tokens_per_step / dt / self.world,
                       "tflops_per_gpu": flops_per_step / dt / self.world / 1e12,
                       "mfu": flops_per_step / dt / self.world / H100_BF16_PEAK,
                       "mem_alloc_gb": torch.cuda.max_memory_allocated() / 1e9,
                       "mem_reserved_gb": torch.cuda.max_memory_reserved() / 1e9,
                       "tokens": self.step * tokens_per_step}
                self._record(rec)
                self.log(f"step {self.step:>6} | loss {rec['loss']:.4f} aux {rec['aux']:.4f} | gnorm "
                         f"{rec['gnorm']:.3f} | lr {m['lr']:.2e} | {rec['step_time'] * 1e3:.0f} ms/step "
                         f"{rec['tokens_per_s_per_gpu']:,.0f} tok/s/gpu {rec['tflops_per_gpu']:.0f} TFLOP/s/gpu "
                         f"MFU {rec['mfu'] * 100:.1f}% | mem {rec['mem_alloc_gb']:.1f}/{rec['mem_reserved_gb']:.1f} GB")
                t_last, steps_since = time.perf_counter(), 0
            if t.eval_every and (self.step % t.eval_every == 0 or self.step == t.steps):
                val = self.evaluate()
                self._record({"step": self.step, "val_loss": val, "tokens": self.step * tokens_per_step})
                self.log(f"step {self.step:>6} | val loss {val:.4f}")
                torch.cuda.synchronize()
                t_last, steps_since = time.perf_counter(), 0
            if t.ckpt_every and (self.step % t.ckpt_every == 0 or self.step == t.steps):
                from xtrainer.checkpoint import save_checkpoint
                ckpt_root = Path(t.ckpt_dir) if t.ckpt_dir else self.out
                save_checkpoint(ckpt_root / f"ckpt_{self.step:07d}", self.model, self.opt, self.mesh, self.step)
                self.log(f"saved checkpoint {ckpt_root / f'ckpt_{self.step:07d}'}")
                t_last, steps_since = time.perf_counter(), 0
        if prof is not None:
            prof.stop()

    def _record(self, rec: dict):
        if self.rank == 0:
            self.metrics.write(json.dumps(rec) + "\n")
            self.metrics.flush()

    def _profiler(self):
        spec = self.cfg.train.profile_steps
        if not spec:
            return None
        start, stop = (int(x) for x in spec.split(","))
        out = self.out

        def on_ready(p):
            if self.rank == 0:
                p.export_chrome_trace(str(out / f"trace_step{start}-{stop}_rank0.json"))
        prof = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            schedule=torch.profiler.schedule(wait=max(0, start - 1), warmup=1, active=stop - start, repeat=1),
            on_trace_ready=on_ready, record_shapes=False)
        prof.start()
        return prof


def main(argv: list[str] | None = None):
    argv = sys.argv[1:] if argv is None else argv
    path = argv[0] if argv and not argv[0].startswith("--") else None
    cfg = load_config(path, [a for a in argv if a.startswith("--")])
    trainer = Trainer(cfg)
    trainer.fit()
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
