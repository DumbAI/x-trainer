"""torchrun target: train a few steps under a given parallel layout and dump losses + consolidated weights.

    torchrun --nproc-per-node 8 tests/dist/parity_run.py OUT.pt --model.preset=tiny --parallel.dense_r=8 ...
"""
import sys

import torch
import torch.distributed as dist

from xtrainer.checkpoint import full_state_dict, load_checkpoint, save_checkpoint
from xtrainer.config import load_config
from xtrainer.train import Trainer, all_mean


def main():
    out = sys.argv[1]
    args = sys.argv[2:]
    save_at = [a for a in args if a.startswith("--save_at=")]
    load_from = [a for a in args if a.startswith("--load_from=")]
    args = [a for a in args if not a.startswith(("--save_at=", "--load_from="))]
    cfg = load_config(None, args)
    tr = Trainer(cfg)
    if load_from:  # resume (possibly under a different layout) from a checkpoint
        tr.step = load_checkpoint(load_from[0].split("=", 1)[1], tr.model, tr.opt, tr.mesh)
    losses, gnorms = [], []
    while tr.step < cfg.train.steps:
        m = tr.train_step()
        tr.step += 1
        losses.append(all_mean(m["loss"], tr.world))
        gnorms.append(m["gnorm"].item())
        if save_at and tr.step == int(save_at[0].split("=", 1)[1].split(":")[0]):
            save_checkpoint(save_at[0].split(":", 1)[1], tr.model, tr.opt, tr.mesh, tr.step)
    state = full_state_dict(tr.model, tr.mesh)
    if tr.rank == 0:
        torch.save({"losses": losses, "gnorms": gnorms, "state": {k: v.cpu() for k, v in state.items()},
                    "peak_mem": torch.cuda.max_memory_allocated()}, out)
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
