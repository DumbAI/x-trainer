"""torchrun target: FP8 weight shards gathered in both layouts must equal TE's current-scaling quantization of the
full FP32 weight, after initialization and after one training step (scales are reduced over the weight group).

    torchrun --nproc-per-node 8 tests/dist/fp8_weights_run.py OUT.pt --model.preset=tiny --parallel.fp8=true ...
"""
import sys

import torch
import torch.distributed as dist
import transformer_engine.pytorch  # noqa: F401
import transformer_engine_torch as tex
from transformer_engine.pytorch.tensor.float8_tensor import Float8CurrentScalingQuantizer

from xtrainer.config import load_config
from xtrainer.train import Trainer


def check(rt) -> int:
    te = Float8CurrentScalingQuantizer(tex.DType.kFloat8E4M3, torch.device("cuda"), rowwise=True, columnwise=True)
    n = 0
    for w in rt.weights:
        if not w.fp8:
            continue
        ref = te(w.gather_master().reshape(w.rows, w.cols))
        for layout in ("row", "t"):
            w.prefetch(layout)
            w.wait()
            got = w.view()
            data, ref_data = (got._data, ref._data) if layout == "row" else (got._transpose, ref._transpose)
            assert torch.equal(data, ref_data), (w.name, layout, (data != ref_data).float().mean().item())
            torch.testing.assert_close(got._scale_inv, ref._scale_inv, rtol=0, atol=0)
            w.release()
            n += 1
    return n


def main():
    out, args = sys.argv[1], sys.argv[2:]
    tr = Trainer(load_config(None, args))
    n = check(tr.rt)
    tr.train_step()
    tr.step += 1
    n += check(tr.rt)
    if tr.rank == 0:
        torch.save({"checked": n}, out)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
