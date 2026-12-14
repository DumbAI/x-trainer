"""Every GTP / EGTP / EP layout and every scheduling policy must train exactly the same model as one GPU.

Runs tests/dist/parity_run.py under torchrun (fp32 compute so differences are reduction-order only) and
compares per-step losses, gradient norms and the final consolidated weights with a single-GPU reference.
Artifacts land in output/tests/parity/.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "tests" / "parity"
NGPU = torch.cuda.device_count()
pytestmark = pytest.mark.skipif(NGPU < 8, reason="needs 8 GPUs")

COMMON = ["--train.steps=4", "--train.global_batch=16", "--train.micro_batch=2", "--data.seq_len=128",
          "--parallel.compute_dtype=fp32", "--optim.lr=3e-3", "--optim.warmup_steps=1", "--optim.grad_clip=1.0"]


@pytest.fixture(scope="session")
def data_dir():
    d = OUT / "synthetic_data"
    if not (d / "manifest.json").exists():
        (d / "tokens").mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(0)
        files = []
        for i, n in enumerate([30_000, 50_000, 20_000]):  # several files: sequences straddle boundaries
            rng.integers(0, 1000, n, dtype=np.uint32).tofile(d / "tokens" / f"{i}.bin")
            files.append([f"tokens/{i}.bin", n])
        (d / "manifest.json").write_text(json.dumps({"eos_id": 0, "train": files, "val": files[:1]}))
    return d


def run(name: str, nproc: int, args: list[str], data: Path, script: str = "parity_run.py") -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{name}.pt"
    cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc-per-node={nproc}", "--master-port=29511",
           str(ROOT / "tests" / "dist" / script), str(out), f"--data.path={data}",
           f"--train.out_dir={OUT / 'runs'}", f"--train.run_name={name}", *COMMON, *args]
    env = {**os.environ, "PYTHONPATH": str(ROOT), "OMP_NUM_THREADS": "1"}
    log = OUT / f"{name}.log"
    with open(log, "w") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, timeout=900)
    assert r.returncode == 0, f"{name} failed, see {log}:\n" + log.read_text()[-3000:]
    return torch.load(out, weights_only=False)


W_TOL = 3e-4  # see compare()


def compare(ref: dict, got: dict, loss_tol=1e-4, w_tol=W_TOL, rel=False):
    """Losses and grad norms must match to fp32 reduction-order noise. Weights are allowed 10% of one lr step
    (3e-3): Adam's first update g / (|g| + eps) amplifies that noise for the few elements whose gradient is
    near eps. A wrong gradient moves the loss and most elements instead.
    rel=True compares weights by relative Frobenius error: with lossy (bf16) reductions Adam can move a
    rarely-updated element by a full lr step in either direction, so max-abs is the wrong metric there."""
    np.testing.assert_allclose(got["losses"], ref["losses"], rtol=loss_tol, atol=loss_tol)
    np.testing.assert_allclose(got["gnorms"], ref["gnorms"], rtol=10 * loss_tol, atol=10 * loss_tol)
    assert ref["state"].keys() == got["state"].keys()
    for k, v in ref["state"].items():
        d = got["state"][k] - v
        err = (d.norm() / v.norm()).item() if rel else d.abs().max().item()
        assert err < w_tol, f"{k}: {'rel fro' if rel else 'max abs'} diff {err}"


DENSE = ["--model.preset=tiny"]
DENSE_CASES = {
    "gtp8": ["--parallel.dense_r=8"],
    "gtp4_rep2": ["--parallel.dense_r=4"],
    "gtp2_rep4": ["--parallel.dense_r=2"],
    "ddp": ["--parallel.dense_r=1"],
    "gtp8_align32_padding": ["--parallel.dense_r=8", "--parallel.align=32"],
    "gtp8_selective_replication": ["--parallel.dense_r=8", "--parallel.replicate_numel=40000"],
    "gtp8_no_prefetch": ["--parallel.dense_r=8", "--parallel.prefetch=false"],
    "gtp8_no_consumer_waits": ["--parallel.dense_r=8", "--parallel.consumer_waits=false"],
    "gtp8_lookahead2": ["--parallel.dense_r=8", "--parallel.lookahead=2"],
    "gtp8_block_granularity": ["--parallel.dense_r=8", "--parallel.granularity=block"],
    "gtp8_recompute": ["--parallel.dense_r=8", "--parallel.recompute=true"],
    "gtp8_bf16_reduce": ["--parallel.dense_r=8", "--parallel.grad_reduce_dtype=bf16"],
    "gtp8_copy_engine": ["--parallel.dense_r=8", "--parallel.gather_impl=copy_engine"],
    "gtp4_rep2_copy_engine": ["--parallel.dense_r=4", "--parallel.gather_impl=copy_engine", "--parallel.lookahead=2"],
    "gtp8_align32_copy_engine": ["--parallel.dense_r=8", "--parallel.align=32", "--parallel.gather_impl=copy_engine"],
    "gtp8_copy_engine_bf16_reduce": ["--parallel.dense_r=8", "--parallel.gather_impl=copy_engine",
                                     "--parallel.grad_reduce_dtype=bf16"],
}
MOE = ["--model.preset=tiny-moe"]
MOE_CASES = {
    "moe_gtp8_ep8": ["--parallel.dense_r=8", "--parallel.ep=8"],
    "moe_gtp8_ep4_egtp2": ["--parallel.dense_r=8", "--parallel.ep=4", "--parallel.expert_r=2"],
    "moe_gtp4_ep2_egtp4": ["--parallel.dense_r=4", "--parallel.ep=2", "--parallel.expert_r=4"],
    "moe_gtp8_ep1_egtp8": ["--parallel.dense_r=8", "--parallel.ep=1", "--parallel.expert_r=8"],
    "moe_gtp8_ep2_egtp2_rep2": ["--parallel.dense_r=8", "--parallel.ep=2", "--parallel.expert_r=2"],
    "moe_ep4_egtp2_no_c1c2c3": ["--parallel.dense_r=8", "--parallel.ep=4", "--parallel.expert_r=2",
                                "--parallel.separate_expert_chains=false", "--parallel.consumer_waits=false",
                                "--parallel.coalesce_experts=false"],
    "moe_ep4_egtp2_align32": ["--parallel.dense_r=8", "--parallel.ep=4", "--parallel.expert_r=2",
                              "--parallel.align=32"],
    "moe_ep4_egtp2_block_recompute": ["--parallel.dense_r=8", "--parallel.ep=4", "--parallel.expert_r=2",
                                      "--parallel.granularity=block", "--parallel.recompute=true"],
    "moe_ep4_egtp2_recompute": ["--parallel.dense_r=8", "--parallel.ep=4", "--parallel.expert_r=2",
                                "--parallel.recompute=true"],
    "moe_ep4_egtp2_copy_engine": ["--parallel.dense_r=8", "--parallel.ep=4", "--parallel.expert_r=2",
                                  "--parallel.gather_impl=copy_engine"],
}


@pytest.fixture(scope="session")
def dense_ref(data_dir):
    return run("ref_dense_1gpu", 1, DENSE + ["--parallel.dense_r=1"], data_dir)


@pytest.fixture(scope="session")
def moe_ref(data_dir):
    return run("ref_moe_1gpu", 1, MOE + ["--parallel.dense_r=1"], data_dir)


@pytest.mark.parametrize("name", list(DENSE_CASES))
def test_dense_parity(name, dense_ref, data_dir):
    got = run(name, 8, DENSE + DENSE_CASES[name], data_dir)
    if "bf16" in name:
        compare(dense_ref, got, loss_tol=1e-3, w_tol=3e-2, rel=True)  # bf16 sums: ~1% after 4 big-lr steps
    else:
        compare(dense_ref, got)


MUON = ["--optim.name=muon", "--optim.lr=2e-3"]
MUON_CASES = {
    "muon_dup_gtp8": DENSE + ["--parallel.dense_r=8", "--optim.muon_mode=duplicated"],
    "muon_layer_sharded_gtp8": DENSE + ["--parallel.dense_r=8", "--optim.muon_mode=layer_sharded"],
    "muon_layer_sharded_gtp4_align32": DENSE + ["--parallel.dense_r=4", "--parallel.align=32",
                                                "--optim.muon_mode=layer_sharded"],
}


@pytest.fixture(scope="session")
def muon_ref(data_dir):
    return run("ref_muon_1gpu", 1, DENSE + MUON + ["--parallel.dense_r=1"], data_dir)


@pytest.mark.parametrize("name", list(MUON_CASES))
def test_muon_parity(name, muon_ref, data_dir):
    # Newton-Schulz runs in bf16, so reduction-order noise in its input can flip bf16 roundings.
    compare(muon_ref, run(name, 8, MUON + MUON_CASES[name], data_dir), loss_tol=1e-3, w_tol=1e-2, rel=True)


def test_moe_muon_layer_sharded(data_dir):
    ref = run("ref_moe_muon_1gpu", 1, MOE + MUON + ["--parallel.dense_r=1"], data_dir)
    got = run("moe_muon_layer_sharded_ep4_egtp2", 8, MOE + MUON + [
        "--parallel.dense_r=8", "--parallel.ep=4", "--parallel.expert_r=2", "--optim.muon_mode=layer_sharded"],
        data_dir)
    compare(ref, got, loss_tol=1e-3, w_tol=1e-2, rel=True)


@pytest.mark.parametrize("name", list(MOE_CASES))
def test_moe_parity(name, moe_ref, data_dir):
    compare(moe_ref, run(name, 8, MOE + MOE_CASES[name], data_dir))


def test_checkpoint_reshard(dense_ref, data_dir):
    """Save at step 2 under GTP8 with padding, resume under GTP2 x replica 4: must equal the straight run."""
    ck = OUT / "ckpt_gtp8_step2"
    run("ckpt_save_gtp8", 8, DENSE + ["--parallel.dense_r=8", "--parallel.align=32", f"--save_at=2:{ck}"],
        data_dir)
    got = run("ckpt_resume_gtp2", 8, DENSE + ["--parallel.dense_r=2", f"--load_from={ck}"], data_dir)
    np.testing.assert_allclose(got["losses"], dense_ref["losses"][2:], rtol=1e-4, atol=1e-4)
    for k, v in dense_ref["state"].items():
        assert (got["state"][k] - v).abs().max().item() < W_TOL, k


def test_moe_checkpoint_reshard(moe_ref, data_dir):
    """Save under EP8 (coalesced), resume under EP2 x EGTP4 with per-expert (uncoalesced) weights."""
    ck = OUT / "ckpt_moe_ep8_step2"
    run("ckpt_save_moe_ep8", 8, MOE + ["--parallel.dense_r=8", "--parallel.ep=8", f"--save_at=2:{ck}"], data_dir)
    got = run("ckpt_resume_moe_ep2_egtp4", 8, MOE + ["--parallel.dense_r=4", "--parallel.ep=2",
                                                    "--parallel.expert_r=4", "--parallel.coalesce_experts=false",
                                                    f"--load_from={ck}"], data_dir)
    np.testing.assert_allclose(got["losses"], moe_ref["losses"][2:], rtol=1e-4, atol=1e-4)
    for k, v in moe_ref["state"].items():
        assert (got["state"][k] - v).abs().max().item() < W_TOL, k
