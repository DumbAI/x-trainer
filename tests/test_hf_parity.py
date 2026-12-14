"""Our Qwen3 / Qwen3-MoE implementation must reproduce HF transformers logits (single GPU, fp32)."""
import dataclasses
import glob
import os

import pytest
import torch

from xtrainer.config import ModelConfig, ParallelConfig
from xtrainer.dist.gtp import Runtime
from xtrainer.dist.mesh import build_mesh, init_distributed
from xtrainer.model.qwen3 import PRESETS, Transformer, load_hf_state_dict

transformers = pytest.importorskip("transformers")


def _ours(preset: str, sd, **over):
    init_distributed()
    cfg = ModelConfig(**{**PRESETS[preset], **over})
    rt = Runtime(build_mesh(1), ParallelConfig(dense_r=1, compute_dtype="fp32"))
    model = Transformer(cfg, rt)
    load_hf_state_dict(model, sd)
    return model


def _hf_config(preset: dict):
    cfg = {**dataclasses.asdict(ModelConfig()), **preset}
    common = dict(vocab_size=cfg["vocab_size"], hidden_size=cfg["hidden"], num_hidden_layers=cfg["n_layers"],
                  num_attention_heads=cfg["n_heads"], num_key_value_heads=cfg["n_kv_heads"],
                  head_dim=cfg["head_dim"], rope_theta=cfg["rope_theta"], rms_norm_eps=cfg["norm_eps"],
                  tie_word_embeddings=cfg["tie_embeddings"], max_position_embeddings=4096)
    if cfg["n_experts"]:
        return transformers.Qwen3MoeConfig(**common, num_experts=cfg["n_experts"],
                                           num_experts_per_tok=cfg["top_k"],
                                           moe_intermediate_size=cfg["moe_ffn_hidden"],
                                           norm_topk_prob=cfg["norm_topk_prob"], decoder_sparse_step=1,
                                           intermediate_size=cfg["ffn_hidden"])
    return transformers.Qwen3Config(**common, intermediate_size=cfg["ffn_hidden"])


@pytest.mark.parametrize("preset", ["tiny", "tiny-moe"])
def test_tiny_random_matches_hf(preset):
    torch.manual_seed(0)
    hf_cfg = _hf_config(PRESETS[preset])
    cls = transformers.Qwen3MoeForCausalLM if PRESETS[preset]["n_experts"] else transformers.Qwen3ForCausalLM
    hf = cls(hf_cfg).cuda().float().eval()
    with torch.no_grad():  # HF zero-inits some params (e.g. router); randomize everything for a real check
        for p in hf.parameters():
            if p.dim() > 1:
                p.normal_(0, 0.05)
    ids = torch.randint(0, hf_cfg.vocab_size, (2, 64), device="cuda")
    ref = hf(ids).logits.float()
    out = _ours(preset, hf.state_dict()).logits(ids)
    assert (out - ref).abs().max().item() < 1e-3, (out - ref).abs().max().item()


def test_qwen3_0p6b_released_weights_match_hf():
    snap = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/*/"))
    if not snap:
        pytest.skip("Qwen3-0.6B not in HF cache")
    from safetensors.torch import load_file

    sd = load_file(os.path.join(snap[0], "model.safetensors"))
    hf = transformers.Qwen3ForCausalLM.from_pretrained(snap[0], torch_dtype=torch.float32).cuda().eval()
    ids = torch.randint(0, 150000, (2, 128), device="cuda")
    ref = hf(ids).logits.float()
    out = _ours("qwen3-0.6b", sd).logits(ids)
    err = (out - ref).abs().max().item()
    assert err < 2e-2, err  # fp32 end-to-end through 28 layers
    assert (out.argmax(-1) == ref.argmax(-1)).float().mean() > 0.99
