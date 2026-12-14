"""Download a HF parquet text dataset (default: FineWeb-Edu sample-10BT) and tokenize it into flat
uint32 token files that `xtrainer.data.loader` memory-maps.

Output layout (under --out):
    raw/...                     downloaded parquet files
    tokens/<file>_<rg>.bin      uint32 tokens of one parquet row group, documents joined by EOS
    manifest.json               {"tokenizer", "eos_id", "train": [[file, n_tokens], ...], "val": [...]}

Usage:
    python -m xtrainer.data.prepare --out /scratch-nvme/x-trainer-data/fineweb-edu-10BT-qwen3
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

DEFAULT_DATA_DIR = os.environ.get("XT_DATA_DIR", "/scratch-nvme/x-trainer-data")

_tok = None
_eos = None


def _init_worker(tokenizer_file: str, eos_id: int):
    os.environ["RAYON_NUM_THREADS"] = "1"  # one tokenizer thread per process; we parallelize over processes
    from tokenizers import Tokenizer

    global _tok, _eos
    _tok = Tokenizer.from_file(tokenizer_file)
    _eos = eos_id


def _tokenize_row_group(job):
    parquet_path, rg, out_path, text_col = job
    if os.path.exists(out_path):
        return out_path, os.path.getsize(out_path) // 4
    texts = pq.ParquetFile(parquet_path).read_row_group(rg, columns=[text_col]).column(text_col).to_pylist()
    ids = []
    for enc in _tok.encode_batch(texts, add_special_tokens=False):
        ids.extend(enc.ids)
        ids.append(_eos)
    arr = np.asarray(ids, dtype=np.uint32)
    tmp = out_path + ".tmp"
    arr.tofile(tmp)
    os.replace(tmp, out_path)  # atomic: a crashed run never leaves a truncated shard behind
    return out_path, len(arr)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--pattern", default="sample/10BT/*.parquet")
    p.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B", help="HF repo holding tokenizer.json")
    p.add_argument("--eos", default="<|endoftext|>")
    p.add_argument("--text-col", default="text")
    p.add_argument("--out", default=f"{DEFAULT_DATA_DIR}/fineweb-edu-10BT-qwen3")
    p.add_argument("--val-tokens", type=int, default=20_000_000)
    p.add_argument("--workers", type=int, default=min(128, os.cpu_count() or 8))
    p.add_argument("--max-files", type=int, default=0, help="debug: only use the first N parquet files")
    args = p.parse_args()

    from huggingface_hub import hf_hub_download, snapshot_download
    from tokenizers import Tokenizer

    out = Path(args.out)
    (out / "tokens").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    raw = Path(snapshot_download(args.repo, repo_type="dataset", allow_patterns=[args.pattern],
                                 local_dir=out / "raw", max_workers=16))
    files = sorted(raw.glob(args.pattern))
    if args.max_files:
        files = files[: args.max_files]
    print(f"[prepare] {len(files)} parquet files ready in {time.time() - t0:.0f}s", flush=True)

    tok_file = hf_hub_download(args.tokenizer, "tokenizer.json")
    eos_id = Tokenizer.from_file(tok_file).token_to_id(args.eos)
    assert eos_id is not None, f"tokenizer has no {args.eos}"

    jobs = []
    for f in files:
        for rg in range(pq.ParquetFile(f).num_row_groups):
            jobs.append((str(f), rg, str(out / "tokens" / f"{f.stem}_{rg:04d}.bin"), args.text_col))
    print(f"[prepare] tokenizing {len(jobs)} row groups with {args.workers} workers", flush=True)

    results = []
    with Pool(args.workers, initializer=_init_worker, initargs=(tok_file, eos_id)) as pool:
        for i, r in enumerate(pool.imap(_tokenize_row_group, jobs, chunksize=1)):
            results.append(r)
            if (i + 1) % 100 == 0 or i + 1 == len(jobs):
                n = sum(x[1] for x in results)
                print(f"[prepare] {i + 1}/{len(jobs)} row groups, {n / 1e9:.2f}B tokens, "
                      f"{time.time() - t0:.0f}s", flush=True)

    # Hold out row groups from the END of the stream as validation.
    val, n_val = [], 0
    while results and n_val < args.val_tokens:
        path, n = results.pop()
        val.insert(0, [os.path.relpath(path, out), n])
        n_val += n
    train = [[os.path.relpath(p, out), n] for p, n in results]
    manifest = {"repo": args.repo, "pattern": args.pattern, "tokenizer": args.tokenizer, "eos_id": eos_id,
                "dtype": "uint32", "train": train, "val": val,
                "train_tokens": sum(n for _, n in train), "val_tokens": n_val}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"[prepare] done: train {manifest['train_tokens'] / 1e9:.2f}B tokens, val {n_val / 1e6:.1f}M tokens "
          f"-> {out / 'manifest.json'} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
