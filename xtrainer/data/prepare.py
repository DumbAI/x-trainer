"""Download a HF parquet text dataset (default: FineWeb-Edu sample-10BT) and tokenize it into flat
uint32 token files that `xtrainer.data.loader` memory-maps.

Parquet files are downloaded in parallel, in order, and each is tokenized as soon as it lands, so tokenizing
overlaps the download. Everything is resumable: finished files are neither downloaded nor tokenized again.

Output layout (under --out):
    raw/<repo path>.parquet         downloaded parquet files
    tokens/<repo path>_<rg>.bin     uint32 tokens of row groups [rg, rg + --rg-per-shard) of one parquet file,
                                    documents joined by EOS
    manifest.json                   {"tokenizer", "eos_id", "revision", "train": [[file, n_tokens], ...], "val": [...]}

Usage:
    python -m xtrainer.data.prepare --out /scratch-nvme/x-trainer-data/fineweb-edu-10BT-qwen3
    python -m xtrainer.data.prepare --pattern 'data/*/*.parquet' --out /scratch-nvme/x-trainer-data/fineweb-edu-qwen3
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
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


def _tokenize_shard(job):
    parquet_path, row_groups, out_path, text_col = job
    if not os.path.exists(out_path):
        pf = pq.ParquetFile(parquet_path)
        tmp = out_path + ".tmp"
        with open(tmp, "wb") as fh:
            for rg in row_groups:  # one row group at a time keeps worker memory small
                texts = pf.read_row_group(rg, columns=[text_col]).column(text_col).to_pylist()
                ids = []
                for enc in _tok.encode_batch(texts, add_special_tokens=False):
                    ids.extend(enc.ids)
                    ids.append(_eos)
                np.asarray(ids, dtype=np.uint32).tofile(fh)
        os.replace(tmp, out_path)  # atomic: a crashed run never leaves a truncated shard behind
    return out_path, os.path.getsize(out_path) // 4


def _shard_jobs(args, files: list[str], revision: str, out: Path):
    """Tokenization jobs in file order. Files download `--download-workers` at a time in that same order;
    a file's jobs are yielded once it is on disk."""
    from huggingface_hub import hf_hub_download

    ex = ThreadPoolExecutor(args.download_workers)
    try:
        futures = [ex.submit(hf_hub_download, args.repo, f, repo_type="dataset", revision=revision,
                             local_dir=out / "raw") for f in files]
        for f, fut in zip(files, futures):
            path = fut.result()
            n_rg = pq.ParquetFile(path).num_row_groups
            stem = out / "tokens" / f.removesuffix(".parquet")
            stem.parent.mkdir(parents=True, exist_ok=True)
            for rg in range(0, n_rg, args.rg_per_shard):
                yield path, range(rg, min(rg + args.rg_per_shard, n_rg)), f"{stem}_{rg:04d}.bin", args.text_col
    finally:
        ex.shutdown(wait=False, cancel_futures=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--revision", default="main", help="resolved to a commit sha, recorded in the manifest")
    p.add_argument("--pattern", default="sample/10BT/*.parquet")
    p.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B", help="HF repo holding tokenizer.json")
    p.add_argument("--eos", default="<|endoftext|>")
    p.add_argument("--text-col", default="text")
    p.add_argument("--out", default=f"{DEFAULT_DATA_DIR}/fineweb-edu-10BT-qwen3")
    p.add_argument("--val-tokens", type=int, default=20_000_000)
    p.add_argument("--rg-per-shard", type=int, default=64,
                   help="parquet row groups (~1M tokens each for FineWeb-Edu) per token file")
    p.add_argument("--workers", type=int, default=min(128, os.cpu_count() or 8))
    p.add_argument("--download-workers", type=int, default=16)
    p.add_argument("--max-files", type=int, default=0, help="debug: only use the first N parquet files")
    args = p.parse_args()

    from huggingface_hub import HfApi, hf_hub_download
    from tokenizers import Tokenizer

    out = Path(args.out)
    t0 = time.time()
    api = HfApi()
    revision = api.dataset_info(args.repo, revision=args.revision).sha
    files = sorted(f for f in api.list_repo_files(args.repo, repo_type="dataset", revision=revision)
                   if fnmatch.fnmatch(f, args.pattern))
    if args.max_files:
        files = files[: args.max_files]
    assert files, f"no files in {args.repo}@{revision} match {args.pattern}"

    tok_file = hf_hub_download(args.tokenizer, "tokenizer.json")
    eos_id = Tokenizer.from_file(tok_file).token_to_id(args.eos)
    assert eos_id is not None, f"tokenizer has no {args.eos}"
    print(f"[prepare] {len(files)} parquet files in {args.repo}@{revision[:10]}; downloading with "
          f"{args.download_workers} threads, tokenizing with {args.workers} workers", flush=True)

    results = []
    with Pool(args.workers, initializer=_init_worker, initargs=(tok_file, eos_id)) as pool:
        jobs = _shard_jobs(args, files, revision, out)
        for i, r in enumerate(pool.imap(_tokenize_shard, jobs, chunksize=1)):
            results.append(r)
            if (i + 1) % 100 == 0:
                n = sum(x[1] for x in results)
                print(f"[prepare] {i + 1} shards, {n / 1e9:.2f}B tokens, {time.time() - t0:.0f}s, "
                      f"at {os.path.relpath(r[0], out / 'tokens')}", flush=True)

    # Hold out shards from the END of the stream as validation.
    val, n_val = [], 0
    while results and n_val < args.val_tokens:
        path, n = results.pop()
        val.insert(0, [os.path.relpath(path, out), n])
        n_val += n
    train = [[os.path.relpath(p, out), n] for p, n in results]
    manifest = {"repo": args.repo, "revision": revision, "pattern": args.pattern, "tokenizer": args.tokenizer,
                "eos_id": eos_id, "dtype": "uint32", "train": train, "val": val,
                "train_tokens": sum(n for _, n in train), "val_tokens": n_val}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"[prepare] done: {len(train)} train shards, {manifest['train_tokens'] / 1e9:.2f}B tokens, val "
          f"{n_val / 1e6:.1f}M tokens -> {out / 'manifest.json'} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
