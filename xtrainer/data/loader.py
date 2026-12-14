"""Memory-mapped token stream -> deterministic, resumable batches of packed fixed-length sequences.

Sequence i covers tokens [i*L, i*L + L + 1) of the concatenated stream (inputs = first L, targets = last L).
Global batch of step s = sequences perm[s*G : (s+1)*G]; microbatch m on rank r takes the slice
[(m*world + r)*mb, +mb). The global batch is therefore identical for every parallel layout, which is what
makes cross-layout parity tests (and resuming under different degrees) meaningful.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


class TokenStream:
    def __init__(self, root: str, split: str = "train"):
        root_p = Path(root)
        manifest = json.loads((root_p / "manifest.json").read_text())
        self.eos_id = manifest["eos_id"]
        files = manifest[split]
        self.arrays = [np.memmap(root_p / f, dtype=np.uint32, mode="r") for f, _ in files]
        self.offsets = np.cumsum([0] + [len(a) for a in self.arrays])
        self.total = int(self.offsets[-1])

    def read(self, start: int, n: int) -> np.ndarray:
        out = np.empty(n, dtype=np.int64)
        filled = 0
        f = int(np.searchsorted(self.offsets, start, side="right")) - 1
        while filled < n:
            a = self.arrays[f]
            lo = start + filled - int(self.offsets[f])
            take = min(n - filled, len(a) - lo)
            out[filled: filled + take] = a[lo: lo + take]
            filled += take
            f += 1
        return out


class Batches:
    def __init__(self, stream: TokenStream, seq_len: int, micro_batch: int, world: int, rank: int,
                 global_batch: int | None = None, seed: int = 0, shuffle: bool = True, device="cuda"):
        self.s, self.L, self.mb = stream, seq_len, micro_batch
        self.world, self.rank, self.seed, self.shuffle = world, rank, seed, shuffle
        self.G = global_batch or micro_batch * world
        assert self.G % (micro_batch * world) == 0, "global_batch must be a multiple of micro_batch * world"
        self.accum = self.G // (micro_batch * world)
        self.n_seq = (stream.total - 1) // seq_len
        self.device = device
        self._perm_epoch, self._perm = -1, None

    def _seq_index(self, g: int) -> int:
        if not self.shuffle:
            return g % self.n_seq
        epoch, i = divmod(g, self.n_seq)
        if epoch != self._perm_epoch:
            self._perm = np.random.default_rng(self.seed + epoch).permutation(self.n_seq)
            self._perm_epoch = epoch
        return int(self._perm[i])

    def get(self, step: int, micro: int) -> tuple[torch.Tensor, torch.Tensor]:
        first = step * self.G + (micro * self.world + self.rank) * self.mb
        rows = [self.s.read(self._seq_index(first + j) * self.L, self.L + 1) for j in range(self.mb)]
        t = torch.from_numpy(np.stack(rows)).pin_memory().to(self.device, non_blocking=True)
        return t[:, :-1], t[:, 1:]
