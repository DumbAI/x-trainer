"""Plot a run's loss curve and MFU from its metrics.jsonl (three panels, one y-axis each).

    python scripts/plot_run.py output/runs/<run> [--out path.png]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TRAIN, VAL = "#257de0", "#f47230"                    # categorical slots 1-2 (validated pair)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def load(run: Path):
    recs = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines() if line.strip()]
    train = [r for r in recs if "loss" in r]
    val = [r for r in recs if "val_loss" in r]
    return train, val


def ema(xs, beta=0.95):
    out, m = [], None
    for x in xs:
        m = x if m is None else beta * m + (1 - beta) * x
        out.append(m)
    return out


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=TEXT, pad=8)
    ax.set_xlabel("training tokens (billions)", color=TEXT2, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8)


def main():
    argv = sys.argv[1:]
    out = Path(argv[argv.index("--out") + 1]) if "--out" in argv else None
    run = Path([a for a in argv if not a.startswith("--") and (out is None or Path(a) != out)][0])
    out = out or run / "curves.png"
    train, val = load(run)
    steady = [r for r in train if r["step"] > 1]              # step 1 includes compilation / warmup
    fig, (ax0, axv, ax1) = plt.subplots(1, 3, figsize=(18, 4.4), dpi=150)

    tok = [r["tokens"] / 1e9 for r in train]
    loss = [r["loss"] for r in train]
    ax0.plot(tok, loss, color=TRAIN, linewidth=1, alpha=0.25, label="train (per step)")
    ax0.plot(tok, ema(loss), color=TRAIN, linewidth=2, label="train (EMA 0.95)")
    if val:
        vt, vl = [r["tokens"] / 1e9 for r in val], [r["val_loss"] for r in val]
        ax0.plot(vt, vl, color=VAL, linewidth=2, marker="o", markersize=5, label="validation (1M tokens)")
        ax0.annotate(f"val {vl[0]:.3f}", (vt[0], vl[0]), color=TEXT, fontsize=8, xytext=(6, 6),
                     textcoords="offset points")
        if len(val) > 1:
            ax0.annotate(f"val {vl[-1]:.3f}", (vt[-1], vl[-1]), color=TEXT, fontsize=8, xytext=(0, -14),
                         textcoords="offset points", ha="right")
    every = loss + ([r["val_loss"] for r in val] if val else [])
    lo = min(every)
    ax0.set_ylim(lo - 0.05, min(max(every) + 0.03, lo + 0.6))  # cap so a re-warm spike doesn't flatten the curve
    ax0.set_ylabel("cross-entropy (nats / token)", color=TEXT2, fontsize=9)
    ax0.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="lower left")
    style(ax0, "Loss")

    if val:  # validation alone on its own scale: continued-pretraining gains are small next to batch noise
        axv.plot(vt, vl, color=VAL, linewidth=2, marker="o", markersize=5)
        for i in sorted({0, len(vl) - 1}):
            axv.annotate(f"{vl[i]:.4f}", (vt[i], vl[i]), color=TEXT, fontsize=8, ha="left" if i == 0 else "right",
                         xytext=(6 if i == 0 else -6, 6), textcoords="offset points")
        pad = max(1e-3, 0.15 * (max(vl) - min(vl)))
        axv.set_ylim(min(vl) - pad, max(vl) + pad)
        axv.set_ylabel("cross-entropy (nats / token)", color=TEXT2, fontsize=9)
        style(axv, f"Validation loss: {vl[0]:.3f} → {vl[-1]:.3f} ({vl[-1] - vl[0]:+.3f})")

    if steady:
        st = [r["tokens"] / 1e9 for r in steady]
        mfu = [100 * r["mfu"] for r in steady]
        ax1.plot(st, mfu, color=TRAIN, linewidth=1.5)
        mean_mfu = sum(mfu) / len(mfu)
        tps = sum(r["tokens_per_s_per_gpu"] for r in steady) / len(steady)
        tf = sum(r["tflops_per_gpu"] for r in steady) / len(steady)
        ax1.axhline(mean_mfu, color=TEXT2, linewidth=1, linestyle="--")
        summary = f" — mean {mean_mfu:.1f}% ({tf:.0f} TFLOP/s, {tps:,.0f} tok/s per GPU)"
        ax1.set_ylim(0, max(mfu) * 1.25)
    ax1.set_ylabel("MFU (% of 989 TFLOP/s dense bf16)", color=TEXT2, fontsize=9)
    style(ax1, "MFU, 8x H100" + (summary if steady else ""))

    fig.suptitle(run.name, x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
