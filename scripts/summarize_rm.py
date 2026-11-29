"""Summarize scripts/train_rm.py runs: accuracy vs label budget, plus paired differences.

    python scripts/summarize_rm.py --rm-dir <run-dir>/rm --pairs <run-dir>/pairs.parquet

Writes to --rm-dir: summary.md, curve.csv, paired.csv, curve.png.
Paired differences use per-pair correctness averaged over the seeds both models share,
with a bootstrap over val pairs (the same pairs for both models, so the CI is much
tighter than comparing two unpaired accuracies).
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def correctness(rm_dir, model, budget, seed, val):
    p = pd.read_parquet(rm_dir / "preds" / f"{model}_b{budget}_s{seed}.parquet")
    margin = p.loc[val.rid_1, "r"].to_numpy() - p.loc[val.rid_2, "r"].to_numpy()
    return ((margin > 0) == val.y.to_numpy().astype(bool)).astype(float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rm-dir", required=True, type=Path)
    ap.add_argument("--pairs", required=True, type=Path)
    ap.add_argument("--refs", nargs="+", default=["bt", "length"])
    args = ap.parse_args()
    val = pd.read_parquet(args.pairs).query("split == 'val'").reset_index(drop=True)

    rows = [json.loads(l) for f in sorted(args.rm_dir.glob("results_*.jsonl")) for l in f.open()]
    df = pd.DataFrame(rows)
    if "linear_val_acc" not in df:  # run 1 had no warm start
        df["linear_val_acc"] = np.nan
    df["linear_val_acc"] = df.linear_val_acc.astype(float)
    curve = (df.groupby(["model", "budget", "n_train"])
             .agg(val_acc=("val_acc", "mean"), sd=("val_acc", "std"), seeds=("seed", "count"),
                  theta_only=("val_acc_theta_only", "mean"), linear=("linear_val_acc", "mean"),
                  minutes=("minutes", "mean"))
             .reset_index())

    paired = []
    rng = np.random.default_rng(0)
    for (budget, model), g in df.groupby(["budget", "model"]):
        for ref in args.refs:
            if ref == model:
                continue
            seeds = sorted(set(g.seed) & set(df[(df.model == ref) & (df.budget == budget)].seed))
            if not seeds:
                continue
            d = np.mean([correctness(args.rm_dir, model, budget, s, val)
                         - correctness(args.rm_dir, ref, budget, s, val) for s in seeds], axis=0)
            boot = rng.choice(d, size=(2000, len(d))).mean(axis=1)
            paired.append({"budget": budget, "model": model, "vs": ref, "seeds": len(seeds),
                           "diff": d.mean(), "ci_lo": np.percentile(boot, 2.5), "ci_hi": np.percentile(boot, 97.5)})
    paired = pd.DataFrame(paired)

    fig, ax = plt.subplots(figsize=(5, 3.2))
    for model, g in curve.groupby("model"):
        line = ax.errorbar(g.n_train, g.val_acc, yerr=g.sd.fillna(0), marker="o", ms=3, capsize=2, label=model)
        if g.linear.notna().any():
            ax.plot(g.n_train, g.linear, ls=":", color=line[0].get_color(), label=f"{model} (linear only)")
    ax.set_xscale("log")
    ax.axhline(0.5, color="gray", lw=0.8, ls="--")
    ax.set_xlabel("training pairs")
    ax.set_ylabel("val pairwise accuracy")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(args.rm_dir / "curve.png", dpi=200)

    curve.to_csv(args.rm_dir / "curve.csv", index=False)
    paired.to_csv(args.rm_dir / "paired.csv", index=False)
    md = ["# Reward models vs label budget\n",
          curve.pivot(index="n_train", columns="model", values="val_acc").to_markdown(floatfmt=".3f"), "",
          "## Linear warm-start model alone (no neural training)\n",
          curve.pivot(index="n_train", columns="model", values="linear").dropna(axis=1, how="all").to_markdown(floatfmt=".3f"), "",
          "## r_theta only (feature term dropped at eval)\n",
          curve.pivot(index="n_train", columns="model", values="theta_only").to_markdown(floatfmt=".3f"), "",
          "## Seed std\n", curve.pivot(index="n_train", columns="model", values="sd").to_markdown(floatfmt=".3f"), "",
          "## Paired differences (model - ref)\n", paired.to_markdown(index=False, floatfmt=".3f") if len(paired) else "none", ""]
    (args.rm_dir / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
