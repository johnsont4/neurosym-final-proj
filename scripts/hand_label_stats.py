"""Hand-label analysis (paper Table 5): rule logic vs predicates.

    python scripts/hand_label_stats.py [--labels-dir results/v2]

Reads from --labels-dir:
  hand_label_items.csv  uid, pool (source), and the model's rule scores
  hand_labels.jsonl     my labels; the last line per uid wins
  hand_label_text.csv   sentence text and word count, used for the fragment filter
Prints the logic table, predicate AUCs with bootstrap CIs, flagged-pool precision, and
random-pool recall. Needs no GPU and no predicate parquets.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from slop.rules import BASE_RULES, MIN_WORDS

RULES = BASE_RULES + ["slop"]


def load(d):
    last = {}
    for line in open(d / "hand_labels.jsonl"):
        row = json.loads(line)
        last[row["uid"]] = row
    labels = pd.DataFrame(last.values()).set_index("uid")
    items = pd.read_csv(d / "hand_label_items.csv").set_index("uid")
    text = pd.read_csv(d / "hand_label_text.csv").set_index("uid")
    df = items.join(labels[RULES + ["notes"]], rsuffix="_y", how="inner").join(text)
    # Same filter as the paper: plain whitespace word count on the sentence.
    return df[df.text.str.split().str.len() >= MIN_WORDS]


def boot_auc(y, s, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            out.append(roc_auc_score(y[i], s[i]))
    return np.percentile(out, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels-dir", type=Path, default=Path("results/v2"))
    df = load(ap.parse_args().labels_dir)
    yes = {r: df[f"{r}_y"] == "yes" for r in RULES}
    slop = yes["slop"]
    print(f"{len(df)} labeled sentences, {slop.sum()} labeled slop")
    print(df.source.value_counts().to_string(), "\n")

    print("Logic: P(human slop | human rule label)")
    for r in BASE_RULES:
        print(f"  {r:<11} yes {slop[yes[r]].mean():.2f} (n={yes[r].sum()})   no {slop[~yes[r]].mean():.2f}")
    any_rule = yes["redundant"] | yes["restates"] | yes["irrelevant"]
    print(f"  OR of rule labels vs slop label: {(any_rule == slop).mean():.1%} agreement, "
          f"covers {(any_rule & slop).sum()} of {slop.sum()} slop sentences\n")

    print("Predicates: model score vs human label")
    rnd = df.source == "random"
    for r in RULES:
        m = df[f"{r}_y"].isin(["yes", "no"])
        y, s = yes[r][m].to_numpy(), df[r][m].to_numpy()
        lo, hi = boot_auc(y, s)
        line = f"  {r:<11} AUC {roc_auc_score(y, s):.3f} [{lo:.2f}, {hi:.2f}]"
        if r != "slop":
            pool = df.source == f"enriched_{r}"
            flagged = pool & (df[r] > 0.5)
            line += (f"   precision (flagged pool) {yes[r][flagged].sum()}/{flagged.sum()}"
                     f"   recall (random pool) {(yes[r] & rnd & (df[r] > 0.5)).sum()}/{(yes[r] & rnd).sum()}")
        print(line)

    y, s = yes["restates"][rnd], df.restates[rnd]
    th = np.linspace(0.01, 0.9, 90)
    best = th[np.argmax([f1_score(y, s > t) for t in th])]
    print(f"\nRestates in random pool: fires (>.5) on {(s > 0.5).mean():.1%}, human rate {y.mean():.1%}, "
          f"best-F1 threshold {best:.2f}")
    m = df.restates_y.isin(["yes", "no"])
    print(f"Restates AUC without the Transform gate: "
          f"{roc_auc_score(yes['restates'][m], df.restates_ungated[m]):.3f}")


if __name__ == "__main__":
    main()
