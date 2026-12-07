"""CPU job: oracle-feature test and predicate EDA for the final report.

Oracle: swap the rule features for HelpSteer2's human attribute ratings (0-4) in the same
linear Bradley-Terry setup as analyze.py. Verbosity and coherence are the slop-adjacent
ratings, so they bound what a perfect slop detector could add; helpfulness and correctness
are reported only as the dataset ceiling.

EDA: sentence-level score distributions, rule co-firing, position within a response,
response length, transform tasks, and chosen vs rejected.

Run from the repo root: PYTHONPATH=. python scripts/oracle_eda.py --run-dir results/v3/data --out results/v3
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.analyze import RULES, SEED, chosen_rejected, run_models
from slop.data import ATTRIBUTES
from slop.rules import BASE_RULES, response_features, sentence_rules


def oracle_sets():
    L = ["log_words"]
    sets = {
        "length": L,
        "rules_mean+length": [f"{r}_mean" for r in BASE_RULES] + L,
        "rules_sum+length": [f"{r}_sum" for r in BASE_RULES] + L,
    }
    for name, cols in [("verbosity", ["verbosity"]), ("coherence", ["coherence"]),
                       ("verbosity+coherence", ["verbosity", "coherence"]),
                       ("helpfulness", ["helpfulness"]), ("correctness", ["correctness"]),
                       ("all5", ATTRIBUTES)]:
        sets[f"oracle_{name}"] = cols
        sets[f"oracle_{name}+length"] = cols + L
    sets["oracle_verbosity+coherence+rules_mean+length"] = (
        ["verbosity", "coherence"] + [f"{r}_mean" for r in BASE_RULES] + L)
    return sets


def paired_vs(heldout, y, ref="length", n_boot=2000):
    """Accuracy difference vs ref on pooled held-out pairs (OOF train + val), paired bootstrap."""
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    base = (heldout[ref] > 0) == y
    rows = []
    for name, sc in heldout.items():
        d = ((sc > 0) == y).astype(float) - base
        boots = d[idx].mean(axis=1)
        rows.append({"model": name, "heldout_acc": ((sc > 0) == y).mean(), f"delta_vs_{ref}": d.mean(),
                     "ci_lo": np.percentile(boots, 2.5), "ci_hi": np.percentile(boots, 97.5)})
    return pd.DataFrame(rows)


def eda(s, feats, responses, pairs):
    out = {}
    # 1. Sentence-level score distributions.
    q = s[RULES].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).T.add_prefix("q")
    out["eda_score_dist"] = pd.concat([q, pd.DataFrame({
        "mean": s[RULES].mean(), "frac_lt_0.05": (s[RULES] < 0.05).mean(),
        "frac_gt_0.5": (s[RULES] > 0.5).mean(), "frac_gt_0.9": (s[RULES] > 0.9).mean()})], axis=1)
    bins = np.linspace(0, 1, 21)
    out["eda_hist"] = pd.DataFrame({r: np.histogram(s[r], bins=bins)[0] / len(s) for r in RULES},
                                   index=np.round(bins[:-1], 2))
    # 2. Co-firing: sentence-level Spearman between rules, and P(B > .5 | A > .5).
    sp = s[BASE_RULES].rank().corr()
    fire = s[BASE_RULES] > 0.5
    cond = pd.DataFrame({b: [fire.loc[fire[a], b].mean() for a in BASE_RULES] for b in BASE_RULES},
                        index=BASE_RULES)
    out["eda_cofire"] = pd.concat([sp.add_prefix("spearman_"), cond.add_prefix("p_fire_given_")], axis=1)
    # 3. Position within the response (over kept sentences).
    s = s.copy()
    g = s.groupby("response_id").sent_idx
    s["pos"] = g.rank(method="first") - 1
    s["n"] = g.transform("size")
    s["rel_pos"] = np.where(s.n > 1, s.pos / (s.n - 1).clip(lower=1), 0.0)
    s["pos_bin"] = pd.cut(s.rel_pos, [-0.01, 0.0001, 0.2, 0.4, 0.6, 0.8, 0.9999, 1.0],
                          labels=["first", "0-20%", "20-40%", "40-60%", "60-80%", "80-100%", "last"])
    out["eda_position"] = s[s.n >= 3].groupby("pos_bin", observed=True)[RULES].mean().assign(
        n=s[s.n >= 3].groupby("pos_bin", observed=True).size())
    # 4. Response length (quintiles of word count), mean features.
    mcols = [f"{r}_mean" for r in RULES]
    f = feats.join(responses.set_index("response_id")[["transform_task"]])
    f["words"] = np.expm1(f.log_words)
    f["len_q"] = pd.qcut(f.words, 5, labels=[f"Q{i}" for i in range(1, 6)])
    by_len = f.groupby("len_q", observed=True)[mcols + ["n_sentences"]].mean()
    by_len["median_words"] = f.groupby("len_q", observed=True).words.median()
    out["eda_by_length"] = by_len
    # 5. Transform vs not.
    out["eda_by_transform"] = f.groupby("transform_task")[mcols + ["words"]].mean().assign(
        n=f.groupby("transform_task").size())
    # 6. Response-level: fraction with any sentence > .5.
    anyf = (s.groupby("response_id")[RULES].max() > 0.5).reindex(responses.response_id).fillna(False)
    out["eda_response_any"] = anyf.mean().rename("frac_responses_any_gt_0.5").to_frame()
    # 7. Chosen vs rejected, all pairs (train + val).
    cols = mcols + [f"{r}_sum" for r in RULES] + ["log_words"]
    ch, rj = chosen_rejected(pairs, feats[cols])
    d = ch - rj
    out["eda_chosen_rejected"] = pd.DataFrame({
        "chosen_mean": ch.mean(), "rejected_mean": rj.mean(), "mean_diff": d.mean(),
        "frac_chosen_lower": (d < 0).mean(), "frac_tie": (d == 0).mean(), "frac_chosen_higher": (d > 0).mean(),
    })
    # Same, attribute ratings, for context.
    a = responses.set_index("response_id")[ATTRIBUTES]
    cha, rja = chosen_rejected(pairs, a)
    da = cha - rja
    out["eda_chosen_rejected_attrs"] = pd.DataFrame({
        "chosen_mean": cha.mean(), "rejected_mean": rja.mean(), "frac_chosen_lower": (da < 0).mean(),
        "frac_tie": (da == 0).mean(), "frac_chosen_higher": (da > 0).mean()})
    # 8. Basic corpus stats.
    out["eda_corpus"] = pd.DataFrame({
        "value": [len(responses), len(s), s.groupby("response_id").size().median(),
                  f.words.median(), responses.transform_task.mean()]},
        index=["responses", "sentences_kept", "median_sentences_per_response",
               "median_words_per_response", "frac_transform"])
    # Raw per-sentence scores for figures (small enough).
    out["_sentences"] = s[["response_id", "rel_pos", "n"] + RULES]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    pairs = pd.read_parquet(args.run_dir / "pairs.parquet")
    responses = pd.read_parquet(args.run_dir / "responses.parquet")
    sentences = pd.read_parquet(args.run_dir / "sentences.parquet")
    red = pd.read_parquet(args.run_dir / "redundancy_pairs.parquet")
    train = pairs[pairs.split == "train"].reset_index(drop=True)
    val = pairs[pairs.split == "val"].reset_index(drop=True)
    heldout_pairs = pd.concat([train, val], ignore_index=True)

    s = sentence_rules(sentences, red, responses)
    feats = response_features(s, responses)
    feats = feats.join(responses.set_index("response_id")[ATTRIBUTES])

    models, coefs, heldout = run_models(train, val, feats, oracle_sets())
    deltas = paired_vs(heldout, heldout_pairs.y.to_numpy().astype(bool))
    models = models.merge(deltas, on="model")
    models.to_csv(args.out / "oracle_models.csv", index=False)
    coefs.to_csv(args.out / "oracle_coefficients.csv", index=False)

    tables = eda(s, feats, responses, heldout_pairs)
    sent = tables.pop("_sentences")
    sent.to_parquet(args.out / "eda_sentences.parquet")
    for name, df in tables.items():
        df.to_csv(args.out / f"{name}.csv")

    md = lambda df: df.to_markdown(floatfmt=".3f")
    lines = ["# Oracle and EDA\n", "## Oracle models (linear BT)\n", md(models.set_index("model")), ""]
    lines += ["## Oracle coefficients (standardized)\n", md(coefs.pivot(index="model", columns="feature", values="std_coef")), ""]
    for name, df in tables.items():
        lines += [f"## {name}\n", md(df), ""]
    (args.out / "oracle_eda.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
