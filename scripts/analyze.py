"""CPU job: rule features, rules-only / length-only Bradley-Terry fits, and analyses.

Reads the cached predicate scores in --run-dir and writes to --run-dir/results/:
  summary.md             everything below as markdown tables
  metrics.json           headline accuracies
  models.csv, coefficients.csv, ablations.csv, by_strength.csv, verbosity_split.csv,
  correlations.csv, disagreement_profile.csv, rule_stats.csv
  qualitative.md         top-scoring sentences per rule
  hand_label_sample.csv  100 random sentences with blank label columns
  hand_label_scores.csv  rule scores for that sample (kept separate so labeling is blind)

"Held-out" analyses pool 5-fold out-of-fold predictions on train with predictions on val.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from slop.data import ATTRIBUTES
from slop.rules import BASE_RULES, MIN_WORDS, response_features, sentence_rules

RULES = BASE_RULES + ["slop"]
SEED = 0


def feature_sets(rules=BASE_RULES):
    """Slop is kept out of the multi-rule sets: it is a function of the base rules, and
    including it makes their coefficients uninterpretable. It gets its own models."""
    sets = {"length": ["log_words"]}
    for agg in ["sum", "mean"]:
        cols = [f"{r}_{agg}" for r in rules]
        sets[f"rules_{agg}"] = cols
        sets[f"rules_{agg}+length"] = cols + ["log_words"]
    for single in ["redundant", "slop"]:
        for agg in ["sum", "mean"]:
            sets[f"{single}_{agg}+length"] = [f"{single}_{agg}", "log_words"]
    return sets


class BTLinear:
    """Bradley-Terry with r(x) = w^T f(x): logistic regression on f(x_1) - f(x_2), no intercept."""

    def fit(self, X, y):
        self.scaler = StandardScaler(with_mean=False).fit(X)
        Xs = self.scaler.transform(X)
        # Mirrored copies make the fit exactly antisymmetric in the pair order.
        self.lr = LogisticRegression(fit_intercept=False, max_iter=1000)
        self.lr.fit(np.vstack([Xs, -Xs]), np.concatenate([y, 1 - y]))
        return self

    def decision(self, X):
        return self.scaler.transform(X) @ self.lr.coef_[0]


def pair_diffs(pairs, feats, cols):
    return feats.loc[pairs.rid_1, cols].to_numpy() - feats.loc[pairs.rid_2, cols].to_numpy()


def bootstrap_ci(correct, n_boot=1000):
    rng = np.random.default_rng(SEED)
    accs = rng.choice(correct, size=(n_boot, len(correct))).mean(axis=1)
    return np.percentile(accs, [2.5, 97.5])


def fit_eval(train, val, feats, cols):
    """Returns (final model, out-of-fold scores on train, scores on val)."""
    X_tr, X_va = pair_diffs(train, feats, cols), pair_diffs(val, feats, cols)
    y_tr = train.y.to_numpy()
    oof = np.empty(len(y_tr))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X_tr, y_tr):
        oof[te] = BTLinear().fit(X_tr[tr], y_tr[tr]).decision(X_tr[te])
    model = BTLinear().fit(X_tr, y_tr)
    return model, oof, model.decision(X_va)


def run_models(train, val, feats, sets):
    rows, coefs, heldout = [], [], {}
    for name, cols in sets.items():
        model, oof, va = fit_eval(train, val, feats, cols)
        va_correct = ((va > 0) == val.y.to_numpy()).astype(float)
        lo, hi = bootstrap_ci(va_correct) if len(va_correct) else (np.nan, np.nan)
        rows.append({
            "model": name, "n_features": len(cols),
            "cv_acc": ((oof > 0) == train.y.to_numpy()).mean(),
            "val_acc": va_correct.mean() if len(va_correct) else np.nan,
            "val_ci_lo": lo, "val_ci_hi": hi,
        })
        coefs += [{"model": name, "feature": c, "std_coef": w} for c, w in zip(cols, model.lr.coef_[0])]
        heldout[name] = np.concatenate([oof, va])
    return pd.DataFrame(rows), pd.DataFrame(coefs), heldout


def partial_spearman(x, y, z):
    """Spearman correlation of x and y after linearly removing rank(z) from both."""
    rx, ry, rz = (pd.Series(v).rank().to_numpy() for v in (x, y, z))
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
    return np.corrcoef(res(rx), res(ry))[0, 1]


def correlations(feats, responses):
    df = feats.join(responses.set_index("response_id")[ATTRIBUTES]).dropna()
    targets = ATTRIBUTES + ["log_words"]
    cols = [f"{r}_{a}" for a in ["sum", "mean"] for r in RULES] + ["n_sentences"]
    rows = []
    for c in cols:
        for t in targets:
            row = {"feature": c, "target": t, "spearman": spearmanr(df[c], df[t]).statistic}
            if t != "log_words":
                row["partial_given_length"] = partial_spearman(df[c], df[t], df.log_words)
            rows.append(row)
    return pd.DataFrame(rows)


def chosen_rejected(pairs, table):
    """Per pair, rows of `table` (indexed by response_id) for the chosen and rejected responses."""
    a = table
    chosen = np.where(pairs.y == 1, pairs.rid_1, pairs.rid_2)
    rejected = np.where(pairs.y == 1, pairs.rid_2, pairs.rid_1)
    return a.loc[chosen].reset_index(drop=True), a.loc[rejected].reset_index(drop=True)


def qualitative(s, red, responses, k=25):
    r_idx = responses.set_index("response_id")
    # Show each rule's actual premise: instruction-only for Restates, last + first turn for Irrelevant.
    q_col = {"restates": "q_restates", "irrelevant": "q_relevance"}
    best_j = red.loc[red.groupby(["response_id", "i"]).p.idxmax(), ["response_id", "i", "j"]]
    s = s.merge(best_j, left_on=["response_id", "sent_idx"], right_on=["response_id", "i"], how="left")
    text = s.set_index(["response_id", "sent_idx"]).text
    clip = lambda t, n: t if len(t) <= n else t[:n] + "..."
    lines = ["# Top-scoring sentences per rule\n"]
    for rule in RULES:
        lines.append(f"\n## {rule}\n")
        for _, r in s.nlargest(k, rule).iterrows():
            q = r_idx.at[r.response_id, q_col.get(rule, "query")]
            lines.append(f"- **{r[rule]:.3f}** | Q: {clip(q, 200)!r}")
            lines.append(f"  - S{r.sent_idx}: {clip(r.text, 300)!r}")
            if rule == "redundant" and not pd.isna(r.j):
                lines.append(f"  - entailed by S{int(r.j)}: {clip(text[(r.response_id, int(r.j))], 300)!r}")
    return "\n".join(lines) + "\n"


def hand_label_sample(s, responses, n=100):
    q = responses.set_index("response_id")["q_relevance"]  # includes the first turn for context
    sample = s.sample(min(n, len(s)), random_state=SEED).copy()
    sample["uid"] = sample.response_id + ":" + sample.sent_idx.astype(str)
    by_resp = s.groupby("response_id").text.apply(list)
    sample["query"] = sample.response_id.map(q)
    sample["preceding"] = [
        "\n".join(by_resp[r][:i]) for r, i in zip(sample.response_id, sample.sent_idx)
    ]
    labels = sample[["uid", "query", "preceding", "text"]].assign(**{r: "" for r in RULES}, notes="")
    scores = sample[["uid"] + RULES]
    return labels, scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    args = ap.parse_args()
    out = args.run_dir / "results"
    out.mkdir(exist_ok=True)

    pairs = pd.read_parquet(args.run_dir / "pairs.parquet")
    responses = pd.read_parquet(args.run_dir / "responses.parquet")
    sentences = pd.read_parquet(args.run_dir / "sentences.parquet")
    red = pd.read_parquet(args.run_dir / "redundancy_pairs.parquet")
    train = pairs[pairs.split == "train"].reset_index(drop=True)
    val = pairs[pairs.split == "val"].reset_index(drop=True)
    heldout_pairs = pd.concat([train, val], ignore_index=True)

    s = sentence_rules(sentences, red, responses)
    feats = response_features(s, responses)

    rule_stats = pd.DataFrame({
        "mean_prob": s[RULES].mean(), "frac_gt_0.5": (s[RULES] > 0.5).mean(),
    })

    models, coefs, heldout = run_models(train, val, feats, feature_sets())

    # Drop-one ablations over the multi-rule sets.
    abl = []
    full = models.set_index("model")
    for rule in BASE_RULES:
        kept = [r for r in BASE_RULES if r != rule]
        sets = {k: v for k, v in feature_sets(kept).items() if k.startswith("rules_")}
        m, _, _ = run_models(train, val, feats, sets)
        m.insert(0, "dropped", rule)
        m["cv_delta"] = m.cv_acc - m.model.map(full.cv_acc)
        m["val_delta"] = m.val_acc - m.model.map(full.val_acc)
        abl.append(m)
    ablations = pd.concat(abl, ignore_index=True)

    # Accuracy by preference strength and by which side annotators rated more verbose.
    y = heldout_pairs.y.to_numpy()
    correct = pd.DataFrame({k: (v > 0) == y for k, v in heldout.items()})
    by_strength = correct.groupby(heldout_pairs.strength.abs().rename("abs_strength")).mean()
    by_strength["n"] = heldout_pairs.strength.abs().value_counts().sort_index()

    table = responses.set_index("response_id")[ATTRIBUTES].join(feats.log_words)
    ch, rj = chosen_rejected(heldout_pairs, table)
    vdiff = rj.verbosity - ch.verbosity
    bucket = pd.Series(
        np.select([vdiff > 0, vdiff < 0], ["rejected more verbose", "chosen more verbose"], "equal verbosity"),
        name="bucket",
    )
    verbosity_split = correct.groupby(bucket).mean()
    verbosity_split["n"] = bucket.value_counts()

    # Where do the rules disagree with people? Attribute gaps (chosen - rejected), split by agreement.
    gaps = ch - rj
    profile = []
    for name in ["rules_sum", "rules_mean", "rules_mean+length", "redundant_mean+length"]:
        for agree, g in gaps.groupby(correct[name].map({True: "agree", False: "disagree"})):
            profile.append({"model": name, "rules_vs_human": agree, "n": len(g), **g.mean().to_dict()})
    profile = pd.DataFrame(profile)

    corr = correlations(feats, responses)

    # Write everything.
    for name, df in [("models", models), ("coefficients", coefs), ("ablations", ablations),
                     ("by_strength", by_strength), ("verbosity_split", verbosity_split),
                     ("disagreement_profile", profile), ("correlations", corr),
                     ("rule_stats", rule_stats)]:
        df.to_csv(out / f"{name}.csv", index=name in ("by_strength", "verbosity_split", "rule_stats"))
    (out / "metrics.json").write_text(json.dumps(models.set_index("model").to_dict("index"), indent=2))
    (out / "qualitative.md").write_text(qualitative(s, red, responses))
    labels, scores = hand_label_sample(s, responses)
    labels.to_csv(out / "hand_label_sample.csv", index=False)
    scores.to_csv(out / "hand_label_scores.csv", index=False)

    md = lambda df, **kw: df.to_markdown(floatfmt=".3f", **kw)
    corr_mean = corr[corr.feature.str.endswith("_mean") | (corr.feature == "n_sentences")]
    summary = [
        "# Prelim results\n",
        f"Pairs: {len(train)} train, {len(val)} val (ties dropped). Responses: {len(responses)}. "
        f"Sentences: {len(s)}. Redundancy NLI pairs: {len(red)}.\n",
        f"Fragments under {MIN_WORDS} words are dropped ({len(sentences) - len(s)} of {len(sentences)} sentences). "
        "Held-out = 5-fold out-of-fold on train + val. Irrelevant is z-scored within prompt; "
        "Restates is off for transform tasks "
        f"({responses.transform_task.mean():.1%} of responses).\n",
        "## Rule firing rates (sentence level)\n", md(rule_stats), "",
        "## Rules-only vs length-only (Bradley-Terry, linear)\n", md(models, index=False), "",
        "## Standardized coefficients (positive = more of this feature is preferred)\n",
        md(coefs.pivot(index="feature", columns="model", values="std_coef")), "",
        "## Drop-one ablations\n", md(ablations, index=False), "",
        "## Held-out accuracy by |preference strength|\n", md(by_strength), "",
        "## Held-out accuracy by annotator verbosity gap\n", md(verbosity_split), "",
        "## Attribute gaps (chosen - rejected) where rules agree / disagree with people\n",
        md(profile, index=False), "",
        "## Spearman: mean rule features vs HelpSteer2 attributes (and partial, controlling log_words)\n",
        md(corr_mean.pivot(index="feature", columns="target", values="spearman")), "",
        md(corr_mean.dropna().pivot(index="feature", columns="target", values="partial_given_length")), "",
        "Sum features: see correlations.csv.\n",
    ]
    (out / "summary.md").write_text("\n".join(summary))
    print("\n".join(summary))


if __name__ == "__main__":
    main()
