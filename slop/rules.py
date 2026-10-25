"""Soft-logic slop rules over cached predicate scores.

Redundant(s_i)  <- exists j < i : Entails(s_j, s_i)     (exists = max)
Restates(s)     <- Entails(q, s)
Irrelevant(s)   <- not Relevant(s, q)                   (not = 1 - p)
Slop(s)         <- Redundant or Restates or Irrelevant  (or = probabilistic sum)
"""
import numpy as np
import pandas as pd

BASE_RULES = ["redundant", "restates", "irrelevant"]


def prob_or(probs):
    """Probabilistic sum a + b - ab, folded over columns: 1 - prod(1 - p)."""
    return 1 - np.prod([1 - p for p in probs], axis=0)


def sentence_rules(sentences, redundancy_pairs, drop=()):
    """Add one probability column per rule to the sentence table.

    drop removes base rules from the Slop disjunction (for ablations).
    """
    s = sentences.copy()
    red = redundancy_pairs.groupby(["response_id", "i"]).p.max().rename("redundant")
    s = s.merge(red, left_on=["response_id", "sent_idx"], right_index=True, how="left")
    s["redundant"] = s.redundant.fillna(0.0)  # the first sentence has nothing before it
    s["restates"] = s.p_restates
    s["irrelevant"] = 1 - 1 / (1 + np.exp(-s.rel_logit))
    s["slop"] = prob_or([s[r].to_numpy() for r in BASE_RULES if r not in drop])
    return s


def response_features(s, responses):
    """f_k(x) = sum over sentences of P(rule_k(s)), plus the mean and length controls."""
    rules = BASE_RULES + ["slop"]
    g = s.groupby("response_id")[rules]
    feats = pd.concat([g.sum().add_suffix("_sum"), g.mean().add_suffix("_mean")], axis=1)
    feats = feats.reindex(responses.response_id).fillna(0.0)
    feats["n_sentences"] = s.groupby("response_id").size().reindex(feats.index).fillna(0)
    words = responses.set_index("response_id").response.str.split().str.len()
    feats["log_words"] = np.log1p(words.reindex(feats.index))
    return feats
