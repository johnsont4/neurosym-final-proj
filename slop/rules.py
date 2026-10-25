"""Soft-logic slop rules over cached predicate scores.

Redundant(s_i)  <- exists j < i : Entails(s_j, s_i)     (exists = max)
Restates(s)     <- Entails(q, s) and not TransformTask(q)
Irrelevant(s)   <- not Relevant(s, q)                   (not = 1 - p)
Slop(s)         <- Redundant or Restates or Irrelevant  (or = probabilistic sum)

Relevant(s, q) is calibrated within each prompt: raw MS MARCO logits are not
probabilities, and their scale shifts a lot between prompts. A sentence is relevant
to the degree it is not much less relevant than the prompt's typical sentence:
Relevant = sigmoid(SLOPE * (z + Z_MID)), z = logit z-scored over all sentences of
both responses to the same prompt. So Irrelevant crosses 0.5 at one SD below the
prompt mean. Pairs share a prompt, so this keeps within-pair differences intact.
"""
import numpy as np
import pandas as pd

BASE_RULES = ["redundant", "restates", "irrelevant"]
Z_MID, SLOPE = 1.0, 2.0


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def prob_or(probs):
    """Probabilistic sum a + b - ab, folded over columns: 1 - prod(1 - p)."""
    return 1 - np.prod([1 - p for p in probs], axis=0)


def prompt_z(logits, prompt_ids):
    g = logits.groupby(prompt_ids)
    std = g.transform("std").fillna(0).replace(0, 1)
    return (logits - g.transform("mean")) / std


def sentence_rules(sentences, redundancy_pairs, responses):
    """Add one probability column per rule to the sentence table."""
    r = responses.set_index("response_id")
    s = sentences.copy()
    red = redundancy_pairs.groupby(["response_id", "i"]).p.max().rename("redundant")
    s = s.merge(red, left_on=["response_id", "sent_idx"], right_index=True, how="left")
    s["redundant"] = s.redundant.fillna(0.0)  # the first sentence has nothing before it
    s["restates"] = s.p_restates * ~s.response_id.map(r.transform_task).to_numpy(bool)
    z = prompt_z(s.rel_logit, s.response_id.map(r.prompt))
    s["irrelevant"] = 1 - sigmoid(SLOPE * (z + Z_MID))
    s["slop"] = prob_or([s[k].to_numpy() for k in BASE_RULES])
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
