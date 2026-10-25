"""GPU job: split responses into sentences and cache neural predicate scores.

Writes to --run-dir:
  pairs.parquet              non-tie preference pairs
  responses.parquet          unique responses + query + HelpSteer2 attributes
  sentences.parquet          response_id, sent_idx, text, p_restates, rel_logit
  redundancy_pairs.parquet   response_id, i, j, p = Entails(s_j, s_i) for j in [i - window, i)

Each stage is skipped if its output exists, so a timed-out job can be resubmitted.
redundancy_pairs.parquet depends only on the responses and the splitter, so it can be
copied from an earlier run dir to skip the longest stage.
"""
import argparse
from pathlib import Path

import pandas as pd

from slop.data import load_pairs, load_responses
from slop.predicates import NLI_MODEL, REL_MODEL, PairScorer, entailment_prob, relevance_logit
from slop.segment import split_sentences


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--data-dir", required=True, type=Path, help="local HelpSteer2 copy from prefetch.py")
    ap.add_argument("--limit", type=int, default=None, help="pairs per split, for smoke tests")
    ap.add_argument("--window", type=int, default=40,
                    help="Redundant(s_i) looks back at most this many sentences")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    out = {k: args.run_dir / f"{k}.parquet" for k in ["pairs", "responses", "sentences", "redundancy_pairs"]}

    if not out["responses"].exists():
        pairs = load_pairs(args.data_dir, args.limit)
        responses = load_responses(pairs, args.data_dir)
        print(f"{len(pairs)} pairs ({pairs.split.value_counts().to_dict()}), {len(responses)} responses")
        print(f"attribute join missing: {responses.helpfulness.isna().sum()}")
        pairs.to_parquet(out["pairs"])
        responses.to_parquet(out["responses"])
    responses = pd.read_parquet(out["responses"])

    if not out["sentences"].exists():
        rows = [
            (rid, k, text)
            for rid, resp in zip(responses.response_id, responses.response)
            for k, text in enumerate(split_sentences(resp))
        ]
        s = pd.DataFrame(rows, columns=["response_id", "sent_idx", "text"])
        s = s.merge(responses[["response_id", "q_restates", "q_relevance"]], on="response_id")
        print(f"{len(s)} sentences; per response: {s.groupby('response_id').size().describe().round(1).to_dict()}")

        nli = PairScorer(NLI_MODEL, args.device, args.batch_size)
        s["p_restates"] = entailment_prob(nli, s.q_restates.tolist(), s.text.tolist(), desc="restates")
        del nli
        rel = PairScorer(REL_MODEL, args.device, args.batch_size)
        s["rel_logit"] = relevance_logit(rel, s.q_relevance.tolist(), s.text.tolist())
        del rel
        s.drop(columns=["q_restates", "q_relevance"]).to_parquet(out["sentences"])
    s = pd.read_parquet(out["sentences"])

    if not out["redundancy_pairs"].exists():
        texts = {(r, k): t for r, k, t in zip(s.response_id, s.sent_idx, s.text)}
        idx = [
            (r, i, j)
            for r, i in zip(s.response_id, s.sent_idx)
            for j in range(max(0, i - args.window), i)
        ]
        red = pd.DataFrame(idx, columns=["response_id", "i", "j"])
        print(f"{len(red)} redundancy pairs")
        nli = PairScorer(NLI_MODEL, args.device, args.batch_size)
        red["p"] = entailment_prob(
            nli,
            [texts[(r, j)] for r, j in zip(red.response_id, red.j)],
            [texts[(r, i)] for r, i in zip(red.response_id, red.i)],
            desc="redundant",
        )
        red.to_parquet(out["redundancy_pairs"])

    print("done:", args.run_dir)


if __name__ == "__main__":
    main()
