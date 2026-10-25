"""HelpSteer2-Preference pairs and per-response HelpSteer2 attribute ratings.

Files are read from a local copy (data_dir) made by scripts/prefetch.py.
"""
import gzip
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

REPO = "nvidia/HelpSteer2"
FILES = ["preference/preference.jsonl.gz", "train.jsonl.gz", "validation.jsonl.gz"]
ATTRIBUTES = ["helpfulness", "correctness", "coherence", "complexity", "verbosity"]

# Multi-turn prompts interleave these markers; the first user turn has none.
_TURN = re.compile(r"<extra_id_1>(User|Assistant)\n")


def _read_jsonl_gz(data_dir, filename):
    with gzip.open(Path(data_dir) / filename, "rt") as f:
        return [json.loads(line) for line in f]


def last_user_turn(prompt):
    parts = _TURN.split(prompt)  # [turn0, role1, text1, role2, text2, ...]
    last = parts[0]
    for role, text in zip(parts[1::2], parts[2::2]):
        if role == "User":
            last = text
    return last.strip()


def response_id(prompt, response):
    return hashlib.sha1(f"{prompt}\x00{response}".encode()).hexdigest()[:16]


def load_pairs(data_dir, limit=None):
    """Non-tie preference pairs. y=1 means response_1 was preferred.

    limit keeps the first `limit` pairs of each split (for smoke tests).
    """
    df = pd.DataFrame(_read_jsonl_gz(data_dir, FILES[0]))
    df = df[["split", "prompt", "response_1", "response_2", "preference_strength"]]
    df["pair_id"] = df.index
    df["strength"] = df.pop("preference_strength").astype(int)
    df = df[df.strength != 0]
    if limit:
        df = df.groupby("split", group_keys=False).head(limit)
    df = df.reset_index(drop=True)
    # Positive strength means response_2 is better.
    df["y"] = (df.strength < 0).astype(int)
    df["rid_1"] = [response_id(p, r) for p, r in zip(df.prompt, df.response_1)]
    df["rid_2"] = [response_id(p, r) for p, r in zip(df.prompt, df.response_2)]
    return df


def load_responses(pairs, data_dir):
    """One row per unique response, with the last user turn and attribute ratings."""
    rows = pd.concat([
        pairs[["prompt", "response_1", "rid_1"]].set_axis(["prompt", "response", "response_id"], axis=1),
        pairs[["prompt", "response_2", "rid_2"]].set_axis(["prompt", "response", "response_id"], axis=1),
    ]).drop_duplicates("response_id").reset_index(drop=True)
    rows["query"] = rows.prompt.map(last_user_turn)

    attrs = pd.DataFrame(_read_jsonl_gz(data_dir, FILES[1]) + _read_jsonl_gz(data_dir, FILES[2]))
    attrs["response_id"] = [response_id(p, r) for p, r in zip(attrs.prompt, attrs.response)]
    attrs = attrs.drop_duplicates("response_id")[["response_id"] + ATTRIBUTES]
    return rows.merge(attrs, on="response_id", how="left")
