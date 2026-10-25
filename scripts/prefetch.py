"""Copy HelpSteer2 into --data-dir and cache the predicate models in HF_HOME,
so jobs don't depend on compute-node internet."""
import argparse

from huggingface_hub import hf_hub_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from slop.data import FILES, REPO
from slop.predicates import NLI_MODEL, REL_MODEL

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", required=True)
args = ap.parse_args()

for f in FILES:
    print(hf_hub_download(REPO, f, repo_type="dataset", local_dir=args.data_dir))
for name in [NLI_MODEL, REL_MODEL]:
    AutoTokenizer.from_pretrained(name)
    AutoModelForSequenceClassification.from_pretrained(name)
    print("cached", name)
