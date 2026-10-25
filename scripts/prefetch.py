"""Download the dataset and predicate models into HF_HOME, so jobs don't depend on compute-node internet."""
from huggingface_hub import hf_hub_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from slop.data import FILES, REPO
from slop.predicates import NLI_MODEL, REL_MODEL

for f in FILES:
    print(hf_hub_download(REPO, f, repo_type="dataset"))
for name in [NLI_MODEL, REL_MODEL]:
    AutoTokenizer.from_pretrained(name)
    AutoModelForSequenceClassification.from_pretrained(name)
    print("cached", name)
