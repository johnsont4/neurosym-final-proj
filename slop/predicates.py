"""Neural predicates: Entails(a, b) from an MNLI model, Relevant(s, q) from an MS MARCO cross-encoder."""
import time

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

NLI_MODEL = "FacebookAI/roberta-large-mnli"
REL_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class PairScorer:
    """Batched sequence-pair classifier. Returns raw logits."""

    def __init__(self, name, device="cuda", batch_size=128, max_length=512):
        self.tok = AutoTokenizer.from_pretrained(name)
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = AutoModelForSequenceClassification.from_pretrained(name, torch_dtype=dtype)
        self.model.to(device).eval()
        self.device, self.batch_size, self.max_length = device, batch_size, max_length
        self.name = name

    @torch.inference_mode()
    def logits(self, first, second, desc=""):
        n = len(first)
        out = np.empty((n, self.model.config.num_labels), dtype=np.float32)
        # Longest first, so an OOM shows up in the first batch rather than hours in.
        order = np.argsort([-(len(a) + len(b)) for a, b in zip(first, second)], kind="stable")
        t0 = time.time()
        for start in tqdm(range(0, n, self.batch_size), desc=desc, mininterval=60):
            idx = order[start:start + self.batch_size]
            enc = self.tok(
                [first[i] for i in idx], [second[i] for i in idx],
                truncation=True, max_length=self.max_length, padding=True, return_tensors="pt",
            ).to(self.device)
            out[idx] = self.model(**enc).logits.float().cpu().numpy()
        dt = time.time() - t0
        print(f"[{desc}] {n} pairs in {dt:.0f}s ({n / max(dt, 1e-9):.0f} pairs/s)", flush=True)
        return out


def entailment_prob(scorer, premises, hypotheses, desc="entails"):
    logits = scorer.logits(premises, hypotheses, desc=desc)
    label2id = {k.lower(): v for k, v in scorer.model.config.label2id.items()}
    probs = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()
    return probs[:, label2id["entailment"]]


def relevance_logit(scorer, queries, sentences, desc="relevant"):
    return scorer.logits(queries, sentences, desc=desc)[:, 0]
