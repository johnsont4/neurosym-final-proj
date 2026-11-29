"""GPU job: neural Bradley-Terry reward models across label budgets.

    r(x) = r_theta(x) + w^T f(x)

r_theta is Qwen2.5-0.5B (LoRA) with a scalar head on the last token. f(x) are
standardized response features from the cached predicate scores (the same rule
features as scripts/analyze.py, fragment filter included). Variants (--model):

  bt                 r_theta only
  length             + w * log_words
  rules_mean         + redundant/restates/irrelevant means
  rules_mean+length  + both
  rules_sum, rules_sum+length

How w is set (--init-w, --feat-lr):
  linear (default)  w is first fit as a linear Bradley-Terry model (logistic regression)
                    on the same budget subset, then frozen (--feat-lr 0). The head starts at
                    zero, so training starts from the linear rule model and r_theta learns
                    the residual. Run 1 showed why: trained jointly from w = 0, r_theta
                    (std 2-4 on val) swamped w^T f (std ~0.1) before w could move.
  zero              w starts at 0 and trains jointly at --feat-lr (run 1).
Run 1 (runs/v2/rm) used --init-w zero --feat-lr 1e-2 --min-steps 50 --single-seed-above 0.25.

Label budgets subsample the train pairs. For a given seed the subsets are nested
across budgets and identical across models, so models compare on the same pairs.
Evaluation is pairwise accuracy on the val split.

Reads pairs/responses/sentences/redundancy_pairs.parquet from --run-dir. Writes to
--out-dir (default <run-dir>/rm_v2):
  results_<model>.jsonl            one line per (budget, seed); finished runs are skipped,
                                   so resubmitting after a timeout resumes
  preds/<model>_b<budget>_s<seed>.parquet   val rewards per response (r_theta and r)
Each results line also has linear_val_acc, the val accuracy of the warm-start linear
model alone (before any neural training), so the linear curve comes for free.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from sklearn.linear_model import LogisticRegression
from transformers import AutoModel, AutoTokenizer

from slop.data import _TURN
from slop.rules import BASE_RULES, response_features, sentence_rules

MODEL_NAME = "Qwen/Qwen2.5-0.5B"
FEATURES = {
    "bt": [],
    "length": ["log_words"],
    "rules_mean": [f"{r}_mean" for r in BASE_RULES],
    "rules_mean+length": [f"{r}_mean" for r in BASE_RULES] + ["log_words"],
    "rules_sum": [f"{r}_sum" for r in BASE_RULES],
    "rules_sum+length": [f"{r}_sum" for r in BASE_RULES] + ["log_words"],
}


# ---------------------------------------------------------------- data

def chat_messages(prompt, response):
    """HelpSteer2 prompts mark later turns with <extra_id_1>User / <extra_id_1>Assistant."""
    parts = _TURN.split(prompt)  # [turn0, role1, text1, role2, text2, ...]
    msgs = [{"role": "user", "content": parts[0].strip()}]
    msgs += [{"role": role.lower(), "content": text.strip()} for role, text in zip(parts[1::2], parts[2::2])]
    msgs.append({"role": "assistant", "content": response})
    return msgs


def tokenize_responses(responses, tok, max_len):
    """response_id -> token ids. Over-long sequences keep their last max_len tokens, so the
    response (and the scored last token) survive and the start of the prompt is cut."""
    texts = [tok.apply_chat_template(chat_messages(p, r), tokenize=False)
             for p, r in zip(responses.prompt, responses.response)]
    ids = tok(texts, add_special_tokens=False)["input_ids"]
    n_trunc = sum(len(x) > max_len for x in ids)
    lens = np.array([len(x) for x in ids])
    print(f"tokens/sequence: median {np.median(lens):.0f}, p99 {np.percentile(lens, 99):.0f}, max {lens.max()}; "
          f"{n_trunc} of {len(ids)} truncated to {max_len}")
    return {rid: x[-max_len:] for rid, x in zip(responses.response_id, ids)}


def load_features(run_dir, responses, train_rids):
    sentences = pd.read_parquet(run_dir / "sentences.parquet")
    red = pd.read_parquet(run_dir / "redundancy_pairs.parquet")
    feats = response_features(sentence_rules(sentences, red, responses), responses)
    # Standardize with label-free stats over all train-split responses.
    mu, sd = feats.loc[train_rids].mean(), feats.loc[train_rids].std().replace(0, 1)
    return (feats - mu) / sd


def collate(rids, token_ids, feats, cols, pad_id, device):
    seqs = [token_ids[r] for r in rids]
    L = max(map(len, seqs))
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, :len(s)] = 1
    f = torch.tensor(feats.loc[rids, cols].to_numpy(np.float32)) if cols else torch.zeros(len(rids), 0)
    return ids.to(device), mask.to(device), f.to(device)


# ---------------------------------------------------------------- model

class RewardModel(nn.Module):
    def __init__(self, n_feats, args):
        super().__init__()
        base = AutoModel.from_pretrained(args.base_model, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
        if args.grad_ckpt:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            base.enable_input_require_grads()
        lora = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        self.base = get_peft_model(base, lora)  # adapter weights are kept in fp32
        self.head = nn.Linear(base.config.hidden_size, 1, bias=False)  # a bias cancels in BT
        # Zero init: every model starts at r = w^T f = 0, and random head outputs on
        # large final hidden states cannot swamp the rule features early on.
        nn.init.zeros_(self.head.weight)
        self.w = nn.Parameter(torch.zeros(n_feats))

    def forward(self, ids, mask, feats):
        with torch.autocast(ids.device.type, dtype=torch.bfloat16):
            h = self.base(input_ids=ids, attention_mask=mask).last_hidden_state
        last = h[torch.arange(len(ids), device=ids.device), mask.sum(1) - 1]  # right padding
        r_theta = self.head(last.float()).squeeze(-1)
        return r_theta, r_theta + feats @ self.w


# ---------------------------------------------------------------- train / eval

def bootstrap_ci(correct, seed=0, n_boot=1000):
    accs = np.random.default_rng(seed).choice(correct, size=(n_boot, len(correct))).mean(axis=1)
    return np.percentile(accs, [2.5, 97.5]).tolist()


@torch.no_grad()
def score(model, rids, token_ids, feats, cols, pad_id, device, bs):
    model.eval()
    rids = sorted(rids, key=lambda r: len(token_ids[r]))
    out = []
    for i in range(0, len(rids), bs):
        chunk = rids[i:i + bs]
        rt, r = model(*collate(chunk, token_ids, feats, cols, pad_id, device))
        out += list(zip(chunk, rt.tolist(), r.tolist()))
    model.train()
    return pd.DataFrame(out, columns=["response_id", "r_theta", "r"]).set_index("response_id")


def pair_acc(pairs, preds, col):
    margin = preds.loc[pairs.rid_1, col].to_numpy() - preds.loc[pairs.rid_2, col].to_numpy()
    return ((margin > 0) == pairs.y.to_numpy().astype(bool)).astype(float)


def pair_feature_diffs(pairs, feats, cols):
    return feats.loc[pairs.rid_1, cols].to_numpy() - feats.loc[pairs.rid_2, cols].to_numpy()


def fit_linear(sub, feats, cols, C):
    """Linear Bradley-Terry on (already standardized) feature differences. Mirrored copies
    make it antisymmetric in pair order; no intercept, as in scripts/analyze.py."""
    X, y = pair_feature_diffs(sub, feats, cols), sub.y.to_numpy()
    lr = LogisticRegression(fit_intercept=False, C=C, max_iter=1000)
    lr.fit(np.vstack([X, -X]), np.concatenate([y, 1 - y]))
    return lr.coef_[0].astype(np.float32)


def train_one(name, budget, seed, train, val, token_ids, feats, pad_id, args):
    cols = FEATURES[name]
    device = args.device
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    # Nested subsets: the same permutation for every budget and model at this seed.
    n = max(int(round(budget * len(train))), 1)
    sub = train.iloc[rng.permutation(len(train))[:n]].reset_index(drop=True)
    chosen = np.where(sub.y == 1, sub.rid_1, sub.rid_2)
    rejected = np.where(sub.y == 1, sub.rid_2, sub.rid_1)
    plen = np.array([max(len(token_ids[c]), len(token_ids[r])) for c, r in zip(chosen, rejected)])

    steps = max(math.ceil(args.epochs * n / args.batch_size), args.min_steps)
    model = RewardModel(len(cols), args).to(device)
    linear_acc = None
    if cols and args.init_w == "linear":
        w0 = fit_linear(sub, feats, cols, args.linear_c)
        with torch.no_grad():
            model.w.copy_(torch.from_numpy(w0))
        linear_acc = float(((pair_feature_diffs(val, feats, cols) @ w0 > 0) == val.y.to_numpy().astype(bool)).mean())
        print(f"  linear warm start w {np.round(w0, 3).tolist()}: val acc {linear_acc:.3f}", flush=True)
    lora_params = [p for p in model.base.parameters() if p.requires_grad]
    groups = [
        {"params": lora_params, "lr": args.lr, "weight_decay": 0.0},
        {"params": model.head.parameters(), "lr": args.lr, "weight_decay": 0.0},
    ]
    if cols and args.feat_lr > 0:
        groups.append({"params": [model.w], "lr": args.feat_lr, "weight_decay": 0.0})
    else:
        model.w.requires_grad_(False)
    opt = torch.optim.AdamW(groups)
    warm = max(1, int(0.1 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: min((t + 1) / warm, max(0.0, (steps - t) / max(1, steps - warm))))

    order = np.array([], dtype=int)
    t0, losses = time.time(), []
    for step in range(steps):
        while len(order) < args.batch_size and len(order) < n:  # refill with a fresh shuffle
            order = np.concatenate([order, rng.permutation(n)])
        batch, order = order[:args.batch_size], order[args.batch_size:]
        batch = batch[np.argsort(plen[batch])]  # similar lengths per micro-batch: less padding
        loss_sum = 0.0
        for i in range(0, len(batch), args.micro_batch):
            mb = batch[i:i + args.micro_batch]
            rids = list(chosen[mb]) + list(rejected[mb])
            _, r = model(*collate(rids, token_ids, feats, cols, pad_id, device))
            loss = -F.logsigmoid(r[:len(mb)] - r[len(mb):]).sum() / len(batch)
            loss.backward()
            loss_sum += loss.item()
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss_sum)
        if (step + 1) % args.log_every == 0 or step + 1 == steps:
            print(f"  [{name} b={budget} s={seed}] step {step + 1}/{steps} "
                  f"loss {np.mean(losses[-args.log_every:]):.4f} "
                  f"w {np.round(model.w.detach().cpu().numpy(), 3).tolist()} "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)

    val_rids = list(pd.unique(pd.concat([val.rid_1, val.rid_2])))
    preds = score(model, val_rids, token_ids, feats, cols, pad_id, device, args.eval_batch)
    correct, correct_theta = pair_acc(val, preds, "r"), pair_acc(val, preds, "r_theta")
    row = {
        "model": name, "budget": budget, "seed": seed, "n_train": n, "steps": steps,
        "val_acc": correct.mean(), "val_ci": bootstrap_ci(correct, seed),
        "val_acc_theta_only": correct_theta.mean(), "linear_val_acc": linear_acc,
        "w": model.w.detach().cpu().tolist(), "init_w": args.init_w, "feat_lr": args.feat_lr,
        "sd_r_theta": float(preds.r_theta.std()), "sd_feature_term": float((preds.r - preds.r_theta).std()),
        "features": cols, "final_loss": float(np.mean(losses[-args.log_every:])),
        "minutes": (time.time() - t0) / 60,
    }
    del model, opt
    torch.cuda.empty_cache()
    return row, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path, help="dir with the cached predicate parquets")
    ap.add_argument("--out-dir", type=Path, default=None, help="default <run-dir>/rm_v2")
    ap.add_argument("--model", nargs="+", default=["bt"], choices=list(FEATURES))
    ap.add_argument("--budgets", nargs="+", type=float, default=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--single-seed-above", type=float, default=1.0,
                    help="budgets above this run only the first seed")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--min-steps", type=int, default=0,
                    help="floor on steps; run 1 used 50, which overfit the 1%% budget (~12 epochs)")
    ap.add_argument("--batch-size", type=int, default=16, help="pairs per optimizer step")
    ap.add_argument("--micro-batch", type=int, default=4, help="pairs per forward pass")
    ap.add_argument("--eval-batch", type=int, default=16, help="sequences per eval forward")
    ap.add_argument("--lr", type=float, default=1e-4, help="LoRA + head")
    ap.add_argument("--init-w", choices=["linear", "zero"], default="linear")
    ap.add_argument("--linear-c", type=float, default=1.0, help="inverse L2 strength for the linear warm start")
    ap.add_argument("--feat-lr", type=float, default=0.0, help="lr for w; 0 freezes it")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--base-model", default=MODEL_NAME)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--grad-ckpt", action="store_true", help="trade speed for memory")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--smoke", action="store_true", help="tiny run to check the pipeline end to end")
    args = ap.parse_args()
    out = args.out_dir or args.run_dir / "rm_v2"
    if args.smoke:
        out = out.parent / (out.name + "_smoke")
        args.budgets, args.seeds, args.min_steps, args.epochs, args.log_every = [0.01], [0], 10, 0, 5
    (out / "preds").mkdir(parents=True, exist_ok=True)
    print(json.dumps({k: str(v) for k, v in vars(args).items()}), flush=True)

    pairs = pd.read_parquet(args.run_dir / "pairs.parquet")
    responses = pd.read_parquet(args.run_dir / "responses.parquet")
    train = pairs[pairs.split == "train"].reset_index(drop=True)
    val = pairs[pairs.split == "val"].reset_index(drop=True)
    if args.smoke:
        val = val.head(32)
    train_rids = pd.unique(pd.concat([train.rid_1, train.rid_2]))
    feats = load_features(args.run_dir, responses, train_rids)
    print(f"{len(train)} train / {len(val)} val pairs; features {feats.shape}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.base_model)
    token_ids = tokenize_responses(responses, tok, args.max_len)

    # Small budgets first, so a job that runs out of time still has the low-label end of the curve.
    for budget in sorted(args.budgets):
        seeds = args.seeds if budget <= args.single_seed_above else args.seeds[:1]
        for seed in seeds:
            for name in args.model:
                res_path = out / f"results_{name}.jsonl"
                done = {(r["budget"], r["seed"]) for r in map(json.loads, res_path.open())} if res_path.exists() else set()
                if (budget, seed) in done:
                    print(f"skip {name} b={budget} s={seed} (done)")
                    continue
                row, preds = train_one(name, budget, seed, train, val, token_ids, feats, tok.pad_token_id, args)
                preds.to_parquet(out / "preds" / f"{name}_b{budget}_s{seed}.parquet")
                with res_path.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                print(f"DONE {name} b={budget} s={seed} n={row['n_train']}: val acc {row['val_acc']:.3f} "
                      f"{np.round(row['val_ci'], 3).tolist()} (r_theta only {row['val_acc_theta_only']:.3f}) "
                      f"{row['minutes']:.1f} min", flush=True)


if __name__ == "__main__":
    main()
