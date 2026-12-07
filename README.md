# Logical Slop Rules for Label-Efficient Reward Modeling

Code and results for my final project in Neurosymbolic AI (CU Boulder, Fall 2026).

I test whether a few logical rules about AI slop can help a reward model learn from fewer
preference labels. The rules flag sentences that repeat earlier sentences, restate the
prompt, or drift off topic. They are written in soft logic over two neural predicates
(MNLI entailment and MS MARCO relevance) and added as features to a Qwen2.5-0.5B reward
model trained on HelpSteer2-Preference.

**Result:** the rules do not help at any label budget (68 to 6,766 pairs) and add nothing
over response length. Hand labels show the rule logic is reasonable but the neural
predicates are weak, and an oracle test with HelpSteer2's human verbosity ratings shows slop
explains little of what these annotators reward. Length, used as a positive control, does
help at small budgets, so the way the features are added works.

```
Redundant(s_i) <- exists j in [i-40, i): Entails(s_j, s_i)
Restates(s)    <- Entails(q, s) and not Transform(q)
Irrelevant(s)  <- not Relevant(s, q)
Slop(s)        <- Redundant(s) or Restates(s) or Irrelevant(s)

reward:  r(x) = r_theta(x) + w^T f(x)     f = mean rule probability over sentences
```

## Repository layout

| Path | What it is |
|---|---|
| `slop/` | Library code: data loading (`data.py`), markdown-aware sentence splitting (`segment.py`), predicate models (`predicates.py`), soft-logic rules and response features (`rules.py`) |
| `scripts/prefetch.py` | Downloads HelpSteer2 and caches the three models |
| `scripts/score_predicates.py` | **GPU.** Splits responses into sentences and caches predicate scores as parquet |
| `scripts/analyze.py` | CPU. Rule features, linear Bradley-Terry models, ablations, correlations, hand-label sample |
| `scripts/oracle_eda.py` | CPU. Oracle test with HelpSteer2 ratings and predicate statistics |
| `scripts/train_rm.py` | **GPU.** Neural reward models across label budgets |
| `scripts/summarize_rm.py` | CPU. Accuracy vs. budget curve and paired bootstrap differences |
| `scripts/annotate.py` | Local browser tool for hand-labeling sentences |
| `scripts/hand_label_stats.py` | CPU. Hand-label tables (logic vs. predicates) |
| `report/make_figures.py` | Paper figures |
| `shell_files/` | SLURM scripts for the GPU and CPU jobs, plus one-time environment setup |
| `results/` | Committed outputs used in the paper (see below) |
| `notebooks/explore.ipynb` | Exploration notebook (needs the parquet files from a run) |

## Setup

Python 3.11 is what I used; 3.13 also works.

```bash
git clone https://github.com/johnsont4/neurosym-final-proj.git
cd neurosym-final-proj
conda create -n neurosym-slop python=3.11 -y && conda activate neurosym-slop

# Install the torch build that matches your CUDA version first, for example:
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

export PYTHONPATH=$PWD          # scripts import the slop/ package
python scripts/prefetch.py --data-dir data/helpsteer2
```

`prefetch.py` downloads
[HelpSteer2](https://huggingface.co/datasets/nvidia/HelpSteer2) (CC-BY-4.0) and caches
`FacebookAI/roberta-large-mnli`, `cross-encoder/ms-marco-MiniLM-L-6-v2`, and
`Qwen/Qwen2.5-0.5B` in your Hugging Face cache (about 3 GB). Set `HF_HOME` to put them
somewhere else.

## Quick check on a laptop (CPU, about 15 minutes)

This runs every stage on 20 pairs per split. The numbers are meaningless at this size; it
only checks that the pipeline runs end to end.

```bash
R=runs/smoke
python scripts/score_predicates.py --data-dir data/helpsteer2 --run-dir $R --limit 20 --device cpu --batch-size 16
python scripts/analyze.py --run-dir $R
python scripts/oracle_eda.py --run-dir $R --out $R/results
python scripts/train_rm.py --run-dir $R --model bt rules_mean --smoke --device cpu
python scripts/summarize_rm.py --rm-dir $R/rm_v2 --pairs $R/pairs.parquet
```

## Full pipeline

Each step writes into one run directory (`runs/full` below). Steps that only need a CPU can
run on a laptop once the parquet files from step 1 exist.

```bash
R=runs/full

# 1. GPU: sentences and predicate scores (a few hours on one GPU; about 1.9M NLI pairs for Redundant).
#    Stages skip if their output exists, so you can rerun after a timeout.
python scripts/score_predicates.py --data-dir data/helpsteer2 --run-dir $R

# 2. CPU: rule features, linear models, analyses -> $R/results/
python scripts/analyze.py --run-dir $R
python scripts/oracle_eda.py --run-dir $R --out $R/results

# 3. GPU: neural reward models, 4 conditions x 7 budgets x 3 seeds = 84 models (6.9 GPU hours
#    on a 40 GB H100 MIG slice). Finished runs are skipped. Writes $R/rm_v2/.
python scripts/train_rm.py --run-dir $R --model bt length rules_mean rules_mean+length
python scripts/summarize_rm.py --rm-dir $R/rm_v2 --pairs $R/pairs.parquet

# 4. Figures from your run
python report/make_figures.py --results $R/results --rm $R/rm_v2 --out $R/figures
```

### On a SLURM cluster

The scripts in `shell_files/` wrap the same commands. They were written for CU Boulder's
Blanca cluster, so edit the `#SBATCH` account, partition, QOS, and GPU lines for yours, and
the `module load` line if your cluster has no `miniforge` module. Paths default to `data/`
and `runs/` inside the repo. To change them, copy `shell_files/local.env.example` to
`shell_files/local.env` and edit it.

```bash
mkdir -p shell_files/job_logs
bash shell_files/setup_env.sh                       # once, on a node with internet
jid=$(sbatch --parsable shell_files/score_predicates.sh)
sbatch --dependency=afterok:$jid shell_files/analyze.sh
sbatch --dependency=afterok:$jid shell_files/train_rm.sh   # array 0-3, one condition per task
```

## Hand labels

I labeled 139 sentences (after the fragment filter) for whether each rule applies and
whether the sentence is slop. The labels are in `results/v2/hand_labels.jsonl` (last line
per sentence wins), with the sentence text in `results/v2/hand_label_text.csv` and the
model scores in `results/v2/hand_label_items.csv`. To reproduce the hand-label table in the
paper:

```bash
python scripts/hand_label_stats.py
```

To label more sentences with the same tool, run `python scripts/annotate.py --results-dir
<dir>`, where `<dir>` contains `hand_label_sample.csv` (written by `analyze.py`) and the run's
parquet files in `<dir>/data/`. Labels autosave as you go, and scores are never shown.

## Committed results

The parquet files are not in the repo (about 60 MB, regenerated by step 1). The small
outputs behind every number in the paper are.

| Path | Contents | Paper |
|---|---|---|
| `results/v3/models.csv`, `coefficients.csv` | Linear Bradley-Terry models and weights | Table 2 |
| `results/v3/oracle_models.csv` | Oracle features from HelpSteer2 ratings | Table 3 |
| `results/v3/eda_*.csv`, `oracle_eda.md` | Predicate statistics | Section 5.2, Figure 1 |
| `results/v3/summary.md` | Everything from `analyze.py` in one file | |
| `results/v2/rm_v2/` | Neural reward model sweep: per-run results, curve, paired differences | Table 4, Figure 2 |
| `results/v2/hand_label*` | Hand labels, sentence text, model scores | Table 5 |

Run names: predicate scores were computed once (run `v2`). Run `v3` recomputes the rules from
those scores after dropping fragments under five words. Every result in the paper uses the
`v3` rules, including the neural sweep in `results/v2/rm_v2`, which recomputes rules with
the current code.

To rebuild the paper figures from the committed results:

```bash
python report/make_figures.py
```

## Citation

```
Teagan Johnson. 2026. Logical Slop Rules for Label-Efficient Reward Modeling.
Final project, Neurosymbolic AI, University of Colorado Boulder.
```

The slop taxonomy is from Shaib et al., "Measuring AI 'slop' in text" (2025).
