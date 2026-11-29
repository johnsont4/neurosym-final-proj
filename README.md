# Logical slop rules for label-efficient reward modeling

Soft-logic slop rules (Redundant, Restates, Irrelevant, Slop) over neural predicates
(roberta-large-mnli entailment, MS MARCO MiniLM relevance), used as reward features on
HelpSteer2-Preference.

## Layout

- `slop/` data loading, sentence splitting, predicates, soft-logic rules
- `scripts/score_predicates.py` GPU: sentences + cached predicate scores (parquet)
- `scripts/analyze.py` CPU: rule features, rules-only / length-only Bradley-Terry fits, ablations, attribute correlations, qualitative dump, hand-label sample
- `scripts/annotate.py` local browser UI for hand-labeling (`python scripts/annotate.py`); labels go to `results/v2/hand_labels.jsonl`
- `shell_files/` Blanca sbatch scripts and one-time env setup
- `notebooks/explore.ipynb` local exploration of results (v1 vs v2, sentence browser, pair viewer, slices, hand-label P/R). Needs `results/<run>/data/*.parquet` copied from the run dir.

## Running on Blanca

```bash
cd /projects/tejo9855/neurosym-final-proj && git pull
acompile && bash shell_files/setup_env.sh            # once
module load slurm/blanca && mkdir -p shell_files/job_logs

# smoke test (50 pairs per split)
SMOKE=/pl/active/blast-data/teagan/neurosym/runs/smoke
jid=$(sbatch --parsable shell_files/score_predicates.sh --limit 50 --run-dir $SMOKE)
sbatch --dependency=afterok:$jid shell_files/analyze.sh --run-dir $SMOKE

# full run
jid=$(sbatch --parsable shell_files/score_predicates.sh)
sbatch --dependency=afterok:$jid shell_files/analyze.sh
```

Data and runs live on PetaLibrary: HelpSteer2 in `/pl/active/blast-data/teagan/neurosym/data/helpsteer2/`, runs in
`/pl/active/blast-data/teagan/neurosym/runs/{smoke,full}/` with results in `results/` (`summary.md` first).
Model weights stay in the scratch HF cache (`/scratch/alpine/$USER/hf_cache`).
