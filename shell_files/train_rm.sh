#!/bin/bash
# GPU job array: neural reward models across label budgets (scripts/train_rm.py).
# One array task per model variant, each on its own MIG slice, so they run in parallel.
#
# Usage:
#   sbatch --array=0 shell_files/train_rm.sh --smoke                 # ~5 min pipeline check, bt only
#   sbatch shell_files/train_rm.sh                                   # all 4 variants, overnight
#   sbatch --array=1,3 shell_files/train_rm.sh --seeds 0 1 2 3 4     # extra flags pass through
#
# Finished (model, budget, seed) runs are skipped, so resubmitting after a timeout resumes.
# Results: $RUN_DIR/rm_v2/results_<model>.jsonl, val rewards in $RUN_DIR/rm_v2/preds/.
# Run 1 (joint training from w = 0) is in $RUN_DIR/rm; see the train_rm.py docstring for its flags.
#
# The log directory must exist before submission:
#   mkdir -p shell_files/job_logs

#SBATCH --job-name=slop-rm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --account=blanca-clearlab1
#SBATCH --partition=blanca-clearlab1
#SBATCH --qos=blanca-clearlab1
#SBATCH --gres=gpu:h100_3g.40gb:1
#SBATCH --array=0-3
#SBATCH --output=shell_files/job_logs/%x-%A_%a.out

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
# Optional per-machine paths (gitignored); see shell_files/local.env.example.
[ -f "$PROJECT_ROOT/shell_files/local.env" ] && source "$PROJECT_ROOT/shell_files/local.env"
ENV_NAME="${ENV_NAME:-neurosym-slop}"
DATA_DIR="${DATA_DIR:-$PROJECT_ROOT/data/helpsteer2}"
RUN_ROOT="${RUN_ROOT:-$PROJECT_ROOT/runs}"
RUN_DIR="${RUN_DIR:-$RUN_ROOT/full}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
ENTRYPOINT="scripts/train_rm.py"

MODELS=(bt length rules_mean rules_mean+length rules_sum rules_sum+length)
MODEL="${MODELS[${SLURM_ARRAY_TASK_ID:-0}]}"

# 1. Provenance
echo "job:   ${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-none}}_${SLURM_ARRAY_TASK_ID:-0} on $(hostname)"
echo "git:   $(git -C "$PROJECT_ROOT" rev-parse --short HEAD 2>/dev/null || echo 'not a repo')"
echo "model: $MODEL"
echo "args:  $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

cd "$PROJECT_ROOT"

# 2. Modules
type module >/dev/null 2>&1 && module load miniforge || true  # CURC; drop or change elsewhere

# 3. Environment
CONDA_BASE="$(conda info --base)"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
[ -f "${CONDA_BASE}/etc/profile.d/mamba.sh" ] && source "${CONDA_BASE}/etc/profile.d/mamba.sh" || true
mamba activate "$ENV_NAME"
python -c "import sys; print('python:', sys.executable)"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

# 4. Threads
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export TOKENIZERS_PARALLELISM=false

# 5. Backends, caches, imports
export TRANSFORMERS_NO_TF=1
export TRANSFORMERS_NO_FLAX=1
export WANDB_DISABLED=true
export PYTHONPATH="$PROJECT_ROOT"

# 6. Run. Flags in "$@" come last, so they override these defaults.
python "$ENTRYPOINT" --run-dir "$RUN_DIR" --model "$MODEL" "$@"
