#!/bin/bash
# GPU job: sentence splitting + cached predicate scores (scripts/score_predicates.py).
#
# Usage:
#   sbatch shell_files/score_predicates.sh                       # full run -> $RUN_DIR
#   sbatch shell_files/score_predicates.sh --limit 50 --run-dir "$RUN_ROOT/smoke"
#
# Stages skip if their output exists, so resubmitting after a timeout resumes.
#
# The log directory must exist before submission:
#   mkdir -p shell_files/job_logs

#SBATCH --job-name=slop-predicates
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --account=blanca-clearlab1
#SBATCH --partition=blanca-clearlab1
#SBATCH --qos=blanca-clearlab1
#SBATCH --gres=gpu:1
#SBATCH --output=shell_files/job_logs/%x-%j.out

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
# Optional per-machine paths (gitignored); see shell_files/local.env.example.
[ -f "$PROJECT_ROOT/shell_files/local.env" ] && source "$PROJECT_ROOT/shell_files/local.env"
ENV_NAME="${ENV_NAME:-neurosym-slop}"
DATA_DIR="${DATA_DIR:-$PROJECT_ROOT/data/helpsteer2}"
RUN_ROOT="${RUN_ROOT:-$PROJECT_ROOT/runs}"
RUN_DIR="${RUN_DIR:-$RUN_ROOT/full}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
ENTRYPOINT="scripts/score_predicates.py"

# 1. Provenance
echo "job:  ${SLURM_JOB_ID:-none} on $(hostname)"
echo "git:  $(git -C "$PROJECT_ROOT" rev-parse --short HEAD 2>/dev/null || echo 'not a repo')"
echo "args: $*"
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

# 5. Backends, caches, imports
export TRANSFORMERS_NO_TF=1
export TRANSFORMERS_NO_FLAX=1
export WANDB_DISABLED=true
export PYTHONPATH="$PROJECT_ROOT"

# 6. Run. A later --run-dir in "$@" overrides the default (argparse keeps the last one).
python "$ENTRYPOINT" --data-dir "$DATA_DIR" --run-dir "$RUN_DIR" "$@"
