#!/bin/bash
# GPU job: sentence splitting + cached predicate scores (scripts/score_predicates.py).
#
# Usage:
#   sbatch shell_files/score_predicates.sh                       # full run -> $RUN_ROOT/full
#   sbatch shell_files/score_predicates.sh --limit 50 --run-dir /pl/active/blast-data/teagan/neurosym/runs/smoke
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

PROJECT_ROOT="/projects/tejo9855/neurosym-final-proj"
ENV_NAME="neurosym-slop"
ENTRYPOINT="scripts/score_predicates.py"
DATA_DIR="/pl/active/blast-data/teagan/neurosym/data/helpsteer2"
RUN_ROOT="/pl/active/blast-data/teagan/neurosym/runs"

# 1. Provenance
echo "job:  ${SLURM_JOB_ID:-none} on $(hostname)"
echo "git:  $(git -C "$PROJECT_ROOT" rev-parse --short HEAD 2>/dev/null || echo 'not a repo')"
echo "args: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

cd "$PROJECT_ROOT"

# 2. Modules
module load miniforge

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
export HF_HOME="/scratch/alpine/$USER/hf_cache"
export PYTHONPATH="$PROJECT_ROOT"

# 6. Run. A later --run-dir in "$@" overrides the default (argparse keeps the last one).
python "$ENTRYPOINT" --data-dir "$DATA_DIR" --run-dir "$RUN_ROOT/full" "$@"
