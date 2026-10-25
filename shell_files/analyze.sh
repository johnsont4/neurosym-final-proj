#!/bin/bash
# CPU job: rule features, rules-only / length-only fits, analyses (scripts/analyze.py).
# Run after score_predicates.sh finishes on the same run dir.
#
# Usage:
#   sbatch shell_files/analyze.sh                                                  # $RUN_ROOT/full
#   sbatch shell_files/analyze.sh --run-dir /pl/active/blast-data/teagan/neurosym/runs/smoke
#   sbatch --dependency=afterok:<predicates job id> shell_files/analyze.sh
#
# The log directory must exist before submission:
#   mkdir -p shell_files/job_logs

#SBATCH --job-name=slop-analyze
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --account=blanca-clearlab1
#SBATCH --partition=blanca-clearlab1
#SBATCH --qos=blanca-clearlab1
#SBATCH --output=shell_files/job_logs/%x-%j.out

set -euo pipefail

PROJECT_ROOT="/projects/tejo9855/neurosym-final-proj"
ENV_NAME="neurosym-slop"
ENTRYPOINT="scripts/analyze.py"
RUN_ROOT="/pl/active/blast-data/teagan/neurosym/runs"

# 1. Provenance
echo "job:  ${SLURM_JOB_ID:-none} on $(hostname)"
echo "git:  $(git -C "$PROJECT_ROOT" rev-parse --short HEAD 2>/dev/null || echo 'not a repo')"
echo "args: $*"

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

# 5. Imports
export PYTHONPATH="$PROJECT_ROOT"

# 6. Run. A later --run-dir in "$@" overrides the default.
python "$ENTRYPOINT" --run-dir "$RUN_ROOT/full" "$@"
