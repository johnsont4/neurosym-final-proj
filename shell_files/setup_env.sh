#!/bin/bash
# One-time env setup. Run interactively on a compile node, not via sbatch:
#   acompile   (CURC compile node; elsewhere just run it on a machine with internet)
#   bash shell_files/setup_env.sh
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
# Optional per-machine paths (gitignored); see shell_files/local.env.example.
[ -f "$PROJECT_ROOT/shell_files/local.env" ] && source "$PROJECT_ROOT/shell_files/local.env"
ENV_NAME="${ENV_NAME:-neurosym-slop}"
DATA_DIR="${DATA_DIR:-$PROJECT_ROOT/data/helpsteer2}"
RUN_ROOT="${RUN_ROOT:-$PROJECT_ROOT/runs}"
RUN_DIR="${RUN_DIR:-$RUN_ROOT/full}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

cd "$PROJECT_ROOT"
type module >/dev/null 2>&1 && module load miniforge || true  # CURC; drop or change elsewhere
CONDA_BASE="$(conda info --base)"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
[ -f "${CONDA_BASE}/etc/profile.d/mamba.sh" ] && source "${CONDA_BASE}/etc/profile.d/mamba.sh" || true

mamba create -y -n "$ENV_NAME" python=3.11
mamba activate "$ENV_NAME"

pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# Dataset to $DATA_DIR, model weights to $HF_HOME (needs internet).
mkdir -p "$DATA_DIR"
PYTHONPATH="$PROJECT_ROOT" python scripts/prefetch.py --data-dir "$DATA_DIR"
python -c "import torch; print('torch', torch.__version__, 'cuda build', torch.version.cuda)"
