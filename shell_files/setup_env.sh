#!/bin/bash
# One-time env setup. Run interactively on a compile node, not via sbatch:
#   acompile
#   bash shell_files/setup_env.sh
set -euo pipefail

PROJECT_ROOT="/projects/tejo9855/neurosym-final-proj"
ENV_NAME="neurosym-slop"
export HF_HOME="/scratch/alpine/$USER/hf_cache"
DATA_DIR="/pl/active/blast-data/teagan/neurosym/data/helpsteer2"

cd "$PROJECT_ROOT"
module load miniforge
CONDA_BASE="$(conda info --base)"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
[ -f "${CONDA_BASE}/etc/profile.d/mamba.sh" ] && source "${CONDA_BASE}/etc/profile.d/mamba.sh" || true

mamba create -y -n "$ENV_NAME" python=3.11
mamba activate "$ENV_NAME"

pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# Dataset to PetaLibrary, model weights to the scratch HF cache (compile nodes have internet).
mkdir -p "$DATA_DIR"
PYTHONPATH="$PROJECT_ROOT" python scripts/prefetch.py --data-dir "$DATA_DIR"
python -c "import torch; print('torch', torch.__version__, 'cuda build', torch.version.cuda)"
