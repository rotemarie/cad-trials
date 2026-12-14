#!/bin/bash
# Convert DeepCAD JSON construction sequences to STEP files (input for export_drawings.sbatch).
# Usage: sbatch cad-trials/slurm/deepcad_to_step.sbatch <cad_json_dir> <step_out_dir> [sample]
#   sample: convert a fixed random subset of this many files (default 10000; 0 = all ~178k).
# Each array task handles one of NSHARDS shards; rerunning a task resumes where it stopped.

#SBATCH --partition main
#SBATCH --qos normal
#SBATCH --array 0-31
#SBATCH --cpus-per-task 1
#SBATCH --mem 4G
#SBATCH --time 2:00:00
#SBATCH -o cad-trials/results/slurm-deepcad-step-%A_%a.out

set -e

NSHARDS=32  # must match --array 0-31 above
SRC_DIR="$1"
OUT_DIR="$2"
SAMPLE="${3:-10000}"
if [ -z "$SRC_DIR" ] || [ -z "$OUT_DIR" ]; then
    echo "usage: sbatch $0 <cad_json_dir> <step_out_dir> [sample]" >&2
    exit 1
fi

# Go to repo root
cd "$(git rev-parse --show-toplevel)"

# Set up Python path and conda
export PYTHONPATH="$PWD/cad-trials:$PYTHONPATH"
module load miniconda 2>/dev/null || true
if ! command -v conda >/dev/null 2>&1; then
    # CPU nodes have no miniconda module: use the conda that submitted the job, or a usual install
    for f in "${CONDA_EXE%/bin/conda}/etc/profile.d/conda.sh" \
             "$HOME/miniconda3/etc/profile.d/conda.sh" \
             "$HOME/anaconda3/etc/profile.d/conda.sh" \
             "$HOME/miniforge3/etc/profile.d/conda.sh"; do
        if [ -f "$f" ]; then source "$f"; break; fi
    done
fi
if ! command -v conda >/dev/null 2>&1; then
    echo "conda not found: submit from a shell where 'conda activate probe-common' works" >&2
    exit 1
fi
eval "$(conda shell.bash hook)"
conda activate probe-common

python -m cad_trials.drawings.deepcad_step "$SRC_DIR" "$OUT_DIR" \
    --sample "$SAMPLE" \
    --shard "$SLURM_ARRAY_TASK_ID" \
    --nshards "$NSHARDS"
