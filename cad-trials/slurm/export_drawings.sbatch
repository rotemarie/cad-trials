#!/bin/bash
# Export clean 2D drawings (5 views, SVG + edge JSON) for every STEP part in a folder.
# Usage: sbatch cad-trials/slurm/export_drawings.sbatch <step_dir> <out_dir> <abc|deepcad>
# Each array task handles one of NSHARDS shards; rerunning a task resumes where it stopped.
# To rerun only some tasks: sbatch --array=5,17 cad-trials/slurm/export_drawings.sbatch ...
# (the shard count stays NSHARDS, not the number of tasks in the rerun).

#SBATCH --partition main
#SBATCH --qos normal
#SBATCH --array 0-31
#SBATCH --cpus-per-task 2
#SBATCH --mem 8G
#SBATCH --time 6:00:00
#SBATCH -o cad-trials/results/slurm-export-%A_%a.out

set -e

NSHARDS=32  # must match --array 0-31 above
STEP_DIR="$1"
OUT_DIR="$2"
SOURCE="$3"
if [ -z "$STEP_DIR" ] || [ -z "$OUT_DIR" ] || [ -z "$SOURCE" ]; then
    echo "usage: sbatch $0 <step_dir> <out_dir> <abc|deepcad>" >&2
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

python -m cad_trials.drawings.export "$STEP_DIR" "$OUT_DIR" \
    --source "$SOURCE" \
    --shard "$SLURM_ARRAY_TASK_ID" \
    --nshards "$NSHARDS"
