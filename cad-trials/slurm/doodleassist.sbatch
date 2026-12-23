#!/bin/bash
# DoodleAssist on our sketches (see cad-trials/envs/doodleassist.md for the one-time setup).
# Usage: sbatch cad-trials/slurm/doodleassist.sbatch <oneshot|edit> <input_dir> <out_dir> [extra args]

#SBATCH --partition main
#SBATCH --qos normal
#SBATCH --gpus rtx_3090:1
#SBATCH --cpus-per-task 4
#SBATCH --mem 32G
#SBATCH --time 4:00:00
#SBATCH -o cad-trials/results/slurm-doodleassist-%j.out

set -e
MODE="$1"; IN="$2"; OUT="$3"
shift 3 || { echo "usage: sbatch $0 <oneshot|edit> <input_dir> <out_dir> [extra args]" >&2; exit 1; }

cd "$(git rev-parse --show-toplevel)"
module load miniconda 2>/dev/null || true
eval "$(conda shell.bash hook)"
conda activate doodleassist
export PYTHONPATH="$PWD/cad-trials:$PYTHONPATH"
nvidia-smi --query-gpu=name,memory.total --format=csv

start=$(date +%s)
python cad-trials/experiments/doodleassist/run_doodleassist.py "$MODE" "$IN" "$OUT" "$@"
echo "took $(( $(date +%s) - start ))s"
