#!/bin/bash
# Baseline catalogue: off-the-shelf Deep Sketch Vectorization on the CADSketchNet sample,
# at the default 512px long edge and at 1024px.
# Usage (from the folder holding images/): sbatch run_baseline.sbatch

#SBATCH --partition main
#SBATCH --qos normal
#SBATCH --gpus rtx_3090:1
#SBATCH --cpus-per-task 4
#SBATCH --mem 24G
#SBATCH --time 4:00:00
#SBATCH -o baseline-%j.out

set -e
module load miniconda 2>/dev/null || true
eval "$(conda shell.bash hook)"
conda activate deepsketch

SAMPLE="$PWD"
cd ~/Deep-Sketch-Vectorization
nvidia-smi --query-gpu=name,memory.total --format=csv

for RES in 512 1024; do
  echo "=== resize_to $RES ==="
  mkdir -p "$SAMPLE/out_$RES"
  start=$(date +%s)
  python predict_s1.py --input "$SAMPLE/images" --output "$SAMPLE/out_$RES" \
         --device cuda --resize_to "$RES" --refine --rdp
  echo "resize_to $RES took $(( $(date +%s) - start ))s"
done
