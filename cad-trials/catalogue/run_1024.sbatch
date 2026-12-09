#!/bin/bash
# 1024px run, one process per sketch so GPU memory is released between sketches.
# Skips sketches already done; records any that still fail in failed_1024.txt.
# Usage (from the folder holding images/): sbatch run_1024.sbatch

#SBATCH --partition main
#SBATCH --qos normal
#SBATCH --gpus rtx_3090:1
#SBATCH --cpus-per-task 4
#SBATCH --mem 32G
#SBATCH --time 8:00:00
#SBATCH -o run1024-%j.out

module load miniconda 2>/dev/null || true
eval "$(conda shell.bash hook)"
conda activate deepsketch
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SAMPLE="$PWD"
OUT="$SAMPLE/out_1024"
mkdir -p "$OUT"
: > "$SAMPLE/failed_1024.txt"
cd ~/Deep-Sketch-Vectorization

for img in "$SAMPLE"/images/*.png; do
  stem=$(basename "$img" .png)
  [ -f "$OUT/svg_full/${stem}_final.svg" ] && continue
  one=$(mktemp -d)
  ln -s "$img" "$one/"
  start=$(date +%s)
  if python predict_s1.py --input "$one" --output "$OUT" --device cuda --resize_to 1024 --refine --rdp \
       > "$one/log.txt" 2>&1; then
    echo "ok   $stem $(( $(date +%s) - start ))s"
  else
    echo "FAIL $stem: $(grep -m1 -E 'Error|error' "$one/log.txt")"
    echo "$stem" >> "$SAMPLE/failed_1024.txt"
  fi
  rm -rf "$one"
done
echo "done: $(ls "$OUT"/svg_full/*_final.svg | wc -l) outputs, $(wc -l < "$SAMPLE/failed_1024.txt") failed"
