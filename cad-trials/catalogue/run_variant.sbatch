#!/bin/bash
# One input variant at one resolution, one process per sketch (avoids GPU memory build-up).
# Usage (from the run folder): sbatch run_variant.sbatch <images dir> <resize_to>
#   e.g. sbatch run_variant.sbatch images_dark 1024   -> out_images_dark_1024/

#SBATCH --partition main
#SBATCH --qos normal
#SBATCH --gpus rtx_3090:1
#SBATCH --cpus-per-task 4
#SBATCH --mem 32G
#SBATCH --time 8:00:00
#SBATCH -o variant-%j.out

IMAGES="$1"; RES="$2"
module load miniconda 2>/dev/null || true
eval "$(conda shell.bash hook)"
conda activate deepsketch
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SAMPLE="$PWD"
OUT="$SAMPLE/out_${IMAGES}_${RES}"
mkdir -p "$OUT"
FAILED="$SAMPLE/failed_${IMAGES}_${RES}.txt"
: > "$FAILED"
cd ~/Deep-Sketch-Vectorization
echo "variant $IMAGES at $RES"

for img in "$SAMPLE/$IMAGES"/*.png; do
  stem=$(basename "$img" .png)
  [ -f "$OUT/svg_full/${stem}_final.svg" ] && continue
  one=$(mktemp -d)
  ln -s "$img" "$one/"
  start=$(date +%s)
  if python predict_s1.py --input "$one" --output "$OUT" --device cuda --resize_to "$RES" --refine --rdp \
       > "$one/log.txt" 2>&1; then
    echo "ok   $stem $(( $(date +%s) - start ))s"
  else
    echo "FAIL $stem: $(grep -m1 -E 'Error|error' "$one/log.txt")"
    echo "$stem" >> "$FAILED"
  fi
  rm -rf "$one"
done
echo "done: $(ls "$OUT"/svg_full/*_final.svg | wc -l) outputs, $(wc -l < "$FAILED") failed"
