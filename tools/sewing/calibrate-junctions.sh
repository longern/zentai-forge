#!/usr/bin/env bash
# Infer the paper correction from both welded and unjoined lips at the
# second level, then take a smaller step after re-solving both states.
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
seed="${1:?Usage: bash tools/sewing/calibrate-junctions.sh DRAFT.zfsew MODEL FOLDER [--chromium PATH] [--swiftshader]}"
model="${2:?Specify the directory created by prepare.mjs}"
work="${3:?Specify a separate working folder}"
shift 3
mkdir -p "$work"
work="$(cd "$work" && pwd)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$work/mpl"
base="$work/draft"
mkdir -p "$base"
cp "$seed" "$base/candidate.zfsew"
for name in draft relief; do
  current="$work/$name"
  block="$current/candidate.zfsew"
  level="$current/level2"
  python3 -u "$src/sweep.py" "$block" "$current" --model "$model"
  python3 -u "$src/benchmark.py" "$level" --config "$src/seed.json" --block "$level/refined.zfsew" \
    --refinement "$block" "$current/level1" "$level" "$@"
  node "$src/validate-glb.mjs" "$level"/*.glb >"$level/gltf.json"
  for state in balanced free; do
    sample="$level/$state"
    python3 "$src/verify.py" "$sample.trial.json" "$sample.glb" "$level/refined.zfsew" >"$sample.verify.json"
  done
  if [[ "$name" == draft ]]; then
    python3 -u "$src/relief.py" "$work/relief" "$current/level1" "$level" --block "$block" --plan .335 --angle 260
  else
    python3 -u "$src/relief.py" "$work/proposal" "$current/level1" "$level" --block "$block" --plan .405 --angle 360 --length 5
  fi
done
echo "Proposed junction material change in $work/proposal. Verify the complete garment independently."
