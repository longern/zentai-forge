#!/usr/bin/env bash
# Generate a new unapproved torso candidate from a draft block.
# Every change of the paper is followed by both full WebGPU simulations.
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
seed="${1:?Usage: bash tools/sewing/calibrate-core.sh DRAFT.zfsew FOLDER [--chromium PATH] [--swiftshader]}"
work="${2:?Specify a separate working folder}"
shift 2
mkdir -p "$work"
work="$(cd "$work" && pwd)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$work/mpl"
last="$work/draft"
mkdir -p "$last"
cp "$seed" "$last/candidate.zfsew"
for phase in draft rings wide polish; do
  current="$work/$phase"
  if [[ "$phase" != draft ]]; then
    option=()
    if [[ "$phase" != rings ]]; then option=("--$phase"); fi
    python3 -u "$src/distribute.py" "$last/candidate.zfsew" "$last/base" "$current" "${option[@]}"
  fi
  python3 -u "$src/benchmark.py" "$current/base" --config "$src/seed.json" --block "$current/candidate.zfsew" "$@"
  python3 "$src/ring_load.py" "$current/base"/{balanced,free}
  node "$src/validate-glb.mjs" "$current/base"/*.glb >"$current/gltf.json"
  for state in balanced free; do
    sample="$current/base/$state"
    python3 "$src/verify.py" "$sample.trial.json" "$sample.glb" "$current/candidate.zfsew" >"$sample.verify.json"
  done
  last="$current"
done
echo "Inspect $last/base before combining material changes or running check.sh."
