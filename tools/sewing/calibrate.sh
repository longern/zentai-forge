#!/usr/bin/env bash
# Calibrate a proposed block in an isolated directory. Never overwrite
# either shipped block. The independent check.sh run is always separate.
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
out="${1:?Usage: bash tools/sewing/calibrate.sh NEW_DIRECTORY [--alternative] [--chromium PATH] [--swiftshader]}"
shift
alt=()
branch=primary
id=ZF-Atlas-6
if [[ "${1:-}" == --alternative ]]; then
  alt=(--alternative)
  branch=alternative
  id=ZF-Atlas-6-straight
  shift
fi
browser=("$@")
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$out"
out="$(cd "$out" && pwd)"
export MPLCONFIGDIR="$out/mpl"
model="$out/draft-source"
seed="$model/$id.zfsew"

# Keep the seed trials on the original feasible max-margin planes.
# Switch to the body-normal separator for all subsequent refinements
# and for the entire independent validation suite.
config="$src/seed.json"
replay_pair() {
  local folder="$1" file="$2" state
  shift 2
  python3 -u "$src/benchmark.py" "$folder" --block "$file" --config "$config" \
    "${browser[@]}" "$@"
  node "$src/validate-glb.mjs" "$folder"/{balanced,free}.glb >"$folder/gltf.json"
  for state in balanced free; do
    python3 "$src/verify.py" "$folder/$state.trial.json" "$folder/$state.glb" "$file" \
      >"$folder/$state.verify.json"
  done
}
# The parent mesh, the uniform subdivision and the nested join
# subdivision start with the same registration and independent solves.
advance() {
  local name="$1" resolution="$2" file="$stage/candidate.zfsew" uniform=-
  local extra=() next="$out/$name"
  shift 2
  replay_pair "$stage/base" "$file"
  if [[ "$resolution" != parent ]]; then
    python3 "$src/sweep.py" "$file" "$stage" --model "$model" --uniform
    if [[ "$resolution" != local ]]; then
      uniform="$stage/uniform"
      replay_pair "$uniform" "$uniform/refined.zfsew" --refinement "$file" "$uniform"
    fi
    if [[ "$resolution" == nested || "$resolution" == local ]]; then
      replay_pair "$stage/level2" "$stage/level2/refined.zfsew" --refinement "$file" \
        "$stage/level1" "$stage/level2"
      extra=(--nested "$stage/level1" "$stage/level2")
    fi
  fi
  python3 -u "$src/equilibrium.py" "$file" "$stage/base" "$uniform" "$next" \
    --name "$id-$name" "${extra[@]}" "$@"
  stage="$next"
}
bash "$src/rebuild.sh" "$model" "${alt[@]}"
bash "$src/calibrate-core.sh" "$seed" "$out/replay" "${browser[@]}"
if [[ "$branch" == primary ]]; then
  bash "$src/calibrate-junctions.sh" "$seed" "$model" "$out/renew" "${browser[@]}"
  stage="$out/combined"
  python3 "$src/combine.py" "$seed" "$stage" "$out/replay/polish/candidate.zfsew" \
    "$out/renew/proposal/candidate.zfsew" --name "$id-C1"
  advance R1 pair
else
  # The core solve has already written the parent trials at 'polish'.
  # Solve the parent again to keep the two branches independently runnable.
  stage="$out/replay/polish"
  advance R1 pair --lips --seam 370 --feed .078 --goal 10 --slip-weight 220 --slip-start 10.70 \
    --peak 195 --high-peak 80000 --iterations 55
fi
config="$src/refined.json"
advance Npre parent --lips --seam 560 --feed .078 --goal 9.3 --slip-weight 40 --slip-start 10.3 \
  --peak 405 --high-peak 150000 --motion .035 --shift .00065 --smoothing 1.9 --ridge .0007 \
  --low 1.06 --high 1.12 --mean 900 --iterations 65
if [[ "$branch" == primary ]]; then
  advance N2 nested --lips --goal 9.9 --motion .068 --slip-weight 245 --slip-start 10.65 --peak 325 \
    --high-peak 135000 --sliding 10000 --low 1.064 --high 1.128 --mean 950 --smoothing 2.4 \
    --iterations 60 --ridge .00073 --source --seam 510 --feed .076 --outline-goal 40 \
    --outline-weight .01 --outline-peak 21 --shift .00125 --limit 1.382
else
  advance P2 parent --lips --source --seam 470 --feed .078 --goal 9.7 --slip-weight 245 \
    --slip-start 10.45 --peak 295 --high-peak 98000 --motion .056 --shift .0012 --smoothing 1.7 \
    --ridge .0015 --low 1.063 --high 1.119 --mean 970 --sliding 6400 --iterations 65
fi
advance B1a parent --lips --source --seam 510 --feed .078 --goal 9.7 --slip-weight 275 \
  --slip-start 10.45 --peak 295 --high-peak 126000 --motion .056 --shift .0012 --smoothing 1.75 \
  --ridge .0015 --low 1.063 --high 1.119 --mean 970 --sliding 6400 --iterations 85 --bands \
  --band-mean 630 --contact --gap-weight .018 --load-weight .085 --limit 1.377 --stretch-cost 132 \
  --outline-goal 37 --outline-weight .011 --outline-peak 17 --margin-mm 1.75 --margin-weight 1850
if [[ "$branch" == primary ]]; then
  advance B2 parent --lips --source --seam 565 --feed .075 --goal 9.7 --slip-weight 320 \
    --slip-start 10.45 --peak 335 --high-peak 145000 --motion .07 --shift .0012 --smoothing 1.85 \
    --ridge .0011 --low 1.065 --high 1.12 --mean 1050 --sliding 9800 --iterations 98 --bands \
    --band-mean 715 --band-target 1.091 --band-low 1.064 --band-high 1.116 --tape \
    --tape-weight 2450 --tape-low 1.035 --tape-high 1.137 --contact --gap-weight .025 \
    --load-weight .113 --limit 1.379 --stretch-cost 145 --outline-goal 37 --outline-weight .014 \
    --outline-peak 24 --margin-mm 1.75 --margin-weight 1750
else
  advance B2b parent --lips --source --seam 1120 --feed .062 --goal 9.7 --slip-weight 320 \
    --slip-start 10.45 --peak 335 --high-peak 145000 --motion .07 --shift .0012 --smoothing 1.85 \
    --ridge .0011 --low 1.065 --high 1.12 --mean 1050 --sliding 9800 --iterations 90 --bands \
    --band-mean 715 --band-target 1.091 --band-low 1.064 --band-high 1.116 --tape \
    --tape-weight 2450 --tape-low 1.035 --tape-high 1.137 --contact --gap-weight .025 \
    --load-weight .113 --limit 1.379 --stretch-cost 145 --outline-goal 37 --outline-weight .014 \
    --outline-peak 24 --margin-mm 1.75 --margin-weight 1750
fi
if [[ "$branch" == primary ]]; then
  advance B3n local --lips --source --seam 640 --feed .075 --goal 9.2 --slip-weight 465 \
    --slip-start 10.5 --peak 385 --high-peak 235000 --motion .089 --shift .0011 --smoothing 1.75 \
    --ridge .0012 --low 1.068 --high 1.122 --mean 1100 --sliding 10500 --iterations 68 --bands \
    --band-mean 515 --band-target 1.091 --band-low 1.065 --band-high 1.118 --tape \
    --tape-weight 6900 --tape-low 1.052 --tape-high 1.126 --contact --gap-weight .017 \
    --load-weight .065 --limit 1.368 --stretch-cost 180 --outline-goal 35 --outline-weight .022 \
    --outline-peak 46 --margin-mm 1.85 --margin-weight 1650
  # Re-estimate material and surface together with the traced contour as
  # a curvature prior. Only the net is retained. Re-solve it at each stage.
  replay_pair "$stage/base" "$stage/candidate.zfsew"
  python3 -u "$src/fairing.py" "$stage/candidate.zfsew" "$stage/base" "$out/A4" --name "$id-A4"
  stage="$out/A4"
  advance B parent --lips --source --seam 880 --feed .087 --goal 9.7 --slip-weight 115 \
    --slip-start 11.25 --peak 280 --high-peak 72000 --motion .07 --shift .0012 --smoothing 2.4 \
    --ridge .0011 --low 1.065 --high 1.12 --mean 1050 --sliding 9800 --iterations 118 --bands \
    --band-mean 715 --band-target 1.091 --band-low 1.064 --band-high 1.116 --tape \
    --tape-weight 2450 --tape-low 1.035 --tape-high 1.137 --contact --gap-weight .025 \
    --load-weight .113 --limit 1.395 --stretch-cost 135 --outline-goal 44 --outline-weight .014 \
    --outline-peak 24 --margin-mm 1.75 --margin-weight 1750 --rim 1100 --rim-span 17.0 \
    --rim-size .015
  advance C parent --lips --source --seam 1020 --feed .080 --goal 9.7 --slip-weight 330 \
    --slip-start 10.45 --peak 335 --high-peak 145000 --motion .07 --shift .0012 --smoothing 1.62 \
    --ridge .0011 --low 1.065 --high 1.12 --mean 1050 --sliding 9800 --iterations 138 --bands \
    --band-mean 715 --band-target 1.091 --band-low 1.064 --band-high 1.116 --tape \
    --tape-weight 2450 --tape-low 1.035 --tape-high 1.137 --contact --gap-weight .025 \
    --load-weight .113 --limit 1.367 --stretch-cost 110 --outline-goal 45 --outline-weight .014 \
    --outline-peak 15 --margin-mm 1.75 --margin-weight 1750 --rim 950 --rim-span 23 \
    --rim-size .014
  advance D local --lips --source --seam 975 --feed .075 --goal 9.2 --slip-weight 465 \
    --slip-start 10.5 --peak 385 --high-peak 780000 --motion .089 --shift .0011 --smoothing 1.75 \
    --ridge .0012 --low 1.068 --high 1.122 --mean 1100 --sliding 10500 --iterations 124 --bands \
    --band-mean 515 --band-target 1.091 --band-low 1.065 --band-high 1.118 --tape \
    --tape-weight 6900 --tape-low 1.052 --tape-high 1.126 --contact --gap-weight .017 \
    --load-weight .065 --limit 1.363 --stretch-cost 180 --outline-goal 44 --outline-weight .022 \
    --outline-peak 18 --margin-mm 1.85 --margin-weight 1650 --rim 1300 --rim-span 21 \
    --rim-size .012 --rim-fan 1.75
  # Use only the body landmarks and the wrapped surface. Do not change
  # the original trace, correspondences or any garment seam pairings.
  python3 -u "$src/fit_digits.py" "$stage/candidate.zfsew" "$model" "$out/fingers" --name "$id-fingers"
  stage="$out/fingers"
  # Feed both actual poses back to the material optimizer. Only the new
  # paper moves to the next stage. The full trials run again in check.sh.
  replay_pair "$stage/base" "$stage/candidate.zfsew"
  python3 -u "$src/relieve_load.py" "$stage/candidate.zfsew" "$stage/base" "$model" \
    "$out/relieved" --name "$id-relieved"
  stage="$out/relieved"
else
  advance B3a parent --lips --source --seam 1030 --feed .063 --goal 9.2 --slip-weight 465 \
    --slip-start 10.5 --peak 385 --high-peak 180000 --motion .089 --shift .0011 --smoothing 1.75 \
    --ridge .0012 --low 1.068 --high 1.122 --mean 1100 --sliding 10500 --iterations 95 --bands \
    --band-mean 515 --band-target 1.091 --band-low 1.065 --band-high 1.118 --tape \
    --tape-weight 6400 --tape-low 1.052 --tape-high 1.126 --contact --gap-weight .035 \
    --load-weight .145 --limit 1.368 --stretch-cost 180 --outline-goal 35 --outline-weight .022 \
    --outline-peak 53 --margin-mm 1.85 --margin-weight 1650
fi
mkdir -p "$out/prior"
python3 "$src/finish.py" "$seed" "$stage/candidate.zfsew" "$out/prior/$id.zfsew" --branch "$branch"
bash "$src/calibrate-routes.sh" "$out/prior/$id.zfsew" "$out/routed" "${browser[@]}"
cp "$out/routed/$id".{zfsew,zfmap,provenance.json} "$out/"
echo "Proposed $out/$id.zfsew. Run check.sh separately to test it."
