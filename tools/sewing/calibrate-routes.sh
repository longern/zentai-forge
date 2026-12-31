#!/usr/bin/env bash
# Starting from the original registration, move the initial cloth, then
# hold the new registration fixed while revising only the material metric.
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
parent="$(realpath "${1:?Usage: bash tools/sewing/calibrate-routes.sh PRIOR_BLOCK NEW_DIRECTORY [--chromium PATH] [--swiftshader]}")"
out="${2:?Provide an isolated output directory}"
shift 2
browser=("$@")
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$out"
out="$(cd "$out" && pwd)"
export MPLCONFIGDIR="$out/mpl"
name="$(cd "$src"; python3 -c 'import sys; from pathlib import Path; from block import decode; print(decode(Path(sys.argv[1]))["header"]["id"])' "$parent")"
case "$name" in
  ZF-Atlas-6|ZF-Atlas-6-straight) ;;
  *) echo "Unsupported source block." >&2; exit 2 ;;
esac
test "$parent" != "$out/$name.zfsew"
mkdir -p "$out/body"
(cd "$out/body"; node --experimental-strip-types "$src/prepare.mjs")
python3 -u "$src/route_design.py" register "$parent" "$out/body" "$out" --verbose
registered="$out/registered.zfsew"
trial_pair() {
  local pair="$1" block="$2" state
  shift 2
  python3 -u "$src/benchmark.py" "$pair" --block "$block" --config "$src/refined.json" "${browser[@]}" "$@"
  node "$src/validate-glb.mjs" "$pair"/{balanced,free}.glb >"$pair/gltf.json"
  for state in balanced free; do
    python3 "$src/verify.py" "$pair/$state.trial.json" "$pair/$state.glb" "$block" >"$pair/$state.verify.json"
  done
}
trial_pair "$out/initial" "$registered"
python3 -u "$src/route_design.py" grade "$registered" "$out/initial" "$out/first"
first="$out/first/candidate.zfsew"
trial_pair "$out/first/trials" "$first"
python3 -u "$src/route_design.py" grade "$first" "$out/first/trials" "$out/final" --contact
# The initial fit is too coarse to measure small-radius finger webs. Use
# both states of both finer trials to redistribute material on the parent.
graded="$out/final/candidate.zfsew"
trial_pair "$out/final/trials" "$graded"
fine="$out/junctions/level1"
python3 "$src/sweep.py" "$graded" "$out/junctions" --model "$out/body" --levels 1
trial_pair "$fine" "$fine/refined.zfsew" --refinement "$graded" "$fine"
python3 -u "$src/route_design.py" webs "$graded" "$fine" "$out/webs"
# The continuous heel has no dart to ease. Give both candidates identical
# feed, junction and traction passes without changing their seam graphs.
darts="$out/webs/candidate.zfsew"
if [[ "$name" == ZF-Atlas-6 ]]; then
  python3 -u "$src/route_design.py" heels "$graded" "$out/final/trials" "$darts" "$out/heel"
  darts="$out/heel/candidate.zfsew"
fi
# Correct differential feed on the flat net. Measure tensile directions
# during closure as well as after welding, including at the narrow webs.
study="$out/feed"
trial_pair "$study/coarse" "$darts"
python3 "$src/sweep.py" "$darts" "$study" --model "$out/body" --levels 1 --uniform
python3 -c 'import json,sys; print(json.dumps({"free":json.load(open(sys.argv[1]))["free"]}))' \
  "$src/refined.json" >"$study/free.json"
for finer in "$study/level1" "$study/uniform"; do
  python3 -u "$src/benchmark.py" "$finer" --block "$finer/refined.zfsew" --config "$study/free.json" \
    --refinement "$darts" "$finer" "${browser[@]}"
  node "$src/validate-glb.mjs" "$finer/free.glb" >"$finer/gltf.json"
  python3 "$src/verify.py" "$finer/free.trial.json" "$finer/free.glb" "$finer/refined.zfsew" >"$finer/free.verify.json"
done
python3 -u "$src/route_design.py" ease "$darts" "$study/coarse" "$study/level1" "$study/uniform" "$out/balanced"
# Check the balanced net on nested meshes. All junctions use the same
# warning strain. Propagate any local material change across both lips.
net="$out/balanced/candidate.zfsew"
levels="$out/refit"
python3 "$src/sweep.py" "$net" "$levels" --model "$out/body"
trial_pair "$levels/level1" "$levels/level1/refined.zfsew" --refinement "$net" "$levels/level1"
trial_pair "$levels/level2" "$levels/level2/refined.zfsew" --refinement "$net" "$levels/level1" "$levels/level2"
python3 -u "$src/route_design.py" junctions "$net" "$levels/level1" "$levels/level2" "$out/settled"
# Only vary the two ankle/foot rest charts after both standing fits pass.
# Do not carry over the load predictions as simulated results.
settled="$out/settled/candidate.zfsew"
trial_pair "$out/settled/trials" "$settled"
python3 -u "$src/route_design.py" traction "$settled" "$out/settled/trials" "$out/traction"
# Length-matched lips can still form a ridge on a tight bend. Let both
# layers settle, change only the rest metric, then remeasure actual feed.
candidate="$out/traction/candidate.zfsew"
trial_pair "$out/traction/trials" "$candidate"
python3 -u "$src/route_design.py" seat "$candidate" "$out/traction/trials" "$out/seated"
candidate="$out/seated/candidate.zfsew"
trial_pair "$out/seated/trials" "$candidate"
python3 -u "$src/route_design.py" feed "$candidate" "$out/seated/trials" "$out/finished"
python3 "$src/route_design.py" record "$parent" "$registered" "$out/finished/candidate.zfsew" "$out/$name.zfsew"
python3 -u "$src/transfer/build.py" --block "$out/$name.zfsew" --out "$out/$name.zfmap"
echo "Candidate in $out. Run the independent checks before using it."
