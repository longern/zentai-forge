#!/usr/bin/env bash
# Full local run or geometry replay without re-solving the GPU or planar states.
set -euo pipefail
shopt -s nullglob
src="$(cd "$(dirname "$0")" && pwd)"
work="${1:?Usage: bash tools/sewing/check.sh WORKDIR [--audit-only | --chromium /path --swiftshader]}"
shift
mkdir -p "$work"
work="$(cd "$work" && pwd)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$work/mpl"
main="$(realpath "${ZF_BLOCK:-$src/../../public/cuts/ZF-Atlas-6.zfsew}")"
other="$(realpath "${ZF_SECOND_BLOCK:-$src/fixtures/ZF-Atlas-6-straight.zfsew}")"
replay=()
layers=(--solve-layers)
printf '%s\n' '{"state":"incomplete","productionReady":false}' >"$work/verdict.json"
if [[ "${1:-}" == --audit-only ]]; then
  [[ "$#" == 1 ]] || { echo 'Run --audit-only without browser flags.' >&2; exit 2; }
  replay=(--audit-only)
  layers=()
  # The archived projection conformance test is a record of the original
  # adapter. Only a fresh full run exercises that kernel on the new host.
  test -s "$work/projection.json"
else
  # Rebuild both pre-registration paper graphs from source, independently
  # of the fitted .zfsew files. Full re-calibration is a separate step.
  for branch in primary alternate; do
    input="$work/$branch-source"
    mkdir -p "$input"
    flag=()
    if [[ "$branch" == alternate ]]; then flag=(--alternative); fi
    (cd "$input"; node --experimental-strip-types "$src/prepare.mjs"
      python3 "$src/pattern.py" "${flag[@]}")
  done
  python3 "$src/projector.py" "$work/projection.json" "$@"
fi
cd "$work"
python3 "$src/lineage.py" "$main" "$other" lineage.json
python3 "$src/ambiguity.py" alternate-source/polylines.json ambiguity.json
python3 "$src/fork_audit.py" "$main" >fork.json
python3 "$src/fork_audit.py" "$other" >fork-other.json
python3 "$src/accept.py" cases --block "$main" "$@"
python3 "$src/roles.py" alternate-source/polylines.json cases/base/reference.trial.json roles.json
if [[ "${#replay[@]}" == 0 ]]; then
  python3 "$src/benchmark.py" second --config "$src/alternate.json" --block "$other" "$@"
fi
python3 "$src/review.py" cases/base --block "$main" --other second --other-block "$other" "${layers[@]}"
python3 "$src/trace_arcs.py" --traces alternate-source/polylines.json cases/base/reference second/reference
python3 "$src/widths.py" widths.json --compare-report cases/base/{raw150,raw180,reference,raw210,raw243,balanced,free}
python3 "$src/loop_bound.py" cases/base/reference second/reference "${replay[@]}"
python3 "$src/silhouette.py" cases/base/{balanced,reference} second/{balanced,reference}
python3 "$src/lines.py" cases/base/{balanced,reference} second/{balanced,reference}
python3 "$src/loosen.py" cases/base/{balanced,reference} "${replay[@]}"
python3 "$src/turn.py" cases/base/{balanced,reference} "${replay[@]}"
python3 "$src/seam_layers.py" cases/base/{balanced,reference}
python3 "$src/visibility.py" cases/base/{balanced,reference} --rolls
python3 "$src/visibility.py" second/{balanced,reference}
for i in balanced reference; do python3 "$src/photo.py" "cases/base/$i"; done
python3 "$src/mapping.py" --model alternate-source cases/base/{balanced,free,reference} second/{balanced,free,reference}
python3 "$src/cutstock.py" cases/base/{balanced,reference}
python3 "$src/print_extent.py" cases/base/balanced
python3 "$src/challenge.py" cases/base/balanced "$main" --layer cases/base/balanced
python3 -u "$src/table.py" cases/base/{reference,balanced} "${replay[@]}"
python3 "$src/pose_bound.py" cases/base/{reference,balanced}
python3 "$src/camera.py" cases/base/{reference,balanced} "${replay[@]}"
node "$src/validate-glb.mjs" cases/{base,contact,adjusted,adjusted/contact}/*.glb second/*.glb > gltf.json
python3 "$src/multilevel.py" mesh --block "$main" --coarse cases/base --model alternate-source --uniform --expect-pass "$@"
python3 "$src/alignment.py" cases/base mesh
python3 "$src/ring_load.py" cases/base/{balanced,free,reference} mesh/{level1,level2,uniform}/{balanced,free} second/{balanced,free}
python3 "$src/sections.py" cases/base/{balanced,free,reference} mesh/{level1,level2,uniform}/{balanced,free} second/{balanced,free}
python3 "$src/chords.py" cases/base/{balanced,free}
python3 "$src/clearance.py" --model alternate-source cases/base/{balanced,free,reference} mesh/uniform/{balanced,free} second/{balanced,free}
python3 "$src/joins.py" cases/base/{reference,balanced,free} mesh/uniform/{balanced,free} second/{balanced,free}
python3 "$src/reaction.py" cases/base/{reference,balanced,free} mesh/{level1,level2,uniform}/{balanced,free} second/{balanced,free}
python3 "$src/verdict.py" . --block "$main" --other-block "$other" "${replay[@]}"
echo "Digital checks in $work. See verdict.json, cases/audit.json and cases/base/review.json. No print approval."
