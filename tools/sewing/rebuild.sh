#!/usr/bin/env bash
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
work="${1:-$(mktemp -d)}"
mkdir -p "$work"
cd "$work"
echo "Working files and candidate block will be in $PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$PWD/mpl"
node --experimental-strip-types "$src/prepare.mjs"
python3 "$src/pattern.py" "${@:2}"
g++ -march=native -O3 -std=c++17 -fopenmp -shared -fPIC "$src/kernels.cpp" -o kernels.so
python3 -u "$src/register.py"
python3 -u "$src/grade.py"
python3 -u "$src/settle.py"
python3 "$src/pack.py"
