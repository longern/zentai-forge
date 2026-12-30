#!/usr/bin/env bash
# Rebuild geometry, pairing, reaction, image and convergence checks from
# saved trials. Output summaries in WORKDIR will be replaced.
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
exec bash "$src/check.sh" "${1:?Usage: bash tools/sewing/recheck.sh WORKDIR}" --audit-only
