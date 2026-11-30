#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
exec >results/gpu-run.log 2>&1
trap 'echo "GPU job exit=$? at $(date -Iseconds)"' EXIT
export EDGE_RUNTIME="${EDGE_RUNTIME:-${TMPDIR:-/tmp}/ece226-final-runtime}"
mkdir -p "$EDGE_RUNTIME"
export HF_HOME="$EDGE_RUNTIME/model-cache"
export TRITON_CACHE_DIR="$EDGE_RUNTIME/triton" OMP_NUM_THREADS=2
py="$EDGE_RUNTIME/venv/bin/python"
if ! test -f "$EDGE_RUNTIME/stage-complete"; then bash work/stage.sh; fi
export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total,memory.used --format=csv
run() {
 echo "$(date -Iseconds) $*"
 "$py" -u work/bench.py "$2" "$3" --phase "$1" --inputs results/pg19-inputs.json --out results/dsmlp
}
for length in 1024 8192; do
 for kind in mamba transformer; do run pilot "$kind" "$length"; done
done
for spec in 'mamba 1024' 'transformer 1024' 'transformer 4096' 'mamba 4096' 'mamba 8192' 'transformer 8192'; do
 read -r kind length <<<"$spec"
 run formal "$kind" "$length"
done
touch results/gpu-complete
