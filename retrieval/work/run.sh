#!/usr/bin/env bash
set -euo pipefail
work="$(cd "$(dirname "$0")" && pwd)"
py="$work/../../pretrained/.venv/bin/python"
stage="${1:-smoke}"
case "$stage" in
  smoke|pilot|formal) ;;
  *) echo "Usage: bash retrieval/work/run.sh {smoke|pilot|formal}" >&2; exit 2 ;;
esac
if [[ ! -x "$py" ]]; then
  echo "Expected the project environment: $py" >&2
  exit 1
fi
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_XET=1
for model in transformer mamba; do
  "$py" "$work/evaluate.py" --model "$model" --stage "$stage"
done
if [[ "$stage" == formal ]]; then
  "$py" "$work/summarize.py"
fi
