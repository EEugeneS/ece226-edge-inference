#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
exec >results/stage.log 2>&1
trap 'echo "stage exit=$? at $(date -Iseconds)"' EXIT
date -Iseconds
runtime="${EDGE_RUNTIME:?supply a job-local runtime directory}"
export HF_HOME="$runtime/model-cache" HF_HUB_DISABLE_XET=1 PIP_DISABLE_PIP_VERSION_CHECK=1
mkdir -p "$HF_HOME" "$runtime/wheels"
df -h "$runtime"
"${EDGE_PYTHON:-python3.11}" -m venv "$runtime/venv"
py="$runtime/venv/bin/python"
"$py" -m pip install --no-cache-dir 'huggingface-hub==0.36.2'
# Stage pinned model weights on the job-local volume while building the environment.
"$py" -u - <<'PY' >results/download.log 2>&1 &
import json
from huggingface_hub import snapshot_download
d = json.load(open("results/pg19-inputs.json"))
for repo, rev in d["revisions"].items():
    if repo.startswith("state-spaces/"):
        print(repo,rev,flush=True)
        print(snapshot_download(repo,revision=rev,allow_patterns=["config.json","pytorch_model.bin"]),flush=True)
PY
download_pid=$!
"$py" -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 'torch==2.8.0'
"$py" -m pip install --no-cache-dir 'transformers==4.57.6' 'einops==0.8.1' packaging ninja
tag='cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl'
install_wheel() {
  local project="$1" version="$2" package="$3" name
  name="${package}-${version}+${tag}"
  curl --fail --location --retry 3 --silent --show-error "https://github.com/${project}/releases/download/v${version}/${name}" -o "$runtime/wheels/${name}.part"
  mv "$runtime/wheels/${name}.part" "$runtime/wheels/${name}"
  "$py" -m pip install --no-deps "$runtime/wheels/${name}"
}
install_wheel Dao-AILab/flash-attention 2.8.3 flash_attn
install_wheel Dao-AILab/causal-conv1d 1.6.2.post1 causal_conv1d
install_wheel state-spaces/mamba 2.3.2.post1 mamba_ssm
wait "$download_pid"
"$py" -m pip freeze >results/freeze.txt
touch "$runtime/stage-complete"
