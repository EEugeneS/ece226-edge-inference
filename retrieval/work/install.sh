#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
py="$repo_root/pretrained/.venv/bin/python"
if [[ ! -x "$py" ]]; then
  echo "Expected the project's Python 3.11 virtual environment at $py" >&2
  exit 1
fi

"$py" - <<'PY'
import platform
import sys
import torch

if sys.version_info[:2] != (3, 11) or platform.system() != "Linux" or platform.machine() != "x86_64":
    sys.exit(f"These wheels require Linux x86_64 and Python 3.11. Found {platform.platform()}, {sys.version}.")
if torch.__version__.split("+")[0] != "2.8.0" or torch.version.cuda != "12.8" or not torch.compiled_with_cxx11_abi():
    sys.exit(f"Expected torch 2.8.0+cu128 with C++11 ABI. Found {torch.__version__}, CUDA {torch.version.cuda}, ABI {torch.compiled_with_cxx11_abi()}.")
if not torch.cuda.is_available():
    sys.exit("PyTorch cannot access CUDA in this WSL session. Check nvidia-smi, then rerun the PyTorch GPU test.")
print(f"GPU: {torch.cuda.get_device_name()} | CUDA capability: {torch.cuda.get_device_capability()} | PyTorch: {torch.__version__}")
PY

"$py" -m pip install --only-binary=:all: 'huggingface-hub==0.36.2' \
  'transformers==4.57.6' 'einops==0.8.1' 'matplotlib>=3.8,<4' packaging ninja

# The team's tagged GitHub releases provide wheels for this precise Python / Torch ABI.
# Verify the published release hashes before installing or reusing the downloads.
wheel_cache="${XDG_CACHE_HOME:-$HOME/.cache}/ece226-retrieval/wheels"
mkdir -p "$wheel_cache"
install_wheel() {
  local project="$1" package="$2" version="$3" sha="$4"
  local wheel="${package}-${version}+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl"
  local path="$wheel_cache/$wheel"
  if "$py" - "$package" "$sha" <<'PY'
from importlib.metadata import PackageNotFoundError, distribution
import json
import sys
try:
    origin = distribution(sys.argv[1]).read_text("direct_url.json")
except PackageNotFoundError:
    origin = None
hashes = (json.loads(origin) if origin else {}).get("archive_info", {}).get("hashes", {})
sys.exit(0 if hashes.get("sha256") == sys.argv[2] else 1)
PY
  then
    echo "Already installed: $package $version"
    return
  fi
  if [[ ! -f "$path" ]] || ! echo "$sha  $path" | sha256sum --check --status; then
    echo "Fetching $package $version from $project"
    local tmp
    tmp="$(mktemp "$wheel_cache/.download.XXXXXXXX")"
    if ! curl --fail --location --retry 3 --show-error --silent \
        "https://github.com/$project/releases/download/v$version/$wheel" -o "$tmp"; then
      rm -f -- "$tmp"
      echo "Download of $wheel failed. Check access to GitHub Releases from WSL, then rerun install.sh." >&2
      return 1
    fi
    if ! echo "$sha  $tmp" | sha256sum --check --status; then
      rm -f -- "$tmp"
      echo "SHA-256 verification failed for $wheel. Rerun install.sh to download it again." >&2
      return 1
    fi
    mv -f -- "$tmp" "$path"
  fi
  "$py" -m pip install --no-deps --force-reinstall "$path"
}

install_wheel Dao-AILab/flash-attention flash_attn 2.8.3 3d41b2fc55753faa7f45d6568ea73a96b96afb48b82994ab9b49bcbcb6c87588
install_wheel Dao-AILab/causal-conv1d causal_conv1d 1.6.2.post1 ca0bca912bf9ad3761f3a900815d0940c1d457c1df27a1c024b5ae43a0cfd68b
install_wheel state-spaces/mamba mamba_ssm 2.3.2.post1 413bda17da4222fda3513e56814a98a9026bcf1be95191baddb8735b3688a788

# Exercise actual extension kernels before the ~10.7 GB model download.
"$py" - <<'PY'
import torch
from causal_conv1d import causal_conv1d_fn
from flash_attn import flash_attn_with_kvcache
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel

with torch.inference_mode():
    args = {"device": "cuda", "dtype": torch.float16}
    print("Checking causal-conv1d on CUDA...", flush=True)
    x = torch.ones(1, 16, 32, **args)
    w = torch.ones(16, 4, **args)
    y = causal_conv1d_fn(x, w)
    if not torch.isfinite(y).all().item() or y[0, 0, -1].item() != 4.0:
        raise RuntimeError("Unexpected output from causal-conv1d.")
    print("Checking FlashAttention cached decode on CUDA...", flush=True)
    q = torch.ones(1, 1, 2, 64, **args)
    k = torch.ones(1, 16, 2, 64, **args)
    v = torch.full_like(k, 2.0)
    y = flash_attn_with_kvcache(q, k, v, cache_seqlens=16)
    if not torch.allclose(y, torch.full_like(q, 2.0), atol=0.01, rtol=0.0):
        raise RuntimeError("Unexpected output from FlashAttention.")
print("CUDA extension checks passed. Ready to load the checkpoints.")
PY
