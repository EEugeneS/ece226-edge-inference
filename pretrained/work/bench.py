"""One model and length per process. Writes pilots, kernel evidence and timed trials."""
import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from importlib import metadata
import gzip
import json
from pathlib import Path
import platform
import random
import shutil
import struct
import subprocess
import tempfile
from time import perf_counter
from unittest.mock import patch

import torch
from huggingface_hub import snapshot_download
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
from mamba_ssm.utils.generation import InferenceParams


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def tensor_bytes(value):
    if isinstance(value, torch.Tensor):
        storage = value.untyped_storage()
        return {(storage.data_ptr(), storage.nbytes())}
    if isinstance(value, dict):
        value = value.values()
    elif not isinstance(value, (tuple, list)):
        return set()
    return set().union(*(tensor_bytes(v) for v in value))


def run_request(model, ids, count=64, inspect=False):
    n = ids.shape[-1]
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    t0 = perf_counter()
    state = InferenceParams(max_seqlen=n + count, max_batch_size=1)
    tokens = ids
    marks, generated = {}, []
    for step in range(1, count + 1):
        scores = model(tokens, inference_params=state, num_last_tokens=1).logits[:, -1]
        state.seqlen_offset += tokens.shape[-1]
        tokens = scores.argmax(dim=-1, keepdim=True)
        if step in (1, 16, count) or inspect:
            token = tokens.item()
            marks[step] = perf_counter() - t0
            if inspect:
                generated.append(token)
    peak = torch.cuda.max_memory_allocated()
    if not torch.isfinite(scores).all().item():
        raise RuntimeError("Non-finite final logits")
    if inspect:
        return generated
    cache = sum(size for _, size in tensor_bytes(state.key_value_memory_dict))
    t1, t16, t64 = (marks[k] for k in (1, 16, 64))
    if not 0 < t1 < t16 < t64 or peak < baseline:
        raise ValueError("Invalid timing or memory counter")
    return dict(t1_s=t1, t16_s=t16, t64_s=t64, decode_tps=63/(t64-t1),
                overall_tps=64/t64, baseline_bytes=baseline, peak_bytes=peak,
                extra_bytes=peak-baseline, cache_bytes=cache, output_tokens=count)


def kernel_evidence(model, ids, kind, out):
    import mamba_ssm.modules.mamba2 as ssm
    import mamba_ssm.modules.mha as mha
    if kind == "mamba":
        functions = [(ssm, n) for n in ("mamba_chunk_scan_combined", "selective_state_update",
                                         "causal_conv1d_fn", "causal_conv1d_update")]
    else:
        functions = [(mha.F, "scaled_dot_product_attention"), (mha, "flash_attn_with_kvcache")]
    counts = Counter()
    def counted(fn, name):
        def call(*args, **kwargs):
            result = fn(*args, **kwargs)
            counts[name] += 1
            return result
        return call
    with ExitStack() as stack:
        for mod, name in functions:
            fn = getattr(mod, name, None)
            if fn is not None:
                stack.enter_context(patch.object(mod, name, counted(fn, name)))
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as prof:
            run_request(model, ids, count=4, inspect=True)
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace.json"
            prof.export_chrome_trace(str(trace))
            with trace.open("rb") as src, gzip.open(out / f"{kind}-kernel-trace.json.gz", "wb") as dst:
                shutil.copyfileobj(src, dst)
        events = Counter(e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA)
        operators = [e.key for e in prof.key_averages() if "attention" in e.key.lower()]
    missing = [name for _, name in functions if not counts[name]]
    write_json(out / f"{kind}-kernels.json", dict(calls=counts, cuda_events=events,
               attention_operators=operators, missing=missing))
    if missing:
        raise RuntimeError(f"Requested optimized functions not observed: {missing}")
    if kind == "transformer" and any("attention_math" in op for op in operators):
        raise RuntimeError("Profiler observed the math SDPA prefill backend")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["mamba", "transformer"])
    p.add_argument("length", type=int, choices=[1024,4096,8192])
    p.add_argument("--phase", required=True, choices=["pilot","formal"])
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = json.loads(args.inputs.read_text())
    repo = {"mamba":"state-spaces/mamba2-2.7b","transformer":"state-spaces/transformerpp-2.7b"}[args.kind]
    rev = data["revisions"][repo]
    snapshot = snapshot_download(repo, revision=rev, allow_patterns=["config.json","pytorch_model.bin"])
    model = MambaLMHeadModel.from_pretrained(snapshot, device="cuda", dtype=torch.float16).eval()
    versions = {p:metadata.version(p) for p in ("torch","triton","mamba-ssm","flash-attn",
                                               "causal-conv1d","transformers","huggingface-hub")}
    props = torch.cuda.get_device_properties(0)
    uuid = str(getattr(props, "uuid", ""))
    board = subprocess.check_output(["nvidia-smi","--query-gpu=uuid,name,driver_version,memory.total",
                                     "--format=csv,noheader"], text=True).strip()
    if not uuid:
        if len(board.splitlines()) != 1:
            raise RuntimeError("Unable to identify the allocated device uniquely")
        uuid = board.split(",")[0]
    env = dict(gpu_uuid=uuid, gpu=props.name, memory_bytes=props.total_memory, driver_board=board,
               cuda=torch.version.cuda, python=platform.python_version(), versions=versions,
               benchmark_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
               input_manifest_sha256=sha256(args.inputs.read_bytes()).hexdigest(), dtype="float16")
    env_path = args.out / "environment.json"
    if env_path.exists() and json.loads(env_path.read_text()) != env:
        raise RuntimeError("Device or runtime has changed; use a separate result directory")
    write_json(env_path, env)
    device_ids = {}
    for s in data["samples"]:
        ids = s["ids"][:args.length]
        digest = sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()
        if len(ids) != args.length or digest != s["hashes"][str(args.length)]:
            raise ValueError("Input digest or length mismatch")
        device_ids[s["book"]] = torch.tensor([ids], device="cuda")
    warm = next(s for s in data["samples"] if s["role"]=="warmup")
    pilot_tokens = device_ids[warm["book"]]
    prefix = f"{args.kind}-{args.length}"
    if args.phase == "pilot":
        if args.length == 1024:
            theirs = model.generate(pilot_tokens, max_length=args.length+4, top_k=1, cg=False)
            if not torch.equal(theirs[:, :args.length], pilot_tokens):
                raise RuntimeError("Reference generator changed the prefix")
            ours = run_request(model, pilot_tokens, count=4, inspect=True)
            if ours != theirs[0, -4:].tolist():
                raise RuntimeError("Reference and benchmark greedy outputs differ")
            kernel_evidence(model, pilot_tokens, args.kind, args.out)
        run_request(model, pilot_tokens)
        write_json(args.out / f"pilot-{prefix}.json", dict(repo=repo, revision=rev, n=args.length,
                   parameters=sum(p.numel() for p in model.parameters()), **run_request(model, pilot_tokens)))
        return
    for length in (1024,8192):
        if not (args.out / f"pilot-{args.kind}-{length}.json").exists():
            raise RuntimeError("Pilot validation pending")
    for _ in range(2):
        run_request(model, pilot_tokens)
    samples = [s for s in data["samples"] if s["role"]=="measure"]
    for rep in range(5):
        ordered = random.Random(226+rep).sample(samples,len(samples))
        for s in ordered:
            target = args.out / f"trial-{prefix}-{s['book']}-{rep}.json"
            if target.exists():
                continue
            row = dict(kind=args.kind, repo=repo, revision=rev, n=args.length, book=s["book"], rep=rep,
                       input_sha=s["hashes"][str(args.length)], gpu_uuid=uuid)
            try:
                row.update(run_request(model, device_ids[s["book"]]))
            except Exception as exc:
                write_json(target.with_suffix(".error.json"), dict(row, error=repr(exc)))
                raise
            write_json(target,row)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
