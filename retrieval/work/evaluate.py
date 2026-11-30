"""Run one pinned FP16 checkpoint on paired locker-code retrieval prompts."""
import argparse
import hashlib
import json
import platform
import re
import struct
import tempfile
from importlib import metadata
from pathlib import Path

MODELS = {
    "mamba": ("state-spaces/mamba2-2.7b", "99b226cc377d131cccc610ed4346db564f381f1e"),
    "transformer": ("state-spaces/transformerpp-2.7b", "15a431b71c40c284138c379d07d4008a28fea397"),
}
MAX_NEW_TOKENS = 12
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "results"


def extract_code(completion):
    """Read the leading numeric answer. A later mention of the gold code earns no credit."""
    match = re.match(r"^\s*([0-9]+)(?=$|\s|[.,!?;:](?![0-9]))", completion)
    return match.group(1) if match else None


def generate(model, ids, eos_id):
    import torch
    from mamba_ssm.utils.generation import InferenceParams

    state = InferenceParams(max_seqlen=len(ids) + MAX_NEW_TOKENS, max_batch_size=1)
    current = torch.tensor([ids], device="cuda", dtype=torch.long)
    torch.cuda.reset_peak_memory_stats()
    generated = []
    for _ in range(MAX_NEW_TOKENS):
        logits = model(current, inference_params=state, num_last_tokens=1).logits[:, -1]
        if not torch.isfinite(logits).all().item():
            raise RuntimeError("Checkpoint produced non-finite logits")
        state.seqlen_offset += current.shape[-1]
        current = logits.argmax(dim=-1, keepdim=True)
        token_id = current.item()
        if token_id == eos_id:
            break
        generated.append(token_id)
    return generated, torch.cuda.max_memory_allocated() / 2**30


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--stage", choices=["smoke", "pilot", "formal"], required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    import torch
    from huggingface_hub import snapshot_download
    from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
    from prompts import build_prompt, cases, get_tokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment.")
    tokenizer = get_tokenizer()
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    if eos_id is None:
        raise ValueError("Expected the team's GPT-NeoX tokenizer with an end-of-text token")
    repo, revision = MODELS[args.model]
    packages = ["torch", "triton", "mamba-ssm", "causal-conv1d", "flash-attn",
                "transformers", "huggingface-hub", "tokenizers"]
    environment = {
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": torch.cuda.get_device_capability(0),
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "packages": {pkg: metadata.version(pkg) for pkg in packages},
        "dtype": "float16",
    }
    planned = list(cases(args.stage))
    print(f"Loading {repo} @ {revision[:8]} on {environment['gpu']}", flush=True)
    snapshot = snapshot_download(repo, revision=revision,
                                 allow_patterns=["config.json", "pytorch_model.bin"])
    args.out.mkdir(exist_ok=True, parents=True)
    target = args.out / f"{args.stage}-{args.model}.jsonl"
    hits = 0
    with torch.inference_mode(), tempfile.TemporaryDirectory(dir=args.out) as work:
        model = MambaLMHeadModel.from_pretrained(snapshot, device="cuda", dtype=torch.float16).eval()
        temporary = Path(work) / target.name
        with temporary.open("w", encoding="utf-8") as stream:
            for index, case in enumerate(planned, 1):
                ids, gold = build_prompt(tokenizer, case)
                if len(ids) != case["length"] or not re.fullmatch(r"[0-9]{4}", gold):
                    raise ValueError(f"Invalid prompt length or locker code in {case['case_id']}")
                output, peak = generate(model, ids, eos_id)
                completion = tokenizer.decode(output, skip_special_tokens=False)
                prediction = extract_code(completion)
                correct = prediction == gold
                hits += int(correct)
                raw_ids = struct.pack(f"<{len(ids)}I", *ids)
                row = {
                    **case, "model": args.model, "stage": args.stage, "repo": repo,
                    "revision": revision, "environment": environment, "gold": gold,
                    "prediction": prediction, "completion": completion, "correct": correct,
                    "prompt_sha256": hashlib.sha256(raw_ids).hexdigest(), "actual_length": len(ids),
                    "output_ids": output, "max_new_tokens": MAX_NEW_TOKENS,
                    "peak_allocated_gib": round(peak, 5),
                }
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                if args.stage != "formal":
                    print(f"{case['case_id']}  gold={gold}  predicted={prediction!r}  "
                          f"peak={peak:.2f} GiB  completion={completion!r}", flush=True)
                elif index % 10 == 0:
                    print(f"{args.model}: {index}/{len(planned)}", flush=True)
        temporary.replace(target)
    print(f"{args.stage} {args.model}: {hits}/{len(planned)} exact matches. Saved {target}",
          flush=True)


if __name__ == "__main__":
    main()
