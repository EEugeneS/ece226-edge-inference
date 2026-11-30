"""Benchmark local GGUF checkpoints on a single CUDA llama-server slot."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request


OPEN = urllib.request.build_opener(urllib.request.ProxyHandler({})).open
NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
SAMPLE_ARGS = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
CORPUS = (
    "A systems engineer measured training and inference on the workstation. "
    "The first experiment processed a long document, and the second produced a short reply. "
    "The report recorded the model size, cache format, prompt length, and time between tokens. "
    "The team reviewed numerical results and verified the output on several different devices. "
) * 250


def request(base, route, body=None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(base + route, data=data, headers={"Content-Type": "application/json"})
    return OPEN(req, timeout=120)


def gpu_used():
    value = subprocess.check_output(
        SAMPLE_ARGS, text=True, timeout=10, creationflags=NO_WINDOW
    ).strip().splitlines()
    if len(value) != 1:
        raise RuntimeError("Run this single-GPU benchmark with exactly one visible board")
    return int(value[0])


@contextmanager
def sample_memory():
    samples = []
    with subprocess.Popen(
        [*SAMPLE_ARGS, "--loop-ms=50"], text=True, bufsize=1, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, creationflags=NO_WINDOW,
    ) as monitor:
        def read_samples():
            for line in monitor.stdout:
                line = line.strip()
                if line.isdecimal():
                    samples.append((time.perf_counter(), int(line)))

        reader = threading.Thread(target=read_samples, daemon=True)
        reader.start()
        try:
            yield samples
        finally:
            monitor.terminate()
            reader.join(timeout=2)


@contextmanager
def server(executable, model, length, generated, log):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    flags = [
        str(executable), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
        "-c", str(length + generated + 64), "-np", "1", "-ngl", "999",
        "-b", "512", "-ub", "512", "--flash-attn", "auto",
        "--cache-type-k", "f16", "--cache-type-v", "f16",
    ]
    base = f"http://127.0.0.1:{port}"
    with log.open("wb") as target:
        process = subprocess.Popen(flags, stdout=target, stderr=subprocess.STDOUT, creationflags=NO_WINDOW)
        try:
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"llama-server exited; see {log}")
                try:
                    with request(base, "/health") as response:
                        if response.status == 200:
                            break
                except OSError:
                    time.sleep(0.3)
            else:
                raise TimeoutError(f"llama-server startup timed out; see {log}")
            yield base, flags[1:]
        finally:
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def measure_request(base, prompt, generated):
    body = {
        "prompt": prompt, "n_predict": generated, "stream": True, "temperature": 0,
        "cache_prompt": False, "ignore_eos": True, "return_tokens": True,
    }
    start = time.perf_counter()
    first = last = None
    timing = None
    with request(base, "/completion", body) as response:
        for raw in response:
            if not raw.startswith(b"data:"):
                continue
            data = raw[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError(event["error"])
            if not event.get("stop") and (event.get("tokens") or event.get("content")):
                now = time.perf_counter()
                if first is None:
                    first = now
                last = now
            if event.get("timings"):
                timing = event["timings"]
    end = time.perf_counter()
    if first is None or last is None or timing is None:
        raise RuntimeError("Missing streamed tokens or runtime timing counters")
    if timing["prompt_n"] != len(prompt) or timing["predicted_n"] != generated:
        raise RuntimeError(f"Workload mismatch: prompt={len(prompt)}, generated={generated}, timing={timing}")
    if timing.get("cache_n", 0) != 0 or last <= first:
        raise RuntimeError("Unexpected cache reuse or insufficient streaming events")
    return {
        "warm_ttft_ms": 1e3 * (first - start),
        "stream_decode_tok_s": (generated - 1) / (last - first),
        "engine_decode_tok_s": timing["predicted_per_second"],
        "engine_prefill_tok_s": timing["prompt_per_second"],
        "request_ms": 1e3 * (end - start),
    }, start, end


def run_length(args, model, length):
    log = args.output.parent / f"{model.stem}_{length}_server.log"
    baseline = gpu_used()
    trials = []
    with server(args.executable, model, length, args.output_tokens, log) as (base, flags):
        with request(base, "/tokenize", {"content": CORPUS, "add_special": True}) as response:
            prompt = json.load(response)["tokens"][:length]
        if len(prompt) != length:
            raise RuntimeError("Benchmark corpus produced too few tokens")
        for _ in range(args.warmup):
            measure_request(base, prompt, args.output_tokens)
        with sample_memory() as memory:
            for _ in range(args.repeats):
                metrics, start, end = measure_request(base, prompt, args.output_tokens)
                samples = [mib for t, mib in memory if start <= t <= end]
                if not samples:
                    raise RuntimeError("No NVML board memory sample during timed request")
                metrics["peak_board_delta_mib"] = max(samples) - baseline
                trials.append(metrics)
    backend_log = log.read_text(encoding="utf-8", errors="replace")
    if "CUDA0" not in backend_log:
        raise RuntimeError(f"No CUDA device in server log: {log}")
    medians = {key: statistics.median(trial[key] for trial in trials) for key in trials[0]}
    return {
        "model": model.name, "gguf_bytes": model.stat().st_size, "input_tokens": length,
        "output_tokens": args.output_tokens, "pre_model_board_mib": baseline,
        "flags": flags[2:], "median": medians, "trials": trials,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--lengths", type=int, nargs="+", default=[1024, 4096, 8192])
    parser.add_argument("--output-tokens", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("models", nargs="+", type=Path)
    args = parser.parse_args()
    args.executable = args.executable.resolve()
    if not args.executable.is_file():
        parser.error("--executable must point to a local CUDA llama-server executable")
    if min(args.lengths) < 1 or args.warmup < 1 or args.repeats < 1 or args.output_tokens < 2:
        parser.error("Lengths, warmups and repeats must be positive; output must contain at least two tokens")
    for model in args.models:
        if not model.is_file() or model.suffix.lower() != ".gguf":
            parser.error(f"Local GGUF file is missing: {model}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    version = subprocess.run(
        [str(args.executable), "--version"], capture_output=True, text=True, check=True,
        creationflags=NO_WINDOW,
    )
    results = {"runtime": (version.stdout + version.stderr).strip(), "results": []}
    for model in args.models:
        for length in args.lengths:
            result = run_length(args, model.resolve(), length)
            results["results"].append(result)
            temp = args.output.with_suffix(".tmp")
            temp.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
            temp.replace(args.output)
            print(model.name, length, result["median"], flush=True)


if __name__ == "__main__":
    main()
