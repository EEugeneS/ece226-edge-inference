"""Measure resident CUDA language-model inference with fixed-length token inputs."""

import argparse
import gc
import json
import math
import platform
import statistics
import time
from pathlib import Path
from types import MethodType

import torch
import transformers
from transformers import AutoModelForCausalLM, LlamaConfig, Mamba2Config
from transformers import LlamaForCausalLM, Mamba2ForCausalLM


def exact_attention(module, query, key, value, attention_mask, scaling=None, **kwargs):
    """Use a fused SDPA backend where the local PyTorch build supports the layout."""
    from torch.backends.cuda import SDPAParams, can_use_efficient_attention, can_use_flash_attention
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers.integrations.sdpa_attention import repeat_kv

    key = repeat_kv(key, module.num_key_value_groups)
    value = repeat_kv(value, module.num_key_value_groups)
    causal = query.shape[2] > 1 and attention_mask is None
    params = SDPAParams(query, key, value, attention_mask, 0.0, causal, False)
    if can_use_flash_attention(params) or can_use_efficient_attention(params):
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            output = torch.nn.functional.scaled_dot_product_attention(
                query, key, value, attn_mask=attention_mask, is_causal=causal, scale=scaling
            )
    else:
        # Bound workspace even for a PyTorch build with no compatible fused kernel.
        query_length, key_length = query.shape[-2], key.shape[-2]
        key_positions = torch.arange(key_length, device=query.device)
        parts = []
        for start in range(0, query_length, 256):
            end = min(start + 256, query_length)
            mask = None if attention_mask is None else attention_mask[..., start:end, :]
            if causal:
                offset = key_length - query_length
                positions = torch.arange(start + offset, end + offset, device=query.device)
                mask = key_positions[None, :] <= positions[:, None]
            parts.append(torch.nn.functional.scaled_dot_product_attention(
                query[..., start:end, :], key, value, attn_mask=mask, scale=scaling
            ))
        output = torch.cat(parts, dim=2)
    return output.transpose(1, 2).contiguous(), None


def compact_mamba_prefill(mixer, hidden_states, cache_params=None, attention_mask=None):
    """Evaluate SSD with matrix contractions and a recurrence over chunk boundaries."""
    from transformers.models.mamba2.modeling_mamba2 import apply_mask_to_padding_states
    from transformers.models.mamba2.modeling_mamba2 import reshape_into_chunks, segment_sum

    if cache_params is not None and cache_params.has_previous_state(mixer.layer_idx):
        return mixer.original_torch_forward(hidden_states, cache_params, attention_mask)

    batch, length, _ = hidden_states.shape
    dtype = hidden_states.dtype
    projected = mixer.in_proj(apply_mask_to_padding_states(hidden_states, attention_mask))
    extra = (projected.shape[-1] - mixer.intermediate_size - mixer.conv_dim - mixer.num_heads) // 2
    _, _, gate, xbc, dt = projected.split(
        [extra, extra, mixer.intermediate_size, mixer.conv_dim, mixer.num_heads], dim=-1
    )
    xbc = xbc.transpose(1, 2)
    if cache_params is not None:
        conv_state = torch.nn.functional.pad(xbc, (mixer.conv_kernel_size - length, 0))
        cache_params.update_conv_state(conv_state, layer_idx=mixer.layer_idx)
    xbc = mixer.act(mixer.conv1d(xbc)[..., :length].transpose(1, 2))
    xbc = apply_mask_to_padding_states(xbc, attention_mask)
    grouped = mixer.n_groups * mixer.ssm_state_size
    x, b, c = xbc.split([mixer.intermediate_size, grouped, grouped], dim=-1)
    x = x.reshape(batch, length, mixer.num_heads, mixer.head_dim).float()
    b = b.reshape(batch, length, mixer.n_groups, mixer.ssm_state_size).float()
    c = c.reshape_as(b).float()
    repetitions = mixer.num_heads // mixer.n_groups
    b = b.repeat_interleave(repetitions, dim=2)
    c = c.repeat_interleave(repetitions, dim=2)
    dt = torch.nn.functional.softplus(dt + mixer.dt_bias).clamp(*mixer.time_step_limit)
    log_a = -torch.exp(mixer.A_log.float()) * dt
    size = mixer.chunk_size
    pad = (-length) % size
    a = reshape_into_chunks(log_a, pad, size).permute(0, 3, 1, 2)
    prefix = a.cumsum(-1)

    def chunk_layout(tensor):
        return reshape_into_chunks(tensor, pad, size).permute(0, 3, 1, 2, 4)

    u = chunk_layout(x * dt[..., None])
    b, c = chunk_layout(b), chunk_layout(c)
    diagonal = ((c @ b.transpose(-1, -2)) * segment_sum(a).exp()) @ u
    end = prefix[..., -1:]
    injections = u.transpose(-1, -2) @ (b * (end - prefix).exp()[..., None])
    state = torch.zeros_like(injections[:, :, 0])
    carried = []
    factors = end.exp()[..., None]
    for chunk in range(injections.shape[2]):
        carried.append(state)
        state = state * factors[:, :, chunk] + injections[:, :, chunk]
    earlier = torch.stack(carried, dim=2)
    off_diagonal = (c @ earlier.transpose(-1, -2)) * prefix.exp()[..., None]
    y = (diagonal + off_diagonal).permute(0, 2, 3, 1, 4)
    y = y.reshape(batch, -1, mixer.num_heads, mixer.head_dim)[:, :length]
    y = (y + x * mixer.D[..., None]).reshape(batch, length, -1)
    if cache_params is not None:
        cache_params.update_recurrent_state(state, layer_idx=mixer.layer_idx)
    return mixer.out_proj(mixer.norm(y, gate).to(dtype))


def install_compact_ssd(model):
    from transformers.models.mamba2.modeling_mamba2 import Mamba2Mixer

    for mixer in (module for module in model.modules() if isinstance(module, Mamba2Mixer)):
        mixer.original_torch_forward = mixer.torch_forward
        mixer.torch_forward = MethodType(compact_mamba_prefill, mixer)


def model_for(name, checkpoint, dtype, attention, compact_ssd):
    if attention == "bounded":
        from transformers import AttentionInterface
        from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
        AttentionInterface.register("bounded", exact_attention)
        AttentionMaskInterface.register("bounded", sdpa_mask)

    if checkpoint:
        options = {"attn_implementation": attention} if name == "llama" else {}
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint, dtype=dtype, local_files_only=True, trust_remote_code=False, **options
        ).to("cuda")
        if compact_ssd:
            install_compact_ssd(model)
        return model.eval(), "checkpoint"

    common = {"vocab_size": 50304, "hidden_size": 2048, "tie_word_embeddings": True}
    if name == "mamba2":
        config = Mamba2Config(
            **common, num_hidden_layers=48, num_heads=64, head_dim=64,
            state_size=128, n_groups=1, chunk_size=64
        )
        model_type = Mamba2ForCausalLM
    else:
        config = LlamaConfig(
            **common, num_hidden_layers=28, num_attention_heads=32,
            num_key_value_heads=8, intermediate_size=5632, max_position_embeddings=16384,
            attn_implementation=attention,
        )
        model_type = LlamaForCausalLM
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with torch.device("cuda"):
            model = model_type(config)
    finally:
        torch.set_default_dtype(old_dtype)
    if compact_ssd:
        install_compact_ssd(model)
    return model.eval(), "random initialization"


def bytes_in_cache(cache):
    """Count unique backing allocations held by the returned KV or recurrent cache."""
    storages = {}
    for layer in cache.layers:
        for name in ("keys", "values", "recurrent_states", "conv_states"):
            tensor = getattr(layer, name, None)
            if isinstance(tensor, torch.Tensor):
                storage = tensor.untyped_storage()
                storages[(tensor.device, storage.data_ptr())] = storage.nbytes()
    return sum(storages.values())


def strict_config(value):
    """Make configuration metadata such as an unlimited time step portable JSON."""
    if isinstance(value, dict):
        return {key: strict_config(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [strict_config(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


@torch.inference_mode()
def run_request(model, tokens, output_tokens):
    uses_ssm = model.config.model_type == "mamba2"
    cache_field = "cache_params" if uses_ssm else "past_key_values"
    options = {"use_cache": True, "logits_to_keep": 1}
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    resident = torch.cuda.memory_allocated()
    start = time.perf_counter()
    out = model(input_ids=tokens, **options)
    cache = getattr(out, cache_field)
    token = out.logits[:, -1:].argmax(-1)
    torch.cuda.synchronize()
    first = time.perf_counter()
    cache_bytes = bytes_in_cache(cache)
    peak_prefill = torch.cuda.max_memory_allocated()
    decode_start = time.perf_counter()
    for _ in range(output_tokens - 1):
        out = model(input_ids=token, **options, **{cache_field: cache})
        cache = getattr(out, cache_field)
        token = out.logits[:, -1:].argmax(-1)
    torch.cuda.synchronize()
    end = time.perf_counter()
    if not out.logits.isfinite().all().item():
        raise RuntimeError("Non-finite logits")
    mib = 2**20
    return {
        "ttft_ms": (first - start) * 1000,
        "prefill_tok_s": tokens.shape[-1] / (first - start),
        "decode_tok_s": (output_tokens - 1) / (end - decode_start),
        "cache_mib": cache_bytes / mib,
        "resident_mib": resident / mib,
        "peak_prefill_mib": peak_prefill / mib,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / mib,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / mib,
        "request_ms": ((first - start) + (end - decode_start)) * 1000,
    }


@torch.inference_mode()
def attention_backend(model, tokens):
    if model.config.model_type == "mamba2":
        from transformers.models.mamba2 import modeling_mamba2
        return "CUDA extension" if modeling_mamba2.is_fast_path_available else "PyTorch fallback"
    result = {}
    for length in sorted({min(256, tokens.shape[-1]), min(1024, tokens.shape[-1])}):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
            model(input_ids=tokens[:, :length], use_cache=True, logits_to_keep=1)
            torch.cuda.synchronize()
        result[length] = sorted({
            event.key for event in trace.key_averages() if "scaled_dot_product" in event.key
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["llama", "mamba2", "opt"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint")
    parser.add_argument("--attention", choices=["sdpa", "bounded"], default="sdpa")
    parser.add_argument("--compact-ssd", action="store_true")
    parser.add_argument("--lengths", nargs="+", type=int, default=[1024, 4096, 8192])
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--seed", type=int, default=226)
    args = parser.parse_args()
    if args.model == "opt" and not args.checkpoint:
        parser.error("OPT requires a local checkpoint")
    if args.compact_ssd and args.model != "mamba2":
        parser.error("Compact SSD is available for Mamba-2")
    if min(args.lengths) < 1 or args.tokens < 2 or args.repeats < 1 or args.warmups < 0:
        parser.error("Need positive lengths and repeats, at least two output tokens, and nonnegative warmups")

    torch.manual_seed(args.seed)
    model, weights = model_for(
        args.model, args.checkpoint, torch.bfloat16, args.attention, args.compact_ssd
    )
    vocab = model.config.vocab_size
    generator = torch.Generator().manual_seed(args.seed)
    prompt = torch.randint(3, vocab, (1, max(args.lengths)), generator=generator).to("cuda")
    result = {
        "model": args.model, "weights": weights, "checkpoint": args.checkpoint,
        "config": strict_config(model.config.to_dict()),
        "parameters": sum(p.numel() for p in model.parameters()),
        "dtype": "bfloat16", "gpu": torch.cuda.get_device_name(),
        "platform": platform.platform(), "torch": torch.__version__,
        "transformers": transformers.__version__, "cuda": torch.version.cuda,
        "batch": 1, "output_tokens": args.tokens, "warmups": args.warmups,
        "repeats": args.repeats, "seed": args.seed,
        "requested_attention": args.attention,
        "compact_ssd": args.compact_ssd,
        "backend_probe": attention_backend(model, prompt),
        "results": [],
    }
    print({k: v for k, v in result.items() if k not in ("config", "results")}, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for length in args.lengths:
        tokens = prompt[:, :length]
        max_positions = getattr(model.config, "max_position_embeddings", None)
        if max_positions and length + args.tokens - 1 > max_positions:
            raise ValueError(f"Requested {length}+{args.tokens} exceeds {max_positions}")
        for _ in range(args.warmups):
            run_request(model, tokens, args.tokens)
        gc.collect()
        torch.cuda.empty_cache()
        trials = [run_request(model, tokens, args.tokens) for _ in range(args.repeats)]
        median = {k: statistics.median(trial[k] for trial in trials) for k in trials[0]}
        result["results"].append({"input_tokens": length, "median": median, "trials": trials})
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        print(length, {k: round(v, 3) for k, v in median.items()}, flush=True)


if __name__ == "__main__":
    main()
