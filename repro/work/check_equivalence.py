"""Compare stock and alternate paths in FP32 with two successive cached steps."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_edge import (  # noqa: E402
    LlamaConfig, LlamaForCausalLM, Mamba2Config, Mamba2ForCausalLM,
    exact_attention, install_compact_ssd,
)
from transformers import AttentionInterface  # noqa: E402
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask  # noqa: E402


@torch.inference_mode()
def outputs(model, cache_field):
    prompt = torch.arange(1, 168, device="cuda").view(1, -1) % model.config.vocab_size
    values = []
    cache = None
    for tokens in (prompt, prompt[:, -2:-1], prompt[:, -1:]):
        result = model(
            input_ids=tokens, use_cache=True, logits_to_keep=1, **{cache_field: cache}
        )
        values.append(result.logits.clone())
        cache = getattr(result, cache_field)
        for layer in cache.layers:
            for label in ("keys", "values", "recurrent_states", "conv_states"):
                value = getattr(layer, label, None)
                if isinstance(value, torch.Tensor):
                    values.append(value.clone())
    return values


def verify(label, original, alternate):
    assert len(original) == len(alternate)
    for a, b in zip(original, alternate):
        torch.testing.assert_close(a, b, atol=2e-4, rtol=2e-4)
    print(label, "max abs difference", max((a-b).abs().max().item() for a, b in zip(original, alternate)))


torch.manual_seed(226)
with torch.device("cuda"):
    ssm = Mamba2ForCausalLM(Mamba2Config(
        hidden_size=128, vocab_size=320, num_hidden_layers=2, num_heads=4,
        head_dim=64, state_size=16, n_groups=1, chunk_size=64,
    )).eval()
    gqa = LlamaForCausalLM(LlamaConfig(
        hidden_size=256, vocab_size=320, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, intermediate_size=768, attn_implementation="sdpa",
    )).eval()

baseline_ssm = outputs(ssm, "cache_params")
install_compact_ssd(ssm)
verify("compact SSD", baseline_ssm, outputs(ssm, "cache_params"))

baseline_gqa = outputs(gqa, "past_key_values")
AttentionInterface.register("bounded", exact_attention)
AttentionMaskInterface.register("bounded", sdpa_mask)
gqa.set_attn_implementation("bounded")
verify("bounded exact GQA", baseline_gqa, outputs(gqa, "past_key_values"))
