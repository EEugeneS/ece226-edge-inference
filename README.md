# ECE226 · Efficient Architectures for the Edge

## RTX 5060 Ti code from the team handoff

Run these commands from `repro/` in a CUDA-enabled environment with PyTorch and Transformers. The handoff used PyTorch 2.10.0+cu128 and Transformers 5.9.0.

```sh
python work/check_equivalence.py
python benchmark_edge.py llama results/llama_bounded.json --attention bounded
python benchmark_edge.py mamba2 results/mamba2_compact.json --compact-ssd
python work/paper/make_figure.py
```

The two commands measure randomly initialized graphs with synthetic prefixes. The figure script reads the resulting JSON files. For the separate GGUF harness, see `python benchmark_pretrained_gguf.py --help`; it requires local GGUF weights and a compatible CUDA-enabled llama-server.
