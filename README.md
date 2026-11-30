# ECE226 · Efficient Architectures for the Edge

## RTX 5060 Ti code from the team handoff

Run these commands from `repro/` in a CUDA-enabled environment with PyTorch and Transformers. Install Matplotlib to generate the figure. The handoff used PyTorch 2.10.0+cu128 and Transformers 5.9.0.

```sh
python work/check_equivalence.py
python benchmark_edge.py llama results/llama_bounded.json --attention bounded
python benchmark_edge.py mamba2 results/mamba2_compact.json --compact-ssd
python work/paper/make_figure.py
```

The two commands measure randomly initialized graphs with synthetic prefixes. The figure script reads the resulting JSON files. For the separate GGUF harness, see `python benchmark_pretrained_gguf.py --help`; it requires local GGUF weights and a compatible CUDA-enabled llama-server.

## Pretrained checkpoints on an RTX A5000

We timed paired PG-19 continuations from Mamba-2 (2.703B parameters) and Transformer++ (2.666B). Each ran on the same 24 GB GPU in FP16 with batch size one. We sampled ten test books and used nested prefixes from the same passage in each book. Each model generated 64 greedy tokens per request. Five repeats at each of three lengths yielded 300 timed requests. A separate book was used for warmup and kernel profiling.

| Input tokens | Model | First token (ms) | 16 tokens (s) | 64 tokens (s) | Decode (tok/s) | Peak (GiB) |
|---:|---|---:|---:|---:|---:|---:|
| 1,024 | Mamba-2 | 97.0 | 0.668 | 2.493 | 26.29 | 5.290 |
| 1,024 | Transformer++ | 84.9 | 0.540 | 1.997 | 32.94 | 5.431 |
| 4,096 | Mamba-2 | 374.1 | 0.934 | 2.722 | 26.83 | 5.529 |
| 4,096 | Transformer++ | 376.2 | 0.834 | 2.299 | 32.75 | 6.622 |
| 8,192 | Mamba-2 | 746.8 | 1.312 | 3.121 | 26.53 | 5.846 |
| 8,192 | Transformer++ | 854.2 | 1.311 | 2.772 | 32.84 | 8.210 |

Times are cumulative from a resident model and GPU-ready input to the indicated output token becoming readable by the host. Decode throughput is 63 divided by the interval between tokens 1 and 64. Peak is the maximum active CUDA memory allocated by PyTorch during generation. Each cell is the median of ten book-level medians.

At 8K, Mamba-2 produced the first token sooner on every book, and Transformer++ finished 64 tokens sooner on every book. Their median times at 16 tokens differed by about 1 ms. Mamba-2 used 2.36 GiB less peak memory. A separate 1K profiler request verified optimized Mamba-2 scan, convolution, and recurrent update operations, and FlashAttention prefill and cached decode for Transformer++. The two GPU experiments also differ in precision, model size and attention layout. They support within-device comparisons. Accuracy, retrieval and power consumption require separate measurements.

### Reproduce the pretrained benchmark

Use Linux x86-64 with Python 3.11 and an NVIDIA GPU compatible with the pinned CUDA 12.8 PyTorch and Ampere-capable FlashAttention build. Run the following from the repository root inside your allocated GPU environment. The first step downloads the public PG-19 test books. The wrapper stages the official model weights and GPU wheels in scratch, runs the pilots, then measures all six conditions. Provide writable scratch with space for both checkpoints, wheels, and the environment.

```sh
cd pretrained
python3.11 -m venv .venv
.venv/bin/python -m pip install tokenizers==0.21.4 matplotlib
.venv/bin/python work/prepare_inputs.py --out results/pg19-inputs.json
bash work/run.sh
.venv/bin/python work/analyze.py results/dsmlp --inputs results/pg19-inputs.json
.venv/bin/python work/plot.py results/dsmlp
```

Set `EDGE_RUNTIME` to an absolute scratch directory to override the default under `TMPDIR`. Set `EDGE_PYTHON` to the Python 3.11 executable if needed. Use a fresh results directory and scratch directory when changing the device or software version. The measurement script records the actual environment, checkpoint revisions and input hashes. The analyzer writes `summary.csv` and `paired-ratios.csv` to `results/dsmlp/`. The plot shows the three measured output positions.

[PG-19](https://github.com/google-deepmind/pg19) · [Mamba-2 checkpoint](https://huggingface.co/state-spaces/mamba2-2.7b) · [Transformer++ checkpoint](https://huggingface.co/state-spaces/transformerpp-2.7b)

## Paper and classroom talk

[ACL-format working paper (PDF)](deliverables/ECE226_Edge_Architecture_Paper.pdf) · [Three-slide lightning talk (PowerPoint)](deliverables/ECE226_Edge_Lightning_Talk.pptx)
