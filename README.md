# NanoGPT From Scratch

A hands-on PyTorch project for understanding how GPT-style language models work, starting with character-level next-token prediction and building toward a small decoder-only Transformer.

This is an independent learning implementation following Andrej Karpathy's **Let's build GPT: from scratch, in code, spelled out**. The repository keeps the tutorial's progression visible: data preparation, a Bigram baseline, tensor/attention experiments, and a small GPT trained on Tiny Shakespeare.

## What's in the repository

| File | Purpose |
| --- | --- |
| `bigram.py` | Runnable character-level Bigram baseline. |
| `minigpt.py` | Small decoder-only GPT with causal multi-head self-attention, feed-forward layers, residual connections, LayerNorm, dropout, and a training loop. |
| `gpt_dev.ipynb` | Exploratory notebook for character tokenization, shifted input/target batches, the Bigram model, tensor shapes, causal weighted averages, self-attention, and LayerNorm. |
| `input.txt` | Tiny Shakespeare text corpus used by the examples. |
| `pyproject.toml` / `uv.lock` | Python project metadata and locked dependencies. |

## Models

### Character-level Bigram

Run:

```bash
uv run python bigram.py
```

The Bigram model learns a next-character score distribution directly from a lookup table. It is a deliberately simple baseline: it uses the current character to predict the next character and has no Transformer blocks or long-range context.

### MiniGPT

Run:

```bash
uv run python minigpt.py
```

The MiniGPT script trains a small decoder-only Transformer from randomly initialized weights on the same character-level Tiny Shakespeare corpus.

Default configuration:

| Setting | Value |
| --- | ---: |
| Parameters | approximately 10.79M |
| Embedding dimension | 384 |
| Transformer layers | 6 |
| Attention heads | 6 |
| Context length | 256 characters |
| Batch size | 64 |
| Dropout | 0.2 |
| Training steps | 5,000 |
| Learning rate | 0.0003 |

A local run completed 5,000 steps and reported training loss **0.8544** and validation loss **1.5629** at the final step. The lowest recorded validation loss in that run was **1.4920 at step 3,000**, after which validation loss began rising while training loss continued falling. This is a useful example of overfitting on a small corpus.

The script currently prints a generated sample after training. It does not save checkpoints or automatically restore the best validation-loss checkpoint.

## Getting started

This repository includes a `uv.lock` file. Install the locked environment with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

Run either model from the repository root:

```bash
uv run python bigram.py
uv run python minigpt.py
```

Open the notebook with:

```bash
uv run jupyter lab gpt_dev.ipynb
```

The scripts look for `input.txt` relative to the current working directory, so run them from the repository root. PyTorch uses CUDA when available in the scripts; otherwise, it falls back to CPU.

## Dataset

The examples use the Tiny Shakespeare character-level corpus. The source file is available in [Karpathy's char-rnn repository](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt).

## Scope and next steps

This is an educational project, not a general-purpose chatbot or a reproduction of the full GPT-2 training run. The current tokenizer is character-level and the corpus is Tiny Shakespeare. The MiniGPT run is intentionally small enough to study on a single consumer GPU.

Natural next steps are to add checkpoint saving and best-checkpoint selection, experiment with regularization and data size, implement a BPE tokenizer, and then reproduce GPT-2's 124M-parameter setup.

## Reference

- Andrej Karpathy — [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1YI)
- [Andrej Karpathy's GitHub](https://github.com/karpathy)

This repository contains independent code written while following the lecture; it is not the official nanoGPT repository.
