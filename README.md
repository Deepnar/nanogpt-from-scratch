# NanoGPT From Scratch

A hands-on PyTorch learning project exploring how a language model is built from the ground up, following Andrej Karpathy's **Let's build GPT: from scratch, in code, spelled out**.

The repository starts with a character-level Bigram language model and a notebook of experiments that build intuition for tokenization, batching, next-token prediction, causal attention, and Transformer components.

The goal is to understand the mechanics of language modelling by implementing and inspecting each part—not to provide a production-ready LLM.

## What's included

| File | Description |
| --- | --- |
| `bigram.py` | Runnable character-level Bigram baseline. It builds a vocabulary from the text, creates shifted input/target batches, trains with AdamW, evaluates train/validation loss, and generates text. |
| `gpt_dev.ipynb` | Step-by-step experiments covering character encoding/decoding, train/validation splitting, batches and targets, the Bigram model, tensor shapes, causal weighted averages, self-attention, and a simple LayerNorm implementation. |
| `input.txt` | Tiny Shakespeare text corpus used by the character-level examples. |
| `pyproject.toml` / `uv.lock` | Python project metadata and locked dependencies. |

## Bigram baseline

The standalone script `bigram.py` trains a simple character-level next-token model:

- Builds a character vocabulary from `input.txt`.
- Splits the text into contiguous training and validation portions.
- Samples batches of shifted input/target sequences.
- Uses an embedding lookup table as the Bigram next-character score table.
- Optimizes cross-entropy loss with AdamW.
- Generates a sample after training.

The script uses CUDA when available and otherwise falls back to CPU. Its main hyperparameters (batch size, block size, learning rate, and training steps) are defined near the top of the file.

## Getting started

This repository includes a `uv.lock` file. With [uv](https://docs.astral.sh/uv/), run:

```bash
uv sync
uv run python bigram.py
```

To explore the notebook:

```bash
uv run jupyter lab gpt_dev.ipynb
```

Run notebook cells from top to bottom. The standalone Bigram script expects to be run from the repository root so it can find `input.txt`.

## Current scope

The committed code includes the Bigram baseline and the notebook experiments listed above. A later **MiniGPT** training run (approximately 10.79M parameters) has been completed locally, but the `minigpt.py` script is not currently present in this GitHub repository. Add the script and the configuration needed to reproduce that run before treating the larger-model experiment as part of this repository.

No trained model checkpoint is included; the Bigram script trains from scratch when run.

## Reference

- Andrej Karpathy — [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY)
- [Andrej Karpathy's educational repositories](https://github.com/karpathy)

This is an independent learning implementation inspired by the video, not the official nanoGPT repository.
