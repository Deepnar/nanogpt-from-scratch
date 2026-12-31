# NanoGPT From Scratch

A PyTorch implementation of a character-level Bigram language model and a small decoder-only GPT, trained from randomly initialized weights on the Tiny Shakespeare corpus.

The repository follows Andrej Karpathy's **Let's build GPT: from scratch, in code, spelled out** as a technical reference. It records the progression from next-character prediction to a Transformer with causal self-attention.

## What's in the repository

| File | Purpose |
| --- | --- |
| `bigram.py` | Runnable character-level Bigram baseline. |
| `minigpt.py` | Small decoder-only GPT with causal multi-head self-attention, feed-forward layers, residual connections, LayerNorm, dropout, and a training loop. |
| `gpt_dev.ipynb` | Experiments with character tokenization, shifted input/target batches, tensor shapes, causal weighted averages, self-attention, and LayerNorm. |
| `input.txt` | Tiny Shakespeare text corpus used by the models. |
| `pyproject.toml` / `uv.lock` | Python project metadata and locked dependencies. |

## Models

### Character-level Bigram

Run:

```bash
uv run python bigram.py
```

The Bigram baseline learns a next-character score distribution directly from an embedding lookup table. It uses the current character to predict the next character and has no Transformer blocks or long-range context.

### MiniGPT

Run:

```bash
uv run python minigpt.py
```

MiniGPT trains a decoder-only Transformer from scratch on the same character-level corpus.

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

A recorded run completed 5,000 steps with training loss **0.8544** and validation loss **1.5629**. The lowest recorded validation loss was **1.4920 at step 3,000**; validation loss then rose while training loss continued to fall, showing overfitting on this relatively small corpus.

The script currently generates a sample after training. It does not save checkpoints or automatically restore the best validation-loss checkpoint.

## Trained Checkpoint

The repository includes `minigpt-best.pt`, containing the model
weights from the training run with the lowest validation loss.

The checkpoint also stores the tokenizer mappings, model
configuration, training step, and validation loss.

## Getting started

This repository includes a `uv.lock` file. Install the environment with [uv](https://docs.astral.sh/uv/):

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

The scripts expect `input.txt` in the current working directory, so run them from the repository root. PyTorch uses CUDA when available and otherwise falls back to CPU.

## Dataset

The models use the Tiny Shakespeare character-level corpus. The source file is available in [Karpathy's char-rnn repository](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt).

The MIT license in this repository applies to its original code; it does not change the terms or status of the source corpus.

## Scope

This repository currently covers character-level language modelling: a Bigram baseline and a small GPT trained on Tiny Shakespeare. It is not a general-purpose chatbot or a reproduction of the full GPT-2 training run. The next planned steps are a BPE tokenizer implementation and a separate GPT-2 124M reproduction.

## Reference

- Andrej Karpathy — [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1YI)
- [Andrej Karpathy's GitHub](https://github.com/karpathy)

The code here is an independent implementation developed while following the lecture; it is not the official nanoGPT repository.

## License

The original code in this repository is released under the [MIT License](LICENSE). The Tiny Shakespeare corpus remains attributed to its source repository and is not relicensed by this project.
