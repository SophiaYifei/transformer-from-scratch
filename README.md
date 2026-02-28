# Decoder-Only Transformer from Scratch

A **pure NumPy** implementation of a decoder-only Transformer (GPT-style), built without any PyTorch or high-level deep learning abstractions. Every component — attention, layer normalization, the feed-forward network, and autoregressive generation — is written by hand so that all the math stays visible.

> **Video walkthrough (≈10 min):** https://drive.google.com/file/d/1BzNBj-jgkgy7Wrw9YDtapQqw_WEamPuX/view?usp=sharing

---

## Architecture

**Pre-Norm decoder-only Transformer**, following the GPT-2 / Karpathy style:

```
Input Text
  → Tokenize (characters → integer IDs)
  → Token Embedding  +  Sinusoidal Positional Encoding
  → Transformer Block × N:
       LayerNorm → Multi-Head Masked Self-Attention → + Residual
       LayerNorm → Feed-Forward Network (Linear→ReLU→Linear) → + Residual
  → Final LayerNorm
  → LM Head (Linear projection → vocab logits)
  → Softmax → next-token prediction
```

---

## Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `vocab_size` | 21 | Size of the character vocabulary (derived from sample text) |
| `n_embd` | 32 | Embedding dimension |
| `n_head` | 4 | Number of attention heads |
| `n_layer` | 2 | Number of stacked Transformer blocks |
| `block_size` | 16 | Maximum sequence length (context window) |
| `ffn_hidden` | 128 | Hidden dimension of the FFN (= 4 × n_embd) |
| `head_size` | 8 | Per-head dimension (= n_embd / n_head) |

---

## Implementation Steps

The notebook `transformer.ipynb` walks through the implementation step by step:

| Step | Section | What it does |
|------|---------|--------------|
| 0 | Configuration | Sets all hyperparameters |
| 1 | Tokenization | Character-level vocab, `encode` / `decode` helpers |
| 2 | Weight Initialization | Normal (μ=0, σ=0.02) for weights; zeros/ones for biases/norms |
| 3 | Basic Functions | `layer_norm`, `softmax`, `relu`, `linear` |
| 4 | Embeddings | Token embedding lookup + sinusoidal positional encoding |
| 5 | Single-Head Attention | Q/K/V projections, scaled dot-product, causal mask, softmax |
| 6 | Multi-Head Attention | Runs `n_head` heads in parallel, concatenates, applies output projection |
| 7 | Feed-Forward Network | Two-layer MLP: `n_embd → 4×n_embd → n_embd` with ReLU |
| 8 | Transformer Block | Pre-norm residual block combining MHA and FFN |
| 9 | Forward Pass | Wires all blocks together: embeddings → N blocks → LayerNorm → LM head |
| 10 | Prediction | Softmax the last-position logits, argmax for greedy next-token |
| 11 | Autoregressive Generation | Appends predicted tokens one at a time up to `max_new_tokens` |

---

## Key Design Choices

- **Pure NumPy** — No autograd, no GPU, no PyTorch. Forward pass only; backprop is not implemented.
- **Pre-LayerNorm** — LayerNorm is applied *before* the attention and FFN sub-layers (same as GPT-2), which tends to train more stably than post-norm.
- **Sinusoidal positional encoding** — Uses the original Vaswani et al. formula rather than learned embeddings.
- **Causal (masked) self-attention** — The lower-triangular mask prevents each position from attending to future tokens, making this a *decoder-only* model.
- **Character-level tokenizer** — Keeps the vocabulary tiny (21 characters) so the full pipeline is easy to trace by hand.
- **Random weights** — No training is performed, so generated text is meaningless. The goal is to verify shapes and data flow, not to produce coherent output.

---

## How to Run

**Requirements:** Python 3.x, NumPy, Jupyter

```bash
# Clone the repo
git clone https://github.com/SophiaYifei/transformer-from-scratch.git
cd transformer-from-scratch

# Install dependencies
pip install numpy jupyter

# Launch the notebook
jupyter notebook transformer.ipynb
```

Run all cells top-to-bottom. Each step prints shape information and a short sanity check so you can verify correctness incrementally.

---

## References

- Vaswani et al., *Attention Is All You Need* (2017) — https://arxiv.org/pdf/1706.03762
- Andrej Karpathy, *Let's build GPT from scratch* — https://www.youtube.com/watch?v=kCc8FmEb1nY
- Karpathy's nanoGPT / ng-video-lecture — https://github.com/karpathy/ng-video-lecture

---

## License

MIT
