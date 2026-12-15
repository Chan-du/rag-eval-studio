---
category: inference
domain: transformers
---
# Transformer Architecture & Inference Optimization

## Scaled Dot-Product Self-Attention
Transformers replace recurrence with multi-head self-attention, allowing every token to attend directly to every other token in parallel. Attention weights are computed via softmax((Q * K^T) / sqrt(d_k)) * V, where scaling by sqrt(d_k) prevents dot products from growing too large and pushing softmax gradients into vanishing regions.

## KV Caching for Autoregressive Decoding
During autoregressive text generation, recomputing key and value projections for all previous tokens at every decoding step is computationally wasteful. KV caching stores previously computed K and V tensors in GPU HBM so each new token only attends to cached states, reducing per-step generation complexity from quadratic to linear in sequence length.

## FlashAttention & Positional Encoding
FlashAttention is an IO-aware exact attention algorithm that tiles Q, K, and V blocks in fast GPU SRAM to avoid materializing the full N x N attention matrix in high-bandwidth memory, delivering 2x to 4x speedups with lower memory usage. Modern LLMs also adopt Rotary Position Embeddings (RoPE), which encode relative token distances by rotating query and key vectors in complex space.
