---
category: training
domain: finetuning
---
# Fine-Tuning, LoRA, and Alignment Techniques

## When to Use RAG vs Fine-Tuning
Use Retrieval-Augmented Generation when knowledge changes frequently, requires strict source attribution, or lives in proprietary databases. Use fine-tuning when you need to adapt a model's output style, domain jargon, structured tool-calling reliability, or latency-sensitive behavior on a narrow task. Many production systems combine both approaches.

## Low-Rank Adaptation (LoRA) and QLoRA
Full-parameter fine-tuning of billion-parameter LLMs requires enormous GPU memory for optimizer states and gradients. LoRA freezes the base model weights and injects trainable low-rank decomposition matrices A and B into attention projection layers, reducing trainable parameters by over 99 percent. QLoRA goes further by quantizing the frozen base model to 4-bit NormalFloat (NF4) with double quantization, enabling 65B-parameter fine-tuning on a single high-memory GPU.

## Preference Alignment with DPO
After supervised fine-tuning (SFT), models are aligned to human preferences. Direct Preference Optimization (DPO) simplifies Reinforcement Learning from Human Feedback (RLHF) by eliminating the separate reward model and PPO loop, directly optimizing the policy on chosen versus rejected response pairs using a closed-form binary cross-entropy objective.
