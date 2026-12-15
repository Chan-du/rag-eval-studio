---
category: inference
domain: serving
---
# Production LLM Serving & Latency Optimization

## PagedAttention and Continuous Batching
Static batching wastes GPU compute whenever requests in a batch finish at different output lengths. Modern serving engines such as vLLM use continuous iteration-level batching so completed sequences immediately free slots for newly arriving requests. PagedAttention manages the KV cache in non-contiguous fixed-size memory blocks inspired by virtual memory paging, eliminating internal fragmentation and enabling KV prefix sharing across prompts.

## Speculative Decoding
Autoregressive decoding is memory-bandwidth bound because generating each token loads the entire model's weights. Speculative decoding pairs a small draft model with a larger target LLM: the draft model proposes K candidate tokens cheaply, and the target model verifies all K tokens in a single parallel forward pass, yielding 2x to 3x lossless speedups.

## Serving Latency SLAs (TTFT vs TPOT)
Production inference teams track two distinct latency metrics: Time To First Token (TTFT), dominated by prompt prefill compute, and Time Per Output Token (TPOT) or inter-token latency, dominated by memory-bandwidth-bound decoding. Post-training weight quantization formats such as FP8, AWQ, and GPTQ shrink GPU memory footprint and improve decoding throughput.
