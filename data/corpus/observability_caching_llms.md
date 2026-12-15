---
category: evaluation
domain: observability
---
# LLM Observability, Caching & Query Expansion

## Query Expansion with PRF and HyDE
Users frequently phrase questions with everyday wording that misses exact terms inside technical documentation. Pseudo-Relevance Feedback (PRF) inspects the top initial retrieval hits and appends high-signal domain terms back into a second-pass query to boost recall without external LLM calls. Hypothetical Document Embeddings (HyDE) prompts an LLM to synthesize a brief hypothetical answer passage and embeds that passage to bridge the vocabulary gap between short questions and detailed documents.

## LRU and Semantic Query Caching
Production RAG gateways avoid redundant retrieval and LLM billing by layering an LRU/TTL exact-query cache with a semantic cache keyed by high-similarity query embeddings. Tracking cache hit rate alongside P50 and P95 latency lets platform teams cut inference spend by 30 to 60 percent on repetitive enterprise traffic while invalidating cache entries immediately when the corpus changes.

## Citation Attribution & Experiment Tracking
Verifying only that an inline citation index like [1] is within bounds misses misattributed citations where a model attaches [2] to a claim actually supported by [1]. Sentence-level citation attribution checks each cited sentence directly against the specific chunk it references. Logging every benchmark run—including git commit SHA, chunking strategy, alpha weight, and P95 latency—into an experiment tracker gives teams full reproducibility across releases.
