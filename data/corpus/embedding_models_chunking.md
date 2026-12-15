---
category: retrieval
domain: embeddings
---
# Embedding Models, Semantic Chunking & Context Packing

## Bi-Encoders vs Cross-Encoders
Bi-encoders map queries and passages independently into a shared dense vector space so passage embeddings can be precomputed and indexed in an ANN store for millisecond retrieval. Cross-encoders concatenate the query and candidate passage together and run full cross-attention across every token pair, yielding far higher ranking accuracy at the cost of higher latency—making them ideal as Stage-2 rerankers over the top 15 to 30 Stage-1 candidates.

## Semantic Chunking & Late Chunking
Fixed-character windows slice across topic boundaries and lose contextual coherence. Semantic chunking embeds individual sentences and places split boundaries wherever cosine similarity between adjacent sentences drops sharply below a percentile threshold, keeping cohesive ideas intact. Late chunking preserves long-range pronoun and entity references by running a long-context embedding model over the full document before mean-pooling token vectors into chunk embeddings.

## Matryoshka Representation Learning (MRL)
Matryoshka Representation Learning trains embedding models so the most important semantic information is concentrated in the leading dimensions. Teams can truncate a 1536-dimensional embedding down to 256 or 512 dimensions at query or storage time, cutting vector database memory costs by 3x to 6x while retaining over 95 percent of retrieval quality.

## Context Packing & Lost-in-the-Middle Reordering
Before invoking the LLM, a context packer prunes near-duplicate overlapping chunks, enforces a strict token budget so prompts never overflow, and optionally applies Lost-in-the-Middle reordering—placing the highest-relevance evidence at the beginning and end of the context window where transformer attention is empirically strongest.
