---
category: retrieval
domain: rag
---
# Hybrid RAG Architecture & Retrieval Best Practices

## Why Hybrid Retrieval Matters
Pure dense vector search excels at semantic similarity and paraphrased queries, but it frequently misses exact technical identifiers, error codes, acronyms, and rare domain terms. Conversely, lexical retrievers like BM25 excel at exact keyword matching but fail when users phrase questions with synonyms. Hybrid retrieval combines both paradigms to maximize recall across diverse query types.

## Reciprocal Rank Fusion (RRF)
Reciprocal Rank Fusion merges ranked lists from heterogeneous retrievers without requiring score calibration. For each candidate document d, RRF computes score(d) = sum(w_i / (k + rank_i(d))), where k is a smoothing constant typically set to 60. Because RRF operates on ranks rather than raw cosine or BM25 scores, it is robust to scale mismatches and outlier scores.

## Two-Stage Retrieval & Reranking
High-precision RAG systems retrieve a broad candidate pool (for example top 16 to 30 chunks) via hybrid search and then pass candidates through a second-stage reranker. Cross-encoder or cross-signal rerankers jointly inspect query terms, phrase proximity, and section headings to push the single best passage to rank 1, sharply boosting MRR and NDCG@K.

## Section-Aware Chunking
Naive fixed-character chunking often splits sentences and separates headings from their explanations. Section-aware recursive chunking preserves Markdown headings as metadata and splits on sentence boundaries with an overlap window of 15 to 20 percent. Keeping chunk sizes between 300 and 600 characters balances retrieval precision with sufficient context for grounded synthesis.

## Grounded Generation & Inline Citations
To minimize hallucinations, RAG prompts should instruct the model to rely exclusively on numbered retrieved snippets and attach inline citations such as [1] or [2] to factual claims. Post-generation verification can then measure citation precision and lexical faithfulness against the retrieved context.
