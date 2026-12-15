---
category: evaluation
domain: mlops
---
# LLM & RAG Evaluation Frameworks

## The RAG Triad
Modern RAG evaluation decomposes system quality into three complementary dimensions known as the RAG Triad: Context Relevance (are the retrieved chunks actually useful for the question?), Faithfulness or Groundedness (are all claims in the generated answer supported by the retrieved context without hallucination?), and Answer Relevance (does the final response directly address the user query?).

## Information Retrieval Metrics
Before blaming the language model, engineers should evaluate the retriever independently using standard IR metrics on a golden dataset. Recall@K measures the fraction of relevant documents retrieved within the top K results. Mean Reciprocal Rank (MRR) rewards placing the first relevant document as close to rank 1 as possible. Normalized Discounted Cumulative Gain (NDCG@K) accounts for both relevance and ranking position across multiple relevant documents.

## Abstention & Failure Mode Diagnosis
A trustworthy RAG system must refuse to answer when the knowledge base lacks supporting evidence rather than hallucinating plausible-sounding claims. Automated evaluation should include unanswerable negative tests to measure abstention accuracy, alongside failure-mode categorization distinguishing retrieval misses from partial recall and grounding failures.

## Golden Datasets & CI Quality Gates
Production LLM teams maintain versioned golden evaluation datasets containing representative user queries, ground-truth relevant document IDs, and reference answers. Running automated evaluation benchmarks and threshold-based quality gates in CI/CD pipelines catches retrieval regressions whenever chunk sizes, embedding models, or prompt templates change.
