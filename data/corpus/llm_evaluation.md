# LLM & RAG Evaluation Frameworks

## The RAG Triad
Modern RAG evaluation decomposes system quality into three complementary dimensions known as the RAG Triad: Context Relevance (are the retrieved chunks actually useful for the question?), Faithfulness or Groundedness (are all claims in the generated answer supported by the retrieved context without hallucination?), and Answer Relevance (does the final response directly address the user query?).

## Information Retrieval Metrics
Before blaming the language model, engineers should evaluate the retriever independently using standard IR metrics on a golden dataset. Recall@K measures the fraction of relevant documents retrieved within the top K results. Mean Reciprocal Rank (MRR) rewards placing the first relevant document as close to rank 1 as possible. Normalized Discounted Cumulative Gain (NDCG@K) accounts for both relevance and ranking position across multiple relevant documents.

## Golden Datasets & Regression Testing
Production LLM teams maintain versioned golden evaluation datasets containing representative user queries, ground-truth relevant document IDs, and reference answers. Running automated evaluation benchmarks in CI/CD pipelines catches retrieval regressions whenever chunk sizes, embedding models, or prompt templates change.
