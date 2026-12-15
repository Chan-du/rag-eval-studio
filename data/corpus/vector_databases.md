---
category: retrieval
domain: vector_db
---
# Vector Databases & Approximate Nearest Neighbor Indexing

## HNSW Graph Indexing
Hierarchical Navigable Small World (HNSW) is the most widely used in-memory Approximate Nearest Neighbor (ANN) index for low-latency vector search. HNSW constructs a multi-layered proximity graph where upper layers contain long-range links for fast coarse navigation and lower layers contain dense local connections for high recall. Tuning efSearch at query time trades off latency for higher recall.

## IVF-PQ and Vector Quantization
When embedding collections scale to hundreds of millions of vectors, storing full float32 embeddings in RAM becomes expensive. Inverted File with Product Quantization (IVF-PQ) partitions the vector space into Voronoi cells via k-means clustering and compresses sub-vectors into compact codebook indices. Scalar quantization (int8) and binary quantization further cut memory footprints by 4x to 32x with minimal accuracy loss when paired with rescoring.

## Distance Metrics & Metadata Filtering
Cosine similarity measures the angle between two vectors and is equivalent to dot product when embeddings are L2-normalized. Production vector databases also support pre-filtering and single-stage filtered ANN search so queries can constrain results by tenant ID, timestamp, or document category without collapsing recall.
