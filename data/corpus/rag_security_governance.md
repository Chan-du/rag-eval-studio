---
category: security
domain: governance
---
# RAG Security, Prompt Injection Defense, and Access Control

## Direct vs Indirect Prompt Injection
Direct prompt injection occurs when an end user attempts to override system instructions in their query. Indirect prompt injection is far subtler in RAG and agentic systems: adversarial instructions hidden inside retrieved web pages, PDFs, or emails hijack the model's behavior once injected into the prompt context. Defense in depth separates untrusted retrieved data from system instructions and validates all downstream tool calls.

## Document-Level ACLs and Tenant Isolation
Enterprise RAG pipelines must enforce authorization before retrieval, never after generation. Every indexed chunk should carry access-control metadata such as tenant_id, department, or security_clearance so the retriever executes pre-filtered queries scoped strictly to the authenticated caller's permissions, preventing cross-tenant data leakage.

## PII Redaction and Audit Logging
Before indexing documents or logging prompts, automated pipelines run PII detectors to mask emails, SSNs, and API keys. Immutable audit logs record the caller identity, retrieved chunk IDs, prompt versions, and latency telemetry for compliance reviews and incident forensics.
