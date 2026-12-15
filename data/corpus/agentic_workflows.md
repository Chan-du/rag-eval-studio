---
category: agents
domain: orchestration
---
# Agentic LLM Workflows & Tool Calling

## ReAct and Tool Orchestration
Agentic LLM systems extend single-turn generation into iterative reasoning-and-acting loops. The ReAct (Reason + Act) pattern interleaves chain-of-thought reasoning traces with external tool invocations such as search APIs, SQL executors, or code interpreters, feeding tool observations back into the model's context until a stopping criterion is met.

## Structured Outputs and Guardrails
Reliable agents depend on strict schema validation using JSON Schema or Pydantic models so downstream tools never receive malformed arguments. Production agent architectures add input/output guardrails, maximum step budgets, tool permission scopes, and human-in-the-loop approval gates for irreversible actions like deleting records or executing financial transactions.

## Reflection and Multi-Agent Routing
Self-reflection patterns ask a critic prompt or secondary model to inspect draft outputs against task constraints before returning them to the user. For complex workflows, a supervisor or router agent delegates specialized sub-tasks—such as retrieval, code execution, and verification—to focused worker agents with narrow toolsets.
