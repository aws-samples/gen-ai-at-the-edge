# Architecture patterns

The projects combine a few patterns. This page describes each one as the projects implement it.

## Chatbot

An application sends the user prompt to one model and returns the generated text. The [SLM chatbots and RAG](../slm-chatbots-rag/) sample streams the answer from `llama-server` to the browser.

## Model comparison

The same prompt goes to two models at the same time, and the answers appear side by side. The SLM sample compares Mistral-7B-Instruct-v0.3 with SmolLM2-1.7B-Instruct.

## Retrieval augmented generation (RAG)

The model answers with passages retrieved from a knowledge base instead of only its training data. In the SLM sample:

1. The knowledge base application converts uploaded PDF files to text and splits the text into chunks of 1,024 characters with 10 percent overlap.
2. An embedding service computes a 384-dimension vector per chunk with all-MiniLM-L6-v2.
3. Amazon RDS for PostgreSQL with the pgvector extension stores the chunks and vectors.
4. For a question, the application retrieves up to five chunks with a cosine similarity above 0.8 and adds them to the prompt.

The RAG application shows the answer with and without the retrieved passages.

## Agents with deterministic gates

An agent is a model that decides which tools to call to complete a task. The workshops place deterministic Python checks around the agent, so that code, not the model, decides what is accepted:

- **IDP agents workshop.** Strands agents plan and extract invoice data. Deterministic validators check every amount with `Decimal` arithmetic, an evaluation measures the agents against known answers, and a recovery step needs a human approval before it runs.
- **Hybrid edge agents workshop** (in development). A fine-tuned encoder classifies the intent of each request. A deterministic policy uses the confidence, the margin to the second intent and the risk of the intent to decide whether the agent runs, and which tools it may use.

For the general patterns, see [Building effective agents](https://www.anthropic.com/research/building-effective-agents) and the [Strands Agents documentation](https://strandsagents.com/).

## Intelligent document processing

The IDP agents workshop processes documents in five steps: capture invoices, profile and plan, extract data, validate data, and export to JSON. The model selects values that are bound to their source in the document instead of writing new values.
