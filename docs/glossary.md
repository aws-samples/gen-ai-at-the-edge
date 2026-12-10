# Glossary

| Term | Meaning in this repository |
|---|---|
| Agent | A language model that decides which tools to call to complete a task, run with the Strands Agents SDK in the workshops |
| Decoder-only model | A transformer that generates text one token at a time, each token attending only to earlier tokens. Mistral, SmolLM2 and Qwen are decoder-only models |
| Embedding | A vector that represents the meaning of a text, used to find similar passages |
| Encoder-only model | A transformer that reads the whole input at once, each token attending to every other token. DeBERTa is an encoder-only model, used here to classify requests |
| GGUF | The model file format that llama.cpp loads |
| Guard | In the IDP agents workshop, the service in front of vLLM that checks the API key and applies request limits |
| LoRA | Low-rank adaptation, a fine-tuning method that trains small adapter matrices instead of all model weights |
| Local Zone | An AWS infrastructure location that extends a Region to a metropolitan area |
| Outpost | AWS infrastructure installed at a site that the customer operates |
| Parent Region | The AWS Region that a Local Zone or an Outpost is connected to |
| pgvector | A PostgreSQL extension that stores vectors and searches them by similarity |
| RAG | Retrieval augmented generation, where retrieved passages are added to the prompt |
| SLM | Small language model, a generative model small enough to run on a single GPU instance |
| Tool | A function that an agent can call, which runs a controlled operation and returns its result |
| vLLM | An open source inference server for language models with an OpenAI-compatible API |
