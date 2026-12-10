# Generative AI at the Edge

This repository collects samples and workshops that run self-managed generative AI on AWS hybrid and edge infrastructure. Each project serves its models on Amazon EC2 GPU instances in an AWS Local Zone and calls them from applications in the same VPC.

All of these projects are examples and should not be deployed directly in a production environment.

## Projects

| Project | Type | What you build | Models and serving | Edge location |
|---|---|---|---|---|
| [SLM chatbots and RAG](slm-chatbots-rag/) | Sample, presented at AWS re:Invent 2024 (HYB318) | A chatbot, a side-by-side model comparison, a PDF knowledge base and a RAG application | Mistral-7B-Instruct-v0.3 and SmolLM2-1.7B-Instruct with llama.cpp, all-MiniLM-L6-v2 embeddings | Local Zone |
| [IDP agents workshop](idp-agents-workshop/) | AWS Workshop Studio workshop | Strands agents that plan, extract, validate and export fictional invoice data, with an evaluation, a Local Zone deployment and a recovery with human approval | Qwen3.5-9B with vLLM | Local Zone `us-west-2-lax-1b` |
| Hybrid edge agents workshop (in development) | AWS Workshop Studio workshop | A fine-tuned encoder that classifies support requests, and a Strands agent that acts only on requests that a deterministic policy accepts | DeBERTa-v3-large and Qwen2.5-7B-Instruct with vLLM | Local Zone |

Each project folder is independent. It has its own instructions, infrastructure template, dependencies and tests, and shares no code with the other projects.

## Which project to start with

- To see small language models answer with and without retrieved documents, start with the [SLM chatbots and RAG](slm-chatbots-rag/) sample.
- To build agents that process documents and are measured against known answers, follow the [IDP agents workshop](idp-agents-workshop/).
- To combine a fine-tuned classifier with an agent and limit what the agent may do, follow the hybrid edge agents workshop when it is published.

## Concepts

The [docs](docs/) folder explains the concepts that the projects share, with links to the AWS documentation:

- [Edge services](docs/edge-services.md): AWS Local Zones, AWS Outposts and the connection to a company site
- [Model serving](docs/model-serving.md): llama.cpp and vLLM on GPU instances
- [Architecture patterns](docs/architecture-patterns.md): chatbot, RAG, agents with deterministic gates, document processing
- [Security design notes](docs/security-design-notes.md): the choices the projects make and the AWS guidance for production
- [Glossary](docs/glossary.md)

## Costs

Every project creates billable resources in your AWS account, including GPU instances that are charged while they run. Each project describes its resources and how to delete them. Delete the resources when you finish.

## Security

See [CONTRIBUTING](CONTRIBUTING.md#security-issue-notifications) for more information.

## License

This library is licensed under the MIT-0 License. See the [LICENSE](LICENSE) file. The [NOTICE](NOTICE) file lists the third-party packages of the SLM chatbots and RAG sample. Each workshop folder lists its own third-party components.
