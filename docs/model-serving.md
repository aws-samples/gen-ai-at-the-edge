# Model serving

Every project serves its models itself on an EC2 GPU instance, instead of calling a managed model service. The instance runs an inference server that the applications call over the VPC network or the loopback interface.

## Inference servers

| Server | Used by | How the projects run it |
|---|---|---|
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | [SLM chatbots and RAG](../slm-chatbots-rag/) | Built with CUDA on the instance. The Hugging Face weights are converted to a GGUF file with 16-bit floats, and `llama-server` serves its completion endpoint |
| [vLLM](https://docs.vllm.ai/en/latest/) | [IDP agents workshop](../idp-agents-workshop/), hybrid edge agents workshop (in development) | Serves an OpenAI-compatible API. The agents use tool calling through this API |

## Models

| Project | Models | Role |
|---|---|---|
| SLM chatbots and RAG | Mistral-7B-Instruct-v0.3, SmolLM2-1.7B-Instruct, all-MiniLM-L6-v2 | Two generative models compared side by side, and a sentence embedding model for RAG |
| IDP agents workshop | Qwen3.5-9B at a pinned revision | Planning, extraction and diagnosis agents |
| Hybrid edge agents workshop (in development) | DeBERTa-v3-large fine-tuned as a classifier, Qwen2.5-7B-Instruct | An encoder that classifies the request intent, and a decoder that calls tools and writes the response |

Review the license of each model on its model card before reuse.

## Sizing

The GPU memory of the instance bounds the model size, the context length and the number of parallel requests. Each project records the instance type and the settings it was tested with:

| Project | Instance type | Location |
|---|---|---|
| SLM chatbots and RAG | `g4dn.12xlarge` (template default), one instance per model | `us-west-2-lax-1a` (template default) |
| IDP agents workshop | `g7e.4xlarge` | `us-west-2-lax-1b` |
| Hybrid edge agents workshop (in development) | To be confirmed during its review | Los Angeles Local Zone |

Instance offerings differ between Local Zones and change over time. Check the offering in the target zone before you deploy.

- [Accelerated computing instance types](https://docs.aws.amazon.com/ec2/latest/instancetypes/ac.html)
- [AWS Deep Learning AMIs](https://docs.aws.amazon.com/dlami/latest/devguide/what-is-dlami.html), which the projects use as the GPU instance image
