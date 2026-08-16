# LLM Forge

A comprehensive open-source framework for building, training, and deploying custom Large Language Models.

## Features

- **Custom Model Architectures**: Build Llama-style models from scratch with configurable dimensions
- **Flexible Training**: Support for full fine-tuning, LoRA, and QLoRA with mixed precision
- **Multiple Quantization**: 4-bit and 8-bit quantization via bitsandbytes, GPTQ, AWQ
- **Distributed Training**: FSDP and DeepSpeed integration for multi-GPU training
- **Experiment Tracking**: Built-in Weights & Biases and TensorBoard integration
- **Evaluation Suite**: Perplexity, accuracy, and benchmark evaluation
- **Model Merging**: Merge LoRA adapters back into base model
- **CLI Interface**: Simple command-line tools for all operations

## Quick Links

- [Installation](getting-started/installation.md)
- [Quick Start](getting-started/quickstart.md)
- [Configuration Guide](getting-started/configuration.md)
- [Training Guide](user-guide/training.md)
- [API Reference](api/core.md)

## Installation

```bash
git clone https://github.com/kv-creates/llm-forge.git
cd llm-forge
pip install -e ".[dev]"
```

## Quick Start

```bash
# Initialize a new project
llm-forge init ./my-llm --model-type llama --size 7b
cd my-llm

# Train the model
llm-forge train --config config.yaml

# Generate text
llm-forge generate --config config.yaml --checkpoint outputs/best --prompt "Hello world"
```

## Documentation

| Section | Description |
|---------|-------------|
| [Getting Started](getting-started/installation.md) | Installation and first steps |
| [User Guide](user-guide/training.md) | Detailed usage guides |
| [Model Architectures](models/overview.md) | Supported model types |
| [Data Preparation](data/preparation.md) | Data formats and processing |
| [Advanced Topics](advanced/custom-models.md) | Custom models, callbacks, tracking |
| [API Reference](api/core.md) | Complete API documentation |

## Community

- [GitHub Issues](https://github.com/kv-creates/llm-forge/issues) - Bug reports and feature requests
- [GitHub Discussions](https://github.com/kv-creates/llm-forge/discussions) - Questions and discussions
- [Contributing Guide](contributing.md) - How to contribute

## License

MIT License - see [LICENSE](../LICENSE) for details.