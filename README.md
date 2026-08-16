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

## Installation

### From Source

```bash
git clone https://github.com/kv-creates/llm-forge.git
cd llm-forge
pip install -e ".[dev]"
```

### With Optional Dependencies

```bash
# For distributed training
pip install -e ".[distributed]"

# For quantization
pip install -e ".[quantization]"

# For documentation
pip install -e ".[docs]"
```

## Quick Start

### 1. Initialize a New Project

```bash
llm-forge init ./my-llm-project --model-type llama --size 7b
cd my-llm-project
```

This creates a `config.yaml` with default settings for a 7B parameter Llama model.

### 2. Configure Your Training

Edit `config.yaml` to customize:
- Model architecture (hidden size, layers, heads)
- Training hyperparameters (learning rate, batch size, epochs)
- Data sources (local files or HuggingFace datasets)
- LoRA/QLoRA settings
- Logging and checkpointing

### 3. Train Your Model

```bash
# Train from scratch
llm-forge train --config config.yaml

# Resume from checkpoint
llm-forge train --config config.yaml --resume outputs/checkpoint-1000

# Train with LoRA (lower memory)
# Edit config.yaml to enable lora section first
llm-forge train --config config.yaml
```

### 4. Evaluate Your Model

```bash
llm-forge evaluate --config config.yaml --checkpoint outputs/best
```

### 5. Generate Text

```bash
llm-forge generate --config config.yaml --checkpoint outputs/best --prompt "Explain quantum computing:"
```

### 6. Merge LoRA Adapters

```bash
llm-forge merge --config config.yaml --checkpoint outputs/checkpoint-5000 --output ./merged-model
```

## Configuration

LLM Forge uses YAML configuration files with the following structure:

```yaml
model:
  architecture:
    model_type: "llama"
    hidden_size: 4096
    num_hidden_layers: 32
    num_attention_heads: 32
    num_key_value_heads: 8
    intermediate_size: 11008
    vocab_size: 32000
    max_position_embeddings: 4096

  lora:
    r: 16
    alpha: 32
    dropout: 0.05
    target_modules: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

trainer:
  num_train_epochs: 3
  per_device_train_batch_size: 4
  gradient_accumulation_steps: 4
  learning_rate: 2e-4
  warmup_ratio: 0.03
  bf16: true

data:
  dataset_name: "tatsu-lab/alpaca"
  max_seq_length: 4096
  pack_sequences: true
```

See `configs/train_7b.yaml` for a complete example.

## Model Architectures

| Size | Hidden | Layers | Heads | KV Heads | Intermediate | Params |
|------|--------|--------|-------|----------|--------------|--------|
| 1B   | 2048   | 16     | 16    | 4        | 5504         | ~1.3B  |
| 7B   | 4096   | 32     | 32    | 8        | 11008        | ~7B    |
| 13B  | 5120   | 40     | 40    | 8        | 13824        | ~13B   |
| 70B  | 8192   | 80     | 64    | 8        | 28672        | ~70B   |

## Data Formats

### JSONL Format (Recommended)

```jsonl
{"text": "Your training text here."}
{"text": "Another training example."}
```

### Chat Format

```jsonl
{"messages": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi there!"}]}
```

### HuggingFace Datasets

Any dataset on the HuggingFace Hub can be used:

```yaml
data:
  dataset_name: "your-username/your-dataset"
  text_column: "text"
```

## Advanced Usage

### Distributed Training with FSDP

```bash
# Configure in config.yaml
trainer:
  fsdp: "full_shard auto_wrap"
  fsdp_config:
    sharding_strategy: "FULL_SHARD"
    backward_prefetch: "BACKWARD_PRE"
```

```bash
torchrun --nproc_per_node=8 -m llm_forge.cli.main train --config config.yaml
```

### DeepSpeed Integration

```yaml
trainer:
  deepspeed: "ds_config.json"
```

### Quantization (QLoRA)

```yaml
model:
  quantization:
    load_in_4bit: true
    bnb_4bit_quant_type: "nf4"
    bnb_4bit_compute_dtype: "float16"
    bnb_4bit_use_double_quant: true
  lora:
    r: 64
    alpha: 16
```

### Custom Tokenizer

```yaml
model:
  tokenizer_name_or_path: "path/to/tokenizer"
  pretrained_model_name_or_path: "path/to/model"
```

## Project Structure

```
llm-forge/
├── src/llm_forge/
│   ├── core/
│   │   ├── config.py      # Configuration classes
│   │   ├── model.py       # Model architecture
│   │   ├── data.py        # Data processing
│   │   └── trainer.py     # Training loop
│   ├── models/            # Model loading utilities
│   ├── evaluation/        # Evaluation utilities
│   ├── utils/             # Helper functions
│   ├── cli/               # Command-line interface
│   └── config/            # Config module
├── configs/               # Example configurations
├── tests/                 # Unit and integration tests
├── scripts/               # Utility scripts
└── docs/                  # Documentation
```

## Testing

```bash
# Run unit tests
pytest tests/unit -v

# Run integration tests (requires GPU)
pytest tests/integration -v --gpu

# Run with coverage
pytest --cov=llm_forge tests/
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests and linting
5. Submit a pull request

### Code Style

```bash
# Format code
ruff format .

# Lint
ruff check .

# Type check
mypy src/
```

## License

MIT License - see LICENSE file for details.

## Citation

If you use LLM Forge in your research, please cite:

```bibtex
@software{llm_forge,
  title = {LLM Forge: A Framework for Custom LLM Training},
  author = {kv-creates},
  year = {2024},
  url = {https://github.com/kv-creates/llm-forge}
}
```

## Acknowledgments

- HuggingFace Transformers for the model implementations
- PyTorch for the deep learning framework
- Microsoft DeepSpeed for distributed training
- PEFT for LoRA implementations
- bitsandbytes for quantization

## Support

- Issues: [GitHub Issues](https://github.com/kv-creates/llm-forge/issues)
- Discussions: [GitHub Discussions](https://github.com/kv-creates/llm-forge/discussions)