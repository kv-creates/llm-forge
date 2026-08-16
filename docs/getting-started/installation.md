# Installation

## Requirements

- Python 3.10+
- CUDA 11.8+ (for GPU training)
- 8GB+ RAM (16GB+ recommended)
- 20GB+ disk space

## Install from Source

```bash
git clone https://github.com/kv-creates/llm-forge.git
cd llm-forge
pip install -e ".[dev]"
```

## Install with Optional Dependencies

```bash
# Distributed training (FSDP, DeepSpeed)
pip install -e ".[distributed]"

# Quantization (GPTQ, AWQ)
pip install -e ".[quantization]"

# Documentation
pip install -e ".[docs]"

# All features
pip install -e ".[dev,distributed,quantization,docs]"
```

## Docker Installation

```bash
docker build -t llm-forge:latest .
docker run --gpus all -it llm-forge:latest --help
```

## Verify Installation

```bash
llm-forge --help
llm-forge info --config configs/train_7b.yaml
```

## Troubleshooting

### CUDA Issues

Ensure PyTorch is installed with the correct CUDA version:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### bitsandbytes Issues

On Windows, bitsandbytes requires additional setup. Consider using WSL2 or Linux.

### Memory Issues

If you encounter OOM errors:

- Reduce `per_device_train_batch_size`
- Increase `gradient_accumulation_steps`
- Enable `gradient_checkpointing`
- Use LoRA/QLoRA instead of full fine-tuning