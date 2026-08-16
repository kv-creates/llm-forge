# Quick Start

This guide will walk you through training your first model with LLM Forge.

## 1. Initialize a Project

```bash
llm-forge init ./my-first-llm --model-type llama --size 1b
cd my-first-llm
```

This creates a `config.yaml` with a 1B parameter model configuration suitable for quick experimentation.

## 2. Prepare Data

Download a sample dataset:

```bash
python scripts/prepare_data.py download tatsu-lab/alpaca ./data --text-column text
```

Or use your own JSONL file:

```jsonl
{"text": "Your training text here."}
{"text": "Another training example."}
```

## 3. Configure Training

Edit `config.yaml` to point to your data:

```yaml
data:
  train_file: "./data/train.jsonl"
  validation_file: "./data/validation.jsonl"
  max_seq_length: 512
```

For quick testing, reduce training steps:

```yaml
trainer:
  max_steps: 100
  eval_steps: 25
  save_steps: 25
```

## 4. Train

```bash
llm-forge train --config config.yaml
```

Training outputs:
- Checkpoints in `outputs/checkpoint-{step}/`
- Best model in `outputs/best/`
- Logs in TensorBoard and Weights & Biases

## 5. Evaluate

```bash
llm-forge evaluate --config config.yaml --checkpoint outputs/best
```

## 6. Generate

```bash
llm-forge generate --config config.yaml --checkpoint outputs/best --prompt "The future of AI is"
```

## Next Steps

- [Configuration Guide](configuration.md) - Learn all configuration options
- [Training Guide](../user-guide/training.md) - Advanced training techniques
- [LoRA/QLoRA Guide](../user-guide/lora.md) - Parameter-efficient fine-tuning