# Configuration

LLM Forge uses YAML configuration files for all settings. The configuration is organized into sections.

## Configuration Structure

```yaml
model:
  architecture:      # Model architecture parameters
  quantization:      # Quantization settings
  lora:              # LoRA adapter settings
  ...

trainer:
  output_dir:        # Output directory
  num_train_epochs:  # Training epochs
  ...

data:
  train_file:        # Training data
  validation_file:   # Validation data
  ...

evaluation:
  metrics:           # Evaluation metrics
  generation:        # Generation parameters
  ...

wandb:
  enabled:           # Enable wandb
  project:           # Wandb project
  ...
```

## Model Architecture

```yaml
model:
  architecture:
    model_type: "llama"           # Model type
    hidden_size: 4096             # Hidden dimension
    num_hidden_layers: 32         # Number of layers
    num_attention_heads: 32       # Attention heads
    num_key_value_heads: 8        # KV heads (GQA)
    intermediate_size: 11008      # FFN size
    vocab_size: 32000             # Vocabulary size
    max_position_embeddings: 4096 # Max sequence length
    rms_norm_eps: 1e-6            # RMSNorm epsilon
    rope_theta: 10000.0           # RoPE base frequency
```

### Common Architectures

| Size | Hidden | Layers | Heads | KV Heads | Intermediate |
|------|--------|--------|-------|----------|--------------|
| 1B   | 2048   | 16     | 16    | 4        | 5504         |
| 7B   | 4096   | 32     | 32    | 8        | 11008        |
| 13B  | 5120   | 40     | 40    | 8        | 13824        |
| 70B  | 8192   | 80     | 64    | 8        | 28672        |

## Training Configuration

```yaml
trainer:
  output_dir: "./outputs"
  num_train_epochs: 3
  max_steps: -1
  per_device_train_batch_size: 4
  per_device_eval_batch_size: 4
  gradient_accumulation_steps: 4
  eval_strategy: "steps"
  eval_steps: 500
  save_strategy: "steps"
  save_steps: 500
  save_total_limit: 3
  logging_steps: 10
  learning_rate: 2e-4
  weight_decay: 0.01
  warmup_ratio: 0.03
  lr_scheduler_type: "cosine"
  bf16: true
  tf32: true
  seed: 42
```

### Key Parameters

- **gradient_accumulation_steps**: Effective batch size = batch_size * grad_accum * num_gpus
- **learning_rate**: Base learning rate (scaled by batch size)
- **warmup_ratio**: Fraction of steps for warmup
- **bf16**: Use BF16 mixed precision (requires Ampere+ GPU)
- **save_total_limit**: Maximum checkpoints to keep

## Data Configuration

```yaml
data:
  train_file: "./data/train.jsonl"
  validation_file: "./data/val.jsonl"
  dataset_name: "tatsu-lab/alpaca"
  text_column: "text"
  max_seq_length: 4096
  preprocessing_num_workers: 4
  pack_sequences: true
  add_eos_token: true
  validation_split_percentage: 5
```

### Data Sources

1. **Local files**: JSONL format with `text` field
2. **HuggingFace datasets**: Any dataset on the Hub
3. **Chat format**: Conversations with `messages` field

## LoRA Configuration

```yaml
model:
  lora:
    r: 16                    # Rank
    alpha: 32                # Alpha
    dropout: 0.05            # Dropout
    target_modules:          # Target modules
      - "q_proj"
      - "k_proj"
      - "v_proj"
      - "o_proj"
      - "gate_proj"
      - "up_proj"
      - "down_proj"
```

### LoRA Tips

- Lower `r` (8-16) for smaller models
- Higher `alpha` (2-4x r) for stronger adaptation
- Target all attention + FFN modules for best results

## Quantization Configuration

```yaml
model:
  quantization:
    load_in_4bit: true
    bnb_4bit_quant_type: "nf4"
    bnb_4bit_compute_dtype: "float16"
    bnb_4bit_use_double_quant: true
```

### QLoRA

Combine quantization with LoRA for maximum memory efficiency:

```yaml
model:
  quantization:
    load_in_4bit: true
  lora:
    r: 64
    alpha: 16
```

## Environment Variables

Override config with environment variables:

```bash
LLM_FORGE_TRAINER__LEARNING_RATE=1e-4 llm-forge train --config config.yaml
```

Nested keys use double underscore `__` as separator.