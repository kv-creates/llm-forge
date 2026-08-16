# Training Guide

## Basic Training

```bash
llm-forge train --config config.yaml
```

## Resume Training

```bash
llm-forge train --config config.yaml --resume outputs/checkpoint-1000
```

## Monitor Training

```bash
# TensorBoard
tensorboard --logdir outputs/logs

# Weights & Biases (automatic if enabled)
```

## Training Strategies

### Full Fine-tuning

Train all model parameters:

```yaml
model:
  lora: null  # Disable LoRA
```

Requires more memory but can achieve better results.

### LoRA Fine-tuning

Train only low-rank adapters:

```yaml
model:
  lora:
    r: 16
    alpha: 32
    target_modules: ["q_proj", "k_proj", "v_proj", "o_proj"]
```

Much lower memory usage, good for large models.

### QLoRA

Quantized LoRA for maximum efficiency:

```yaml
model:
  quantization:
    load_in_4bit: true
    bnb_4bit_quant_type: "nf4"
  lora:
    r: 64
    alpha: 16
```

Enables training 7B+ models on consumer GPUs.

## Memory Optimization

| Technique | Memory Savings | Speed Impact |
|-----------|---------------|--------------|
| Gradient Accumulation | Linear with steps | Minimal |
| Gradient Checkpointing | ~30% | ~20% slower |
| Mixed Precision (BF16) | ~50% | Faster on Ampere+ |
| LoRA | ~90% | Faster |
| QLoRA | ~95% | Slightly slower |
| FSDP | Linear with GPUs | Communication overhead |

## Multi-GPU Training

### Data Parallel (DDP)

```bash
torchrun --nproc_per_node=4 -m llm_forge.cli.main train --config config.yaml
```

### Fully Sharded Data Parallel (FSDP)

```yaml
trainer:
  fsdp: "full_shard auto_wrap"
  fsdp_config:
    sharding_strategy: "FULL_SHARD"
```

```bash
torchrun --nproc_per_node=4 -m llm_forge.cli.main train --config config.yaml
```

### DeepSpeed

```yaml
trainer:
  deepspeed: "ds_config.json"
```

ds_config.json:
```json
{
  "zero_optimization": {
    "stage": 3,
    "offload_param": {"device": "cpu"},
    "offload_optimizer": {"device": "cpu"}
  },
  "fp16": {"enabled": true}
}
```

## Hyperparameter Tuning

### Learning Rate

- Start with 2e-4 for full fine-tuning
- 1e-3 to 5e-4 for LoRA
- Scale with batch size: lr * sqrt(batch_size / 256)

### Batch Size

- Effective batch size = batch_size * grad_accum * num_gpus
- Target 256-512 for most tasks
- Larger batches need more warmup

### Warmup

- 3-5% of total steps for full fine-tuning
- 10-20% for LoRA
- Linear warmup recommended

### Weight Decay

- 0.01 for full fine-tuning
- 0.0 for LoRA (often not needed)

## Monitoring

### Key Metrics

- **train/loss**: Training loss (should decrease)
- **eval/loss**: Validation loss (should decrease, then plateau)
- **eval/perplexity**: Perplexity on validation set
- **learning_rate**: Should follow schedule
- **grad_norm**: Should be stable (~1.0)

### Troubleshooting

| Issue | Solution |
|-------|----------|
| Loss not decreasing | Increase LR, check data |
| Loss NaN | Reduce LR, check grad clipping |
| Overfitting | Increase dropout, reduce epochs |
| OOM | Reduce batch size, use gradient accumulation |
| Slow training | Enable BF16, use flash attention |

## Checkpointing

Checkpoints saved to `outputs/checkpoint-{step}/`:
- Model weights
- Optimizer state
- Scheduler state
- RNG states
- Trainer state

Best model saved to `outputs/best/` based on `metric_for_best_model`.

## Advanced Options

### Custom Callbacks

```python
from transformers import TrainerCallback

class MyCallback(TrainerCallback):
    def on_log(self, args, state, control, **kwargs):
        print(f"Step {state.global_step}: {kwargs['logs']}")

trainer = create_trainer(..., callbacks=[MyCallback()])
```

### Early Stopping

```yaml
trainer:
  load_best_model_at_end: true
  metric_for_best_model: "eval_loss"
  greater_is_better: false
```

### Gradient Clipping

```yaml
trainer:
  optimizer:
    max_grad_norm: 1.0
```

## Example: Training a 7B Model

```bash
# 1. Initialize
llm-forge init ./my-7b --model-type llama --size 7b
cd my-7b

# 2. Configure for QLoRA
# Edit config.yaml to enable quantization and LoRA

# 3. Prepare data
python ../scripts/prepare_data.py download tatsu-lab/alpaca ./data

# 4. Train (on 2x A100 80GB)
torchrun --nproc_per_node=2 -m llm_forge.cli.main train --config config.yaml

# 5. Merge and save
llm-forge merge --config config.yaml --checkpoint outputs/best --output ./merged-7b
```