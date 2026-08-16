# LoRA and QLoRA Guide

## What is LoRA?

Low-Rank Adaptation (LoRA) freezes the base model and trains only low-rank adapter matrices:

```
W = W_0 + B * A
```

Where:
- W_0: Frozen base weights
- A: (d, r) matrix
- B: (r, d) matrix
- r: Rank (typically 8-64)

## When to Use LoRA

- Fine-tuning large models (>7B parameters)
- Limited GPU memory
- Multiple task adaptation
- Quick experimentation

## Configuration

```yaml
model:
  lora:
    r: 16                    # Rank (8-64)
    alpha: 32                # Scaling factor (usually 2*r)
    dropout: 0.05            # Dropout on adapter
    target_modules:          # Which modules to adapt
      - "q_proj"
      - "k_proj"
      - "v_proj"
      - "o_proj"
      - "gate_proj"
      - "up_proj"
      - "down_proj"
    bias: "none"             # Bias type
    task_type: "CAUSAL_LM"
```

## Target Modules

### Llama/Mistral
```yaml
target_modules:
  - "q_proj"
  - "k_proj"
  - "v_proj"
  - "o_proj"
  - "gate_proj"
  - "up_proj"
  - "down_proj"
```

### GPT-style
```yaml
target_modules:
  - "c_attn"
  - "c_proj"
  - "c_fc"
```

## Rank Selection

| Model Size | Recommended r | Alpha |
|------------|---------------|-------|
| 1-3B       | 8-16          | 16-32 |
| 7-13B      | 16-32         | 32-64 |
| 30-70B     | 32-64         | 64-128 |

Higher rank = more capacity but more parameters.

## QLoRA

Combines 4-bit quantization with LoRA:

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

### QLoRA Benefits

- Train 7B model on 8GB GPU
- Train 13B model on 16GB GPU
- Train 70B model on 48GB GPU (with gradient checkpointing)

## Memory Comparison

| Method | 7B Model | 13B Model | 70B Model |
|--------|----------|-----------|-----------|
| Full FT | 56 GB | 104 GB | 560 GB |
| LoRA (r=16) | 14 GB | 26 GB | 140 GB |
| QLoRA (r=64) | 6 GB | 10 GB | 48 GB |

## Training Tips

### Learning Rate

- LoRA typically needs higher LR: 1e-3 to 5e-4
- Full fine-tuning: 2e-4 to 5e-5

### Alpha vs Rank

- Alpha controls adapter scaling
- Typically alpha = 2 * r
- Can be tuned independently

### Dropout

- 0.05-0.1 for regularization
- 0.0 for maximum capacity

### Modules to Save

```yaml
modules_to_save:
  - "embed_tokens"
  - "lm_head"
```

Save embedding and output layers for vocabulary changes.

## Merging LoRA

After training, merge adapters into base model:

```bash
llm-forge merge --config config.yaml --checkpoint outputs/checkpoint-5000 --output ./merged-model
```

Or programmatically:

```python
from peft import PeftModel

model = PeftModel.from_pretrained(base_model, "outputs/checkpoint-5000")
model = model.merge_and_unload()
model.save_pretrained("./merged-model")
```

## Multiple Adapters

Load and switch between adapters:

```python
model = PeftModel.from_pretrained(base_model, "adapter1")
model.load_adapter("adapter2", adapter_name="task2")
model.set_adapter("task2")
```

## LoRA vs Full Fine-tuning

| Aspect | LoRA | Full FT |
|--------|------|---------|
| Memory | Low | High |
| Speed | Faster | Slower |
| Quality | Slightly lower | Best |
| Flexibility | Task-specific | General |
| Deployment | Merge or serve separately | Single model |

## Common Issues

### LoRA Not Training

- Check `target_modules` match model architecture
- Verify `requires_grad=True` on adapter parameters
- Ensure optimizer only includes adapter params

### Poor Quality

- Increase rank
- Increase alpha
- Add more target modules
- Try full fine-tuning

### Memory Still High

- Enable gradient checkpointing
- Reduce batch size
- Use QLoRA
- Offload to CPU with DeepSpeed