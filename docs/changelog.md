# Changelog

All notable changes to LLM Forge will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2024-01-16

### Added
- Initial release of LLM Forge
- Custom Llama-style model architecture implementation
- Configuration system with YAML support
- Training loop with mixed precision (FP16, BF16)
- LoRA and QLoRA support via PEFT
- Quantization support (4-bit, 8-bit via bitsandbytes)
- Data processing pipeline with sequence packing
- Evaluation suite (perplexity, accuracy)
- Text generation with configurable sampling
- Model merging for LoRA adapters
- CLI interface for all operations
- Weights & Biases and TensorBoard integration
- Distributed training support (FSDP, DeepSpeed)
- Comprehensive test suite
- Documentation with MkDocs

### Features
- `llm-forge init` - Initialize new projects
- `llm-forge train` - Train models from scratch or fine-tune
- `llm-forge evaluate` - Evaluate trained models
- `llm-forge generate` - Generate text from models
- `llm-forge merge` - Merge LoRA adapters
- `llm-forge quantize` - Quantize models (placeholder)
- `llm-forge info` - Display model/configuration info

### Architecture
- Modular design with clear separation of concerns
- Type-safe configuration with Pydantic
- Flexible model architecture supporting GQA, RoPE scaling
- Gradient checkpointing for memory efficiency
- Flash Attention 2 support
- Gradient accumulation for large effective batch sizes

### Data
- Support for JSONL, HuggingFace datasets, chat formats
- Sequence packing for efficient training
- Configurable preprocessing with multiprocessing
- Streaming support for large datasets

### Training
- AdamW and 8-bit AdamW optimizers
- Cosine learning rate scheduling with warmup
- Configurable gradient clipping
- Checkpoint rotation and best model saving
- Resume from checkpoint
- Mixed precision training

[0.1.0]: https://github.com/kv-creates/llm-forge/releases/tag/v0.1.0