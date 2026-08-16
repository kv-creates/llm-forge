#!/usr/bin/env python
"""Script to convert models to different formats."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def convert_hf_to_llmforge(model_path: str, output_path: str, dtype: str = "float16"):
    """Convert HuggingFace model to LLM Forge format."""
    print(f"Loading model from {model_path}")

    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        config=config,
        torch_dtype=getattr(torch, dtype),
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    print(f"Model loaded: {config.model_type}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)

    # Save LLM Forge compatible config
    forge_config = {
        "model_type": config.model_type,
        "hidden_size": config.hidden_size,
        "num_hidden_layers": config.num_hidden_layers,
        "num_attention_heads": config.num_attention_heads,
        "num_key_value_heads": getattr(config, "num_key_value_heads", config.num_attention_heads),
        "intermediate_size": config.intermediate_size,
        "vocab_size": config.vocab_size,
        "max_position_embeddings": config.max_position_embeddings,
        "rms_norm_eps": getattr(config, "rms_norm_eps", 1e-6),
        "rope_theta": getattr(config, "rope_theta", 10000.0),
    }

    with open(output_path / "forge_config.json", "w") as f:
        json.dump(forge_config, f, indent=2)

    print(f"Model saved to {output_path}")


def merge_lora(base_model_path: str, lora_path: str, output_path: str, dtype: str = "float16"):
    """Merge LoRA adapters into base model."""
    try:
        from peft import PeftModel
    except ImportError:
        print("PEFT not installed. Install with: pip install peft")
        return

    print(f"Loading base model from {base_model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=getattr(torch, dtype),
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)

    print(f"Loading LoRA from {lora_path}")
    model = PeftModel.from_pretrained(model, lora_path)

    print("Merging LoRA adapters...")
    model = model.merge_and_unload()

    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)
    print(f"Merged model saved to {output_path}")


def convert_to_gguf(model_path: str, output_path: str, quantization: str = "q4_k_m"):
    """Convert model to GGUF format (requires llama.cpp)."""
    print("GGUF conversion requires llama.cpp")
    print("Install: git clone https://github.com/ggerganov/llama.cpp")
    print("Then run: python llama.cpp/convert.py --outtype {quantization} {model_path} {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Convert models for LLM Forge")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # HF to LLM Forge
    hf_parser = subparsers.add_parser("hf-to-forge", help="Convert HF model to LLM Forge format")
    hf_parser.add_argument("model_path", help="Path to HuggingFace model")
    hf_parser.add_argument("output_path", help="Output directory")
    hf_parser.add_argument("--dtype", default="float16", help="Model dtype")

    # Merge LoRA
    merge_parser = subparsers.add_parser("merge-lora", help="Merge LoRA into base model")
    merge_parser.add_argument("base_model", help="Base model path")
    merge_parser.add_argument("lora_path", help="LoRA adapter path")
    merge_parser.add_argument("output_path", help="Output directory")
    merge_parser.add_argument("--dtype", default="float16", help="Model dtype")

    # GGUF
    gguf_parser = subparsers.add_parser("to-gguf", help="Convert to GGUF format")
    gguf_parser.add_argument("model_path", help="Model path")
    gguf_parser.add_argument("output_path", help="Output file")
    gguf_parser.add_argument("--quantization", default="q4_k_m", help="Quantization type")

    args = parser.parse_args()

    if args.command == "hf-to-forge":
        convert_hf_to_llmforge(args.model_path, args.output_path, args.dtype)
    elif args.command == "merge-lora":
        merge_lora(args.base_model, args.lora_path, args.output_path, args.dtype)
    elif args.command == "to-gguf":
        convert_to_gguf(args.model_path, args.output_path, args.quantization)


if __name__ == "__main__":
    main()