#!/usr/bin/env python
"""Script to prepare training data for LLM Forge."""

import argparse
import json
import os
from pathlib import Path
from typing import List

from datasets import load_dataset


def convert_alpaca_to_jsonl(input_path: str, output_path: str):
    """Convert Alpaca format to JSONL text format."""
    dataset = load_dataset("json", data_files=input_path, split="train")

    with open(output_path, "w") as f:
        for item in dataset:
            if "instruction" in item and "output" in item:
                text = f"### Instruction:\n{item['instruction']}\n\n### Response:\n{item['output']}"
                if item.get("input"):
                    text = f"### Instruction:\n{item['instruction']}\n\n### Input:\n{item['input']}\n\n### Response:\n{item['output']}"
            elif "text" in item:
                text = item["text"]
            else:
                continue

            f.write(json.dumps({"text": text}) + "\n")

    print(f"Converted {len(dataset)} examples to {output_path}")


def convert_chat_to_jsonl(input_path: str, output_path: str):
    """Convert chat format to JSONL text format."""
    dataset = load_dataset("json", data_files=input_path, split="train")

    with open(output_path, "w") as f:
        for item in dataset:
            if "messages" in item:
                text = ""
                for msg in item["messages"]:
                    role = msg["role"]
                    content = msg["content"]
                    if role == "system":
                        text += f"<|system|>\n{content}\n"
                    elif role == "user":
                        text += f"<|user|>\n{content}\n"
                    elif role == "assistant":
                        text += f"<|assistant|>\n{content}\n"
                f.write(json.dumps({"text": text}) + "\n")

    print(f"Converted {len(dataset)} examples to {output_path}")


def split_dataset(input_path: str, output_dir: str, train_ratio: float = 0.9, val_ratio: float = 0.1):
    """Split dataset into train/validation."""
    import random

    lines = []
    with open(input_path) as f:
        lines = [line.strip() for line in f if line.strip()]

    random.shuffle(lines)
    train_size = int(len(lines) * train_ratio)

    train_lines = lines[:train_size]
    val_lines = lines[train_size:]

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "train.jsonl"), "w") as f:
        f.write("\n".join(train_lines) + "\n")
    with open(os.path.join(output_dir, "validation.jsonl"), "w") as f:
        f.write("\n".join(val_lines) + "\n")

    print(f"Split {len(lines)} examples: {len(train_lines)} train, {len(val_lines)} validation")


def download_hf_dataset(dataset_name: str, output_dir: str, text_column: str = "text", split: str = "train"):
    """Download and save HuggingFace dataset."""
    dataset = load_dataset(dataset_name, split=split)

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{dataset_name.replace('/', '_')}.jsonl")

    with open(output_path, "w") as f:
        for item in dataset:
            if text_column in item:
                f.write(json.dumps({"text": item[text_column]}) + "\n")

    print(f"Saved {len(dataset)} examples to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Prepare data for LLM Forge")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Alpaca conversion
    alpaca_parser = subparsers.add_parser("alpaca", help="Convert Alpaca format to JSONL")
    alpaca_parser.add_argument("input", help="Input Alpaca JSON file")
    alpaca_parser.add_argument("output", help="Output JSONL file")

    # Chat conversion
    chat_parser = subparsers.add_parser("chat", help="Convert chat format to JSONL")
    chat_parser.add_argument("input", help="Input chat JSON file")
    chat_parser.add_argument("output", help="Output JSONL file")

    # Split dataset
    split_parser = subparsers.add_parser("split", help="Split dataset into train/val")
    split_parser.add_argument("input", help="Input JSONL file")
    split_parser.add_argument("output_dir", help="Output directory")
    split_parser.add_argument("--train-ratio", type=float, default=0.9, help="Training ratio")
    split_parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation ratio")

    # Download HF dataset
    hf_parser = subparsers.add_parser("download", help="Download HuggingFace dataset")
    hf_parser.add_argument("dataset_name", help="Dataset name (e.g., tatsu-lab/alpaca)")
    hf_parser.add_argument("output_dir", help="Output directory")
    hf_parser.add_argument("--text-column", default="text", help="Text column name")
    hf_parser.add_argument("--split", default="train", help="Dataset split")

    args = parser.parse_args()

    if args.command == "alpaca":
        convert_alpaca_to_jsonl(args.input, args.output)
    elif args.command == "chat":
        convert_chat_to_jsonl(args.input, args.output)
    elif args.command == "split":
        split_dataset(args.input, args.output_dir, args.train_ratio, args.val_ratio)
    elif args.command == "download":
        download_hf_dataset(args.dataset_name, args.output_dir, args.text_column, args.split)


if __name__ == "__main__":
    main()