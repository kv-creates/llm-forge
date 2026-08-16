from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from llm_forge import Config
from llm_forge.utils import setup_logging, get_logger, set_seed, get_device, count_parameters, format_number

app = typer.Typer(
    name="llm-forge",
    help="LLM Forge - A comprehensive framework for building and training custom LLMs",
    add_completion=False,
)
console = Console()
logger = get_logger(__name__)


@app.callback()
def callback(
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to config file"),
    log_level: str = typer.Option("INFO", "--log-level", help="Logging level"),
):
    setup_logging(log_level)
    if config:
        logger.info(f"Loading config from {config}")


@app.command()
def init(
    output_dir: Path = typer.Argument(..., help="Output directory for the new project"),
    model_type: str = typer.Option("llama", "--model-type", "-m", help="Model architecture type"),
    size: str = typer.Option("7b", "--size", "-s", help="Model size (1b, 7b, 13b, 70b)"),
):
    """Initialize a new LLM Forge project with default configuration."""
    output_dir.mkdir(parents=True, exist_ok=True)

    config = Config()
    config.model.architecture.model_type = model_type

    size_configs = {
        "1b": {"hidden_size": 2048, "num_hidden_layers": 16, "num_attention_heads": 16, "intermediate_size": 5504},
        "7b": {"hidden_size": 4096, "num_hidden_layers": 32, "num_attention_heads": 32, "intermediate_size": 11008},
        "13b": {"hidden_size": 5120, "num_hidden_layers": 40, "num_attention_heads": 40, "intermediate_size": 13824},
        "70b": {"hidden_size": 8192, "num_hidden_layers": 80, "num_attention_heads": 64, "intermediate_size": 28672},
    }

    if size in size_configs:
        for key, value in size_configs[size].items():
            setattr(config.model.architecture, key, value)

    config_path = output_dir / "config.yaml"
    config.to_yaml(config_path)
    console.print(f"[green]Created config at {config_path}[/green]")

    readme_path = output_dir / "README.md"
    readme_content = f"""# LLM Forge Project

This project was initialized with `llm-forge init`.

## Configuration

- Model Type: {model_type}
- Size: {size}
- Config: `config.yaml`

## Quick Start

```bash
# Train the model
llm-forge train --config config.yaml

# Evaluate the model
llm-forge evaluate --config config.yaml --checkpoint outputs/best

# Generate text
llm-forge generate --config config.yaml --checkpoint outputs/best --prompt "Hello, world!"
```
"""
    readme_path.write_text(readme_content)
    console.print(f"[green]Created README at {readme_path}[/green]")


@app.command()
def train(
    config: Path = typer.Option(..., "--config", "-c", help="Path to config file"),
    resume: Optional[Path] = typer.Option(None, "--resume", "-r", help="Resume from checkpoint"),
    wandb: bool = typer.Option(True, "--wandb/--no-wandb", help="Enable/disable wandb logging"),
):
    """Train a model using the provided configuration."""
    from llm_forge.core.data import create_dataloaders
    from llm_forge.core.trainer import create_trainer
    from llm_forge.models import load_model_and_tokenizer

    cfg = Config.from_yaml(config)
    if resume:
        cfg.trainer.resume_from_checkpoint = str(resume)
    cfg.wandb.enabled = wandb

    set_seed(cfg.trainer.seed)
    device = get_device()
    logger.info(f"Using device: {device}")

    model, tokenizer = load_model_and_tokenizer(cfg.model)
    params = count_parameters(model)
    logger.info(f"Model parameters: {format_number(params['total'])} total, {format_number(params['trainable'])} trainable")

    train_dataloader, eval_dataloader = create_dataloaders(cfg.data, tokenizer, cfg.trainer)

    trainer = create_trainer(model, tokenizer, cfg, train_dataloader, eval_dataloader)
    metrics = trainer.train()

    console.print("[green]Training completed![/green]")
    table = Table(title="Final Metrics")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="magenta")
    for k, v in metrics.items():
        table.add_row(k, f"{v:.4f}")
    console.print(table)


@app.command()
def evaluate(
    config: Path = typer.Option(..., "--config", "-c", help="Path to config file"),
    checkpoint: Path = typer.Option(..., "--checkpoint", "-ckpt", help="Path to model checkpoint"),
    dataset: Optional[Path] = typer.Option(None, "--dataset", "-d", help="Evaluation dataset"),
):
    """Evaluate a trained model."""
    from llm_forge.core.data import create_dataloaders
    from llm_forge.core.trainer import LLMTrainer
    from llm_forge.models import load_model_and_tokenizer

    cfg = Config.from_yaml(config)
    set_seed(cfg.trainer.seed)

    model, tokenizer = load_model_and_tokenizer(cfg.model, checkpoint)
    params = count_parameters(model)
    logger.info(f"Model parameters: {format_number(params['total'])} total")

    if dataset:
        cfg.data.validation_file = str(dataset)

    _, eval_dataloader = create_dataloaders(cfg.data, tokenizer, cfg.trainer)

    trainer = LLMTrainer(model, tokenizer, cfg, eval_dataloader, eval_dataloader)
    metrics = trainer.evaluate()

    console.print("[green]Evaluation completed![/green]")
    table = Table(title="Evaluation Metrics")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="magenta")
    for k, v in metrics.items():
        table.add_row(k, f"{v:.4f}")
    console.print(table)


@app.command()
def generate(
    config: Path = typer.Option(..., "--config", "-c", help="Path to config file"),
    checkpoint: Path = typer.Option(..., "--checkpoint", "-ckpt", help="Path to model checkpoint"),
    prompt: str = typer.Option(..., "--prompt", "-p", help="Generation prompt"),
    max_tokens: int = typer.Option(512, "--max-tokens", help="Maximum tokens to generate"),
    temperature: float = typer.Option(0.7, "--temperature", help="Sampling temperature"),
    top_p: float = typer.Option(0.9, "--top-p", help="Top-p sampling"),
):
    """Generate text using a trained model."""
    from llm_forge.models import load_model_and_tokenizer
    from llm_forge.core.config import GenerationConfig

    cfg = Config.from_yaml(config)
    model, tokenizer = load_model_and_tokenizer(cfg.model, checkpoint)

    device = get_device()
    model.to(device)
    model.eval()

    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    gen_config = GenerationConfig(
        max_new_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
    )

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=gen_config.max_new_tokens,
            temperature=gen_config.temperature,
            top_p=gen_config.top_p,
            top_k=gen_config.top_k,
            repetition_penalty=gen_config.repetition_penalty,
            do_sample=gen_config.do_sample,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    console.print(f"[cyan]Prompt:[/cyan] {prompt}")
    console.print(f"[green]Generated:[/green] {generated[len(prompt):]}")


@app.command()
def merge(
    config: Path = typer.Option(..., "--config", "-c", help="Path to config file"),
    checkpoint: Path = typer.Option(..., "--checkpoint", "-ckpt", help="Path to LoRA checkpoint"),
    output: Path = typer.Option(..., "--output", "-o", help="Output directory for merged model"),
):
    """Merge LoRA adapters into base model."""
    from llm_forge.models import load_model_and_tokenizer

    cfg = Config.from_yaml(config)
    model, tokenizer = load_model_and_tokenizer(cfg.model, checkpoint)

    if hasattr(model, "merge_and_unload"):
        model = model.merge_and_unload()
        logger.info("LoRA adapters merged successfully")
    else:
        logger.warning("Model does not have LoRA adapters to merge")

    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    console.print(f"[green]Merged model saved to {output}[/green]")


@app.command()
def quantize(
    config: Path = typer.Option(..., "--config", "-c", help="Path to config file"),
    checkpoint: Path = typer.Option(..., "--checkpoint", "-ckpt", help="Path to model checkpoint"),
    output: Path = typer.Option(..., "--output", "-o", help="Output directory for quantized model"),
    method: str = typer.Option("gptq", "--method", help="Quantization method (gptq, awq, bnb)"),
    bits: int = typer.Option(4, "--bits", help="Quantization bits (4 or 8)"),
):
    """Quantize a trained model."""
    console.print(f"[yellow]Quantization with {method} ({bits}-bit) not yet implemented[/yellow]")


@app.command()
def info(
    config: Path = typer.Option(..., "--config", "-c", help="Path to config file"),
):
    """Display model and configuration information."""
    cfg = Config.from_yaml(config)

    console.print("[bold cyan]LLM Forge Configuration[/bold cyan]")
    console.print()

    table = Table(title="Model Architecture")
    table.add_column("Parameter", style="cyan")
    table.add_column("Value", style="magenta")
    arch = cfg.model.architecture
    table.add_row("Model Type", arch.model_type)
    table.add_row("Hidden Size", str(arch.hidden_size))
    table.add_row("Layers", str(arch.num_hidden_layers))
    table.add_row("Attention Heads", str(arch.num_attention_heads))
    table.add_row("KV Heads", str(arch.num_key_value_heads or arch.num_attention_heads))
    table.add_row("Intermediate Size", str(arch.intermediate_size))
    table.add_row("Vocab Size", str(arch.vocab_size))
    table.add_row("Max Seq Length", str(arch.max_position_embeddings))
    console.print(table)

    table = Table(title="Training Config")
    table.add_column("Parameter", style="cyan")
    table.add_column("Value", style="magenta")
    train = cfg.trainer
    table.add_row("Epochs", str(train.num_train_epochs))
    table.add_row("Batch Size", str(train.per_device_train_batch_size))
    table.add_row("Grad Accum Steps", str(train.gradient_accumulation_steps))
    table.add_row("Learning Rate", str(train.optimizer.learning_rate))
    table.add_row("Mixed Precision", cfg.mixed_precision)
    table.add_row("Output Dir", train.output_dir)
    console.print(table)


if __name__ == "__main__":
    app()