import tempfile
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer

from llm_forge import Config
from llm_forge.core.data import create_dataloaders
from llm_forge.core.trainer import create_trainer
from llm_forge.models import load_model_and_tokenizer


@pytest.mark.slow
@pytest.mark.gpu
def test_full_training_loop():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # Create minimal config
        config = Config()
        config.model.architecture.hidden_size = 128
        config.model.architecture.num_hidden_layers = 2
        config.model.architecture.num_attention_heads = 4
        config.model.architecture.num_key_value_heads = 2
        config.model.architecture.intermediate_size = 256
        config.model.architecture.vocab_size = 1000
        config.model.architecture.max_position_embeddings = 256
        config.model.pretrained_model_name_or_path = None
        config.model.tokenizer_name_or_path = None

        config.trainer.num_train_epochs = 1
        config.trainer.max_steps = 5
        config.trainer.per_device_train_batch_size = 1
        config.trainer.per_device_eval_batch_size = 1
        config.trainer.gradient_accumulation_steps = 1
        config.trainer.eval_steps = 2
        config.trainer.save_steps = 2
        config.trainer.logging_steps = 1
        config.trainer.output_dir = str(tmpdir / "outputs")
        config.trainer.report_to = []
        config.trainer.fp16 = False
        config.trainer.bf16 = False
        config.mixed_precision = "no"

        config.data.train_file = str(Path(__file__).parent.parent / "fixtures" / "sample_data.jsonl")
        config.data.validation_file = str(Path(__file__).parent.parent / "fixtures" / "sample_data.jsonl")
        config.data.max_seq_length = 64
        config.data.preprocessing_num_workers = 0
        config.data.pack_sequences = False

        config.wandb.enabled = False

        # Create tokenizer
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        tokenizer.pad_token = tokenizer.eos_token

        # Save tokenizer for data processing
        tokenizer.save_pretrained(tmpdir / "tokenizer")
        config.model.tokenizer_name_or_path = str(tmpdir / "tokenizer")

        # Load model and tokenizer
        model, tokenizer = load_model_and_tokenizer(config.model)

        # Create dataloaders
        train_dataloader, eval_dataloader = create_dataloaders(config.data, tokenizer, config.trainer)

        # Create trainer
        trainer = create_trainer(model, tokenizer, config, train_dataloader, eval_dataloader)

        # Train
        metrics = trainer.train()

        # Check results
        assert "loss" in metrics or "perplexity" in metrics
        assert trainer.global_step == 5

        # Check checkpoints exist
        assert (tmpdir / "outputs" / "checkpoint-2").exists()
        assert (tmpdir / "outputs" / "checkpoint-4").exists()


@pytest.mark.slow
def test_model_save_load():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        config = Config()
        config.model.architecture.hidden_size = 128
        config.model.architecture.num_hidden_layers = 2
        config.model.architecture.num_attention_heads = 4
        config.model.architecture.vocab_size = 1000
        config.model.architecture.max_position_embeddings = 256
        config.model.pretrained_model_name_or_path = None
        config.model.tokenizer_name_or_path = None

        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.save_pretrained(tmpdir / "tokenizer")
        config.model.tokenizer_name_or_path = str(tmpdir / "tokenizer")

        model, tokenizer = load_model_and_tokenizer(config.model)

        # Save
        save_path = tmpdir / "model"
        save_path.mkdir()
        model.save_pretrained(save_path)
        tokenizer.save_pretrained(save_path)

        # Load
        model2, tokenizer2 = load_model_and_tokenizer(config.model, save_path)

        # Compare
        for p1, p2 in zip(model.parameters(), model2.parameters()):
            assert torch.allclose(p1, p2)


@pytest.mark.slow
def test_generation():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        config = Config()
        config.model.architecture.hidden_size = 128
        config.model.architecture.num_hidden_layers = 2
        config.model.architecture.num_attention_heads = 4
        config.model.architecture.vocab_size = 1000
        config.model.architecture.max_position_embeddings = 256
        config.model.pretrained_model_name_or_path = None
        config.model.tokenizer_name_or_path = None

        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.save_pretrained(tmpdir / "tokenizer")
        config.model.tokenizer_name_or_path = str(tmpdir / "tokenizer")

        model, tokenizer = load_model_and_tokenizer(config.model)

        prompt = "Hello world"
        inputs = tokenizer(prompt, return_tensors="pt")

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=10,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

        generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
        assert generated.startswith(prompt)
        assert len(generated) > len(prompt)