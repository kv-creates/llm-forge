import tempfile
from pathlib import Path

import pytest

from llm_forge.core.config import Config, ModelArchitecture, ModelConfig, TrainerConfig


def test_model_architecture_defaults():
    arch = ModelArchitecture()
    assert arch.model_type == "llama"
    assert arch.hidden_size == 4096
    assert arch.num_hidden_layers == 32
    assert arch.num_attention_heads == 32


def test_model_architecture_custom():
    arch = ModelArchitecture(
        hidden_size=2048,
        num_hidden_layers=16,
        num_attention_heads=16,
    )
    assert arch.hidden_size == 2048
    assert arch.num_hidden_layers == 16
    assert arch.num_attention_heads == 16


def test_trainer_config_defaults():
    trainer = TrainerConfig()
    assert trainer.num_train_epochs == 3
    assert trainer.per_device_train_batch_size == 4
    assert trainer.gradient_accumulation_steps == 4
    assert trainer.optimizer.learning_rate == 2e-4


def test_config_creation():
    config = Config()
    assert config.model.architecture.hidden_size == 4096
    assert config.trainer.num_train_epochs == 3
    assert config.data.max_seq_length == 4096


def test_config_yaml_roundtrip():
    config = Config()
    config.model.architecture.hidden_size = 2048
    config.trainer.num_train_epochs = 1

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "config.yaml"
        config.to_yaml(path)

        loaded = Config.from_yaml(path)
        assert loaded.model.architecture.hidden_size == 2048
        assert loaded.trainer.num_train_epochs == 1


def test_config_merge():
    config = Config()
    updates = {
        "model": {"architecture": {"hidden_size": 1024}},
        "trainer": {"num_train_epochs": 5},
    }

    merged = config.merge_from_dict(updates)
    assert merged.model.architecture.hidden_size == 1024
    assert merged.trainer.num_train_epochs == 5
    assert merged.model.architecture.num_hidden_layers == 32


def test_config_validation():
    with pytest.raises(ValueError):
        ModelArchitecture(hidden_size=0)

    with pytest.raises(ValueError):
        ModelArchitecture(num_hidden_layers=0)

    with pytest.raises(ValueError):
        TrainerConfig(per_device_train_batch_size=0)