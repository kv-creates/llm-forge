import pytest
import torch

from llm_forge.core.model import LLMForgeConfig, LLMForgeForCausalLM, LLMForgeModel, ModelArchitecture


@pytest.fixture
def small_config():
    arch = ModelArchitecture(
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=512,
        vocab_size=1000,
        max_position_embeddings=512,
    )
    return LLMForgeConfig(architecture=arch)


def test_model_creation(small_config):
    model = LLMForgeModel(small_config)
    assert model.config.hidden_size == 256
    assert len(model.layers) == 2


def test_model_forward(small_config):
    model = LLMForgeModel(small_config)
    input_ids = torch.randint(0, 1000, (2, 128))
    outputs = model(input_ids=input_ids)
    assert outputs.last_hidden_state.shape == (2, 128, 256)


def test_model_with_past_key_values(small_config):
    model = LLMForgeModel(small_config)
    input_ids = torch.randint(0, 1000, (2, 128))

    outputs1 = model(input_ids=input_ids[:, :64], use_cache=True)
    past_key_values = outputs1.past_key_values

    outputs2 = model(input_ids=input_ids[:, 64:], past_key_values=past_key_values, use_cache=True)
    assert outputs2.last_hidden_state.shape == (2, 64, 256)


def test_causal_lm_creation(small_config):
    model = LLMForgeForCausalLM(small_config)
    assert hasattr(model, "lm_head")


def test_causal_lm_forward(small_config):
    model = LLMForgeForCausalLM(small_config)
    input_ids = torch.randint(0, 1000, (2, 128))
    labels = input_ids.clone()

    outputs = model(input_ids=input_ids, labels=labels)
    assert outputs.loss is not None
    assert outputs.logits.shape == (2, 128, 1000)


def test_causal_lm_generation(small_config):
    model = LLMForgeForCausalLM(small_config)
    input_ids = torch.randint(0, 1000, (1, 10))

    generated = model.generate(input_ids, max_new_tokens=20, do_sample=False)
    assert generated.shape[1] == 30


def test_gradient_checkpointing(small_config):
    small_config.gradient_checkpointing = True
    model = LLMForgeModel(small_config)
    model.gradient_checkpointing = True
    model.train()

    input_ids = torch.randint(0, 1000, (1, 128))
    outputs = model(input_ids=input_ids)
    assert outputs.last_hidden_state.shape == (1, 128, 256)


def test_parameter_count(small_config):
    model = LLMForgeForCausalLM(small_config)
    total_params = sum(p.numel() for p in model.parameters())
    assert total_params > 0