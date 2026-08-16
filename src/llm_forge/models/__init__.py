from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Union

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)
from peft import LoraConfig, PeftModel, TaskType, get_peft_model

from llm_forge.core.config import ModelConfig, LoRAConfig, QuantizationConfig
from llm_forge.core.model import LLMForgeConfig, LLMForgeForCausalLM
from llm_forge.utils import get_logger

logger = get_logger(__name__)


def create_model_config(model_config: ModelConfig) -> LLMForgeConfig:
    return LLMForgeConfig(architecture=model_config.architecture)


def load_tokenizer(model_config: ModelConfig) -> PreTrainedTokenizerBase:
    tokenizer_path = model_config.tokenizer_name_or_path or model_config.pretrained_model_name_or_path
    if not tokenizer_path:
        raise ValueError("Either tokenizer_name_or_path or pretrained_model_name_or_path must be provided")

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path,
        trust_remote_code=model_config.trust_remote_code,
        padding_side="left",
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    return tokenizer


def create_quantization_config(quant_config: Optional[QuantizationConfig]) -> Optional[BitsAndBytesConfig]:
    if quant_config is None:
        return None

    if quant_config.load_in_4bit:
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=quant_config.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=getattr(torch, quant_config.bnb_4bit_compute_dtype),
            bnb_4bit_use_double_quant=quant_config.bnb_4bit_use_double_quant,
        )
    elif quant_config.load_in_8bit:
        return BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_threshold=quant_config.llm_int8_threshold,
            llm_int8_has_fp16_weight=quant_config.llm_int8_has_fp16_weight,
        )
    return None


def apply_lora(model: PreTrainedModel, lora_config: LoRAConfig) -> PeftModel:
    peft_config = LoraConfig(
        r=lora_config.r,
        lora_alpha=lora_config.alpha,
        lora_dropout=lora_config.dropout,
        target_modules=lora_config.target_modules,
        bias=lora_config.bias,
        task_type=TaskType.CAUSAL_LM,
        modules_to_save=lora_config.modules_to_save,
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    return model


def load_base_model(model_config: ModelConfig) -> PreTrainedModel:
    quantization_config = create_quantization_config(model_config.quantization)

    if model_config.pretrained_model_name_or_path:
        model = AutoModelForCausalLM.from_pretrained(
            model_config.pretrained_model_name_or_path,
            config=AutoConfig.from_pretrained(
                model_config.pretrained_model_name_or_path,
                trust_remote_code=model_config.trust_remote_code,
            ),
            quantization_config=quantization_config,
            torch_dtype=getattr(torch, model_config.torch_dtype),
            trust_remote_code=model_config.trust_remote_code,
            low_cpu_mem_usage=model_config.low_cpu_mem_usage,
            use_flash_attention_2=model_config.use_flash_attention,
        )
    else:
        llm_forge_config = create_model_config(model_config)
        model = LLMForgeForCausalLM(llm_forge_config)
        model = model.to(dtype=getattr(torch, model_config.torch_dtype))

    if model_config.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    if model_config.lora:
        model = apply_lora(model, model_config.lora)

    return model


def load_model_and_tokenizer(
    model_config: ModelConfig,
    checkpoint_path: Optional[Union[str, Path]] = None,
) -> Tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    tokenizer = load_tokenizer(model_config)
    model = load_base_model(model_config)

    if checkpoint_path:
        checkpoint_path = Path(checkpoint_path)
        if (checkpoint_path / "adapter_config.json").exists():
            logger.info(f"Loading LoRA adapters from {checkpoint_path}")
            model = PeftModel.from_pretrained(model, checkpoint_path)
        else:
            logger.info(f"Loading model weights from {checkpoint_path}")
            model.load_state_dict(torch.load(checkpoint_path / "pytorch_model.bin", map_location="cpu"), strict=False)

    model.resize_token_embeddings(len(tokenizer))
    return model, tokenizer


def save_model(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info(f"Model saved to {output_dir}")