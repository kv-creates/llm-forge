from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ModelArchitecture(BaseModel):
    model_type: str = Field(default="llama", description="Model architecture type")
    hidden_size: int = Field(default=4096, ge=128, description="Hidden layer size")
    num_hidden_layers: int = Field(default=32, ge=1, description="Number of transformer layers")
    num_attention_heads: int = Field(default=32, ge=1, description="Number of attention heads")
    num_key_value_heads: Optional[int] = Field(default=None, description="Number of KV heads for GQA")
    intermediate_size: int = Field(default=11008, ge=128, description="FFN intermediate size")
    vocab_size: int = Field(default=32000, ge=1000, description="Vocabulary size")
    max_position_embeddings: int = Field(default=4096, ge=512, description="Maximum sequence length")
    rms_norm_eps: float = Field(default=1e-6, gt=0, description="RMSNorm epsilon")
    rope_theta: float = Field(default=10000.0, gt=0, description="RoPE base frequency")
    rope_scaling: Optional[Dict[str, Any]] = Field(default=None, description="RoPE scaling config")
    attention_dropout: float = Field(default=0.0, ge=0, le=1, description="Attention dropout")
    hidden_dropout: float = Field(default=0.0, ge=0, le=1, description="Hidden dropout")
    initializer_range: float = Field(default=0.02, gt=0, description="Weight initialization range")
    tie_word_embeddings: bool = Field(default=True, description="Tie input/output embeddings")
    use_cache: bool = Field(default=True, description="Use KV cache for generation")
    pad_token_id: Optional[int] = Field(default=None, description="Padding token ID")
    bos_token_id: int = Field(default=1, description="Beginning of sequence token ID")
    eos_token_id: int = Field(default=2, description="End of sequence token ID")
    pretraining_tp: int = Field(default=1, ge=1, description="Tensor parallel degree for pretraining")


class QuantizationConfig(BaseModel):
    load_in_8bit: bool = Field(default=False, description="Load model in 8-bit")
    load_in_4bit: bool = Field(default=False, description="Load model in 4-bit")
    bnb_4bit_quant_type: str = Field(default="nf4", description="4-bit quantization type")
    bnb_4bit_compute_dtype: str = Field(default="float16", description="Compute dtype for 4-bit")
    bnb_4bit_use_double_quant: bool = Field(default=True, description="Use double quantization")
    llm_int8_threshold: float = Field(default=6.0, description="Int8 threshold")
    llm_int8_has_fp16_weight: bool = Field(default=False, description="FP16 weight for int8")


class LoRAConfig(BaseModel):
    r: int = Field(default=16, ge=1, description="LoRA rank")
    alpha: int = Field(default=32, ge=1, description="LoRA alpha")
    dropout: float = Field(default=0.05, ge=0, le=1, description="LoRA dropout")
    target_modules: List[str] = Field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        description="Target modules for LoRA"
    )
    bias: str = Field(default="none", description="Bias type")
    task_type: str = Field(default="CAUSAL_LM", description="Task type")
    modules_to_save: Optional[List[str]] = Field(default=None, description="Additional modules to save")


class ModelConfig(BaseModel):
    architecture: ModelArchitecture = Field(default_factory=ModelArchitecture)
    quantization: Optional[QuantizationConfig] = Field(default=None)
    lora: Optional[LoRAConfig] = Field(default=None)
    pretrained_model_name_or_path: Optional[str] = Field(default=None, description="Pretrained model path")
    tokenizer_name_or_path: Optional[str] = Field(default=None, description="Tokenizer path")
    torch_dtype: str = Field(default="float16", description="Torch dtype")
    trust_remote_code: bool = Field(default=False, description="Trust remote code")
    use_flash_attention: bool = Field(default=True, description="Use flash attention")
    gradient_checkpointing: bool = Field(default=True, description="Enable gradient checkpointing")
    low_cpu_mem_usage: bool = Field(default=True, description="Low CPU memory usage")


class OptimizerConfig(BaseModel):
    name: str = Field(default="adamw_torch", description="Optimizer name")
    learning_rate: float = Field(default=2e-4, gt=0, description="Learning rate")
    weight_decay: float = Field(default=0.01, ge=0, description="Weight decay")
    beta1: float = Field(default=0.9, ge=0, le=1, description="Beta1")
    beta2: float = Field(default=0.999, ge=0, le=1, description="Beta2")
    eps: float = Field(default=1e-8, gt=0, description="Epsilon")
    max_grad_norm: float = Field(default=1.0, gt=0, description="Max gradient norm")
    lr_scheduler_type: str = Field(default="cosine", description="LR scheduler type")
    warmup_ratio: float = Field(default=0.03, ge=0, le=1, description="Warmup ratio")
    warmup_steps: int = Field(default=0, ge=0, description="Warmup steps")
    num_cycles: float = Field(default=0.5, gt=0, description="Number of cycles for cosine")


class TrainerConfig(BaseModel):
    output_dir: str = Field(default="./outputs", description="Output directory")
    num_train_epochs: int = Field(default=3, ge=1, description="Number of training epochs")
    max_steps: int = Field(default=-1, ge=-1, description="Max training steps (-1 for no limit)")
    per_device_train_batch_size: int = Field(default=4, ge=1, description="Train batch size per device")
    per_device_eval_batch_size: int = Field(default=4, ge=1, description="Eval batch size per device")
    gradient_accumulation_steps: int = Field(default=4, ge=1, description="Gradient accumulation steps")
    eval_strategy: str = Field(default="steps", description="Evaluation strategy")
    eval_steps: int = Field(default=500, ge=1, description="Evaluation steps")
    save_strategy: str = Field(default="steps", description="Save strategy")
    save_steps: int = Field(default=500, ge=1, description="Save steps")
    save_total_limit: int = Field(default=3, ge=1, description="Max checkpoints to keep")
    logging_steps: int = Field(default=10, ge=1, description="Logging steps")
    logging_dir: Optional[str] = Field(default=None, description="Logging directory")
    report_to: List[str] = Field(default_factory=lambda: ["tensorboard", "wandb"], description="Reporting integrations")
    run_name: Optional[str] = Field(default=None, description="Run name")
    seed: int = Field(default=42, ge=0, description="Random seed")
    data_seed: Optional[int] = Field(default=None, description="Data seed")
    fp16: bool = Field(default=False, description="Use FP16")
    bf16: bool = Field(default=True, description="Use BF16")
    tf32: bool = Field(default=True, description="Enable TF32")
    dataloader_num_workers: int = Field(default=4, ge=0, description="Dataloader workers")
    dataloader_pin_memory: bool = Field(default=True, description="Pin memory")
    remove_unused_columns: bool = Field(default=False, description="Remove unused columns")
    label_names: Optional[List[str]] = Field(default=None, description="Label names")
    load_best_model_at_end: bool = Field(default=True, description="Load best model at end")
    metric_for_best_model: str = Field(default="eval_loss", description="Metric for best model")
    greater_is_better: bool = Field(default=False, description="Greater is better for metric")
    ignore_data_skip: bool = Field(default=False, description="Ignore data skip")
    fsdp: Optional[str] = Field(default=None, description="FSDP config")
    fsdp_config: Optional[Dict[str, Any]] = Field(default=None, description="FSDP config dict")
    deepspeed: Optional[str] = Field(default=None, description="DeepSpeed config path")
    accelerator_config: Optional[Dict[str, Any]] = Field(default=None, description="Accelerator config")
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)


class DataConfig(BaseModel):
    train_file: Optional[str] = Field(default=None, description="Training data file")
    validation_file: Optional[str] = Field(default=None, description="Validation data file")
    test_file: Optional[str] = Field(default=None, description="Test data file")
    dataset_name: Optional[str] = Field(default=None, description="HuggingFace dataset name")
    dataset_config_name: Optional[str] = Field(default=None, description="Dataset config name")
    text_column: str = Field(default="text", description="Text column name")
    max_seq_length: int = Field(default=4096, ge=128, description="Maximum sequence length")
    preprocessing_num_workers: int = Field(default=4, ge=1, description="Preprocessing workers")
    overwrite_cache: bool = Field(default=False, description="Overwrite cache")
    validation_split_percentage: int = Field(default=5, ge=0, le=100, description="Validation split %")
    streaming: bool = Field(default=False, description="Stream dataset")
    shuffle_buffer_size: int = Field(default=10000, ge=1, description="Shuffle buffer size")
    pack_sequences: bool = Field(default=True, description="Pack sequences")
    add_eos_token: bool = Field(default=True, description="Add EOS token")
    chat_template: Optional[str] = Field(default=None, description="Chat template")


class GenerationConfig(BaseModel):
    max_new_tokens: int = Field(default=512, ge=1, description="Max new tokens")
    temperature: float = Field(default=0.7, ge=0, description="Sampling temperature")
    top_p: float = Field(default=0.9, ge=0, le=1, description="Top-p sampling")
    top_k: int = Field(default=50, ge=1, description="Top-k sampling")
    repetition_penalty: float = Field(default=1.1, ge=1, description="Repetition penalty")
    do_sample: bool = Field(default=True, description="Use sampling")
    num_beams: int = Field(default=1, ge=1, description="Number of beams")
    early_stopping: bool = Field(default=False, description="Early stopping")
    no_repeat_ngram_size: int = Field(default=0, ge=0, description="No repeat n-gram size")
    pad_token_id: Optional[int] = Field(default=None, description="Pad token ID")
    eos_token_id: Optional[int] = Field(default=None, description="EOS token ID")


class EvaluationConfig(BaseModel):
    metrics: List[str] = Field(default_factory=lambda: ["perplexity", "accuracy"], description="Evaluation metrics")
    eval_batch_size: int = Field(default=8, ge=1, description="Eval batch size")
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    benchmark_datasets: List[str] = Field(default_factory=list, description="Benchmark datasets")
    few_shot_samples: int = Field(default=0, ge=0, description="Few-shot samples")


class WandbConfig(BaseModel):
    enabled: bool = Field(default=True, description="Enable wandb")
    project: str = Field(default="llm-forge", description="Wandb project")
    entity: Optional[str] = Field(default=None, description="Wandb entity")
    tags: List[str] = Field(default_factory=list, description="Wandb tags")
    notes: Optional[str] = Field(default=None, description="Wandb notes")
    watch: str = Field(default="gradients", description="Watch gradients/parameters")
    log_model: bool = Field(default=False, description="Log model artifact")


class Config(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="allow",
    )

    model: ModelConfig = Field(default_factory=ModelConfig)
    trainer: TrainerConfig = Field(default_factory=TrainerConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    wandb: WandbConfig = Field(default_factory=WandbConfig)

    experiment_name: str = Field(default="llm-forge-experiment", description="Experiment name")
    resume_from_checkpoint: Optional[str] = Field(default=None, description="Resume checkpoint")
    mixed_precision: str = Field(default="bf16", description="Mixed precision mode")
    compile_model: bool = Field(default=False, description="Compile model with torch.compile")

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> Config:
        cfg = OmegaConf.load(path)
        return cls(**OmegaConf.to_container(cfg, resolve=True))

    def to_yaml(self, path: Union[str, Path]) -> None:
        OmegaConf.save(config=OmegaConf.create(self.model_dump()), f=path)

    def merge_from_dict(self, updates: Dict[str, Any]) -> Config:
        current = self.model_dump()
        merged = OmegaConf.merge(OmegaConf.create(current), OmegaConf.create(updates))
        return Config(**OmegaConf.to_container(merged, resolve=True))