# Core API Reference

## Config

::: llm_forge.core.config.Config
    options:
      show_source: true
      members:
        - from_yaml
        - to_yaml
        - merge_from_dict

::: llm_forge.core.config.ModelConfig
    options:
      show_source: true

::: llm_forge.core.config.TrainerConfig
    options:
      show_source: true

::: llm_forge.core.config.DataConfig
    options:
      show_source: true

::: llm_forge.core.config.EvaluationConfig
    options:
      show_source: true

## Model

::: llm_forge.core.model.LLMForgeConfig
    options:
      show_source: true

::: llm_forge.core.model.LLMForgeModel
    options:
      show_source: true

::: llm_forge.core.model.LLMForgeForCausalLM
    options:
      show_source: true

## Data

::: llm_forge.core.data.DataProcessor
    options:
      show_source: true

::: llm_forge.core.data.DataCollatorForLanguageModeling
    options:
      show_source: true

::: llm_forge.core.data.create_dataloaders
    options:
      show_source: true

## Training

::: llm_forge.core.trainer.LLMTrainer
    options:
      show_source: true

::: llm_forge.core.trainer.create_trainer
    options:
      show_source: true