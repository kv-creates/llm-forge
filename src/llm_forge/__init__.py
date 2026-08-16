"""
LLM Forge - A comprehensive framework for building and training custom Large Language Models.
"""

__version__ = "0.1.0"
__author__ = "kv-creates"
__email__ = "kv-creates@users.noreply.github.com"

from llm_forge.core.config import Config
from llm_forge.core.model import ModelConfig
from llm_forge.core.trainer import TrainerConfig
from llm_forge.core.data import DataConfig

__all__ = [
    "Config",
    "ModelConfig",
    "TrainerConfig",
    "DataConfig",
]