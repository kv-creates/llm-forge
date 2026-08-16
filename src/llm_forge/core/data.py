from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
from datasets import Dataset, DatasetDict, load_dataset
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizerBase

from llm_forge.core.config import DataConfig


@dataclass
class DataCollatorForLanguageModeling:
    tokenizer: PreTrainedTokenizerBase
    max_length: int
    pad_to_multiple_of: Optional[int] = None
    return_tensors: str = "pt"

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        batch = self.tokenizer.pad(
            features,
            padding="longest",
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors=self.return_tensors,
        )

        if "labels" not in batch:
            batch["labels"] = batch["input_ids"].clone()

        return batch


class DataProcessor:
    def __init__(self, config: DataConfig, tokenizer: PreTrainedTokenizerBase):
        self.config = config
        self.tokenizer = tokenizer
        self.max_length = config.max_seq_length

    def load_dataset(self) -> DatasetDict:
        if self.config.dataset_name:
            dataset = load_dataset(
                self.config.dataset_name,
                self.config.dataset_config_name,
                split=None,
                streaming=self.config.streaming,
            )
            if isinstance(dataset, Dataset):
                dataset = DatasetDict({"train": dataset})
        elif self.config.train_file:
            data_files = {}
            if self.config.train_file:
                data_files["train"] = self.config.train_file
            if self.config.validation_file:
                data_files["validation"] = self.config.validation_file
            if self.config.test_file:
                data_files["test"] = self.config.test_file
            dataset = load_dataset("json", data_files=data_files, streaming=self.config.streaming)
        else:
            raise ValueError("Either dataset_name or train_file must be provided")

        return dataset

    def tokenize_function(self, examples: Dict[str, List]) -> Dict[str, List]:
        texts = examples[self.config.text_column]

        if self.config.chat_template:
            texts = [self.tokenizer.apply_chat_template(t, tokenize=False) for t in texts]

        tokenized = self.tokenizer(
            texts,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors=None,
        )

        if self.config.add_eos_token and self.tokenizer.eos_token_id is not None:
            tokenized["input_ids"] = [ids + [self.tokenizer.eos_token_id] for ids in tokenized["input_ids"]]
            tokenized["attention_mask"] = [mask + [1] for mask in tokenized["attention_mask"]]

        return tokenized

    def group_texts(self, examples: Dict[str, List]) -> Dict[str, List]:
        concatenated = {k: sum(examples[k], []) for k in examples.keys()}
        total_length = len(concatenated[list(examples.keys())[0]])

        if total_length >= self.max_length:
            total_length = (total_length // self.max_length) * self.max_length

        result = {
            k: [t[i : i + self.max_length] for i in range(0, total_length, self.max_length)]
            for k, t in concatenated.items()
        }
        return result

    def prepare_dataset(self) -> DatasetDict:
        dataset = self.load_dataset()

        if self.config.streaming:
            dataset = dataset.shuffle(buffer_size=self.config.shuffle_buffer_size, seed=42)

        tokenized_dataset = dataset.map(
            self.tokenize_function,
            batched=True,
            num_proc=self.config.preprocessing_num_workers if not self.config.streaming else None,
            remove_columns=dataset["train"].column_names if "train" in dataset else None,
            desc="Tokenizing dataset",
        )

        if self.config.pack_sequences:
            tokenized_dataset = tokenized_dataset.map(
                self.group_texts,
                batched=True,
                num_proc=self.config.preprocessing_num_workers if not self.config.streaming else None,
                desc="Grouping texts",
            )

        if self.config.validation_split_percentage > 0 and "validation" not in tokenized_dataset:
            split = tokenized_dataset["train"].train_test_split(
                test_size=self.config.validation_split_percentage / 100,
                seed=42,
            )
            tokenized_dataset["train"] = split["train"]
            tokenized_dataset["validation"] = split["test"]

        return tokenized_dataset

    def get_dataloader(
        self,
        dataset: Dataset,
        batch_size: int,
        shuffle: bool = True,
        num_workers: int = 4,
        pin_memory: bool = True,
    ) -> DataLoader:
        collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            max_length=self.max_length,
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=collator,
        )


def create_dataloaders(
    config: DataConfig,
    tokenizer: PreTrainedTokenizerBase,
    trainer_config: Optional[Any] = None,
) -> Dict[str, DataLoader]:
    processor = DataProcessor(config, tokenizer)
    datasets = processor.prepare_dataset()

    train_batch_size = config.per_device_train_batch_size if trainer_config is None else trainer_config.per_device_train_batch_size
    eval_batch_size = config.per_device_eval_batch_size if trainer_config is None else trainer_config.per_device_eval_batch_size
    num_workers = config.dataloader_num_workers if trainer_config is None else trainer_config.dataloader_num_workers
    pin_memory = config.dataloader_pin_memory if trainer_config is None else trainer_config.dataloader_pin_memory

    dataloaders = {}
    if "train" in datasets:
        dataloaders["train"] = processor.get_dataloader(
            datasets["train"],
            batch_size=train_batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
    if "validation" in datasets:
        dataloaders["validation"] = processor.get_dataloader(
            datasets["validation"],
            batch_size=eval_batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
    if "test" in datasets:
        dataloaders["test"] = processor.get_dataloader(
            datasets["test"],
            batch_size=eval_batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    return dataloaders