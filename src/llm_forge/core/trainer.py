from __future__ import annotations

import os
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from accelerate import Accelerator
from accelerate.utils import GradientAccumulationPlugin, set_seed
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from transformers import PreTrainedModel, PreTrainedTokenizerBase, get_scheduler
from transformers.integrations import WandbCallback

from llm_forge.core.config import Config, TrainerConfig, OptimizerConfig
from llm_forge.utils.logging import get_logger

logger = get_logger(__name__)


class LLMTrainer:
    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        config: Config,
        train_dataloader: DataLoader,
        eval_dataloader: Optional[DataLoader] = None,
        callbacks: Optional[List[Any]] = None,
    ):
        self.config = config
        self.model = model
        self.tokenizer = tokenizer
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.callbacks = callbacks or []

        self.accelerator = self._setup_accelerator()
        self.optimizer = self._create_optimizer()
        self.lr_scheduler = self._create_scheduler()
        self.model, self.optimizer, self.train_dataloader, self.eval_dataloader = self.accelerator.prepare(
            self.model, self.optimizer, self.train_dataloader, self.eval_dataloader
        )

        self.global_step = 0
        self.epoch = 0
        self.best_metric = float("inf")
        self.gradient_accumulation_steps = config.trainer.gradient_accumulation_steps

        if config.trainer.resume_from_checkpoint:
            self._load_checkpoint(config.trainer.resume_from_checkpoint)

    def _setup_accelerator(self) -> Accelerator:
        gradient_accumulation_plugin = GradientAccumulationPlugin(
            num_steps=self.config.trainer.gradient_accumulation_steps,
            adjust_scheduler=True,
        )

        accelerator = Accelerator(
            gradient_accumulation_plugin=gradient_accumulation_plugin,
            mixed_precision=self.config.mixed_precision,
            log_with=self.config.trainer.report_to if self.config.trainer.report_to else None,
            project_dir=self.config.trainer.logging_dir,
        )

        if self.config.wandb.enabled and accelerator.is_main_process:
            import wandb
            wandb.init(
                project=self.config.wandb.project,
                entity=self.config.wandb.entity,
                name=self.config.trainer.run_name or self.config.experiment_name,
                tags=self.config.wandb.tags,
                notes=self.config.wandb.notes,
                config=self.config.model_dump(),
            )

        return accelerator

    def _create_optimizer(self) -> Optimizer:
        opt_config = self.config.trainer.optimizer
        decay_parameters = []
        no_decay_parameters = []

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if param.dim() < 2 or "bias" in name or "norm" in name or "layernorm" in name.lower():
                no_decay_parameters.append(param)
            else:
                decay_parameters.append(param)

        optimizer_grouped_parameters = [
            {"params": decay_parameters, "weight_decay": opt_config.weight_decay},
            {"params": no_decay_parameters, "weight_decay": 0.0},
        ]

        if opt_config.name == "adamw_torch":
            optimizer = torch.optim.AdamW(
                optimizer_grouped_parameters,
                lr=opt_config.learning_rate,
                betas=(opt_config.beta1, opt_config.beta2),
                eps=opt_config.eps,
            )
        elif opt_config.name == "adamw_8bit":
            try:
                import bitsandbytes as bnb
                optimizer = bnb.optim.AdamW8bit(
                    optimizer_grouped_parameters,
                    lr=opt_config.learning_rate,
                    betas=(opt_config.beta1, opt_config.beta2),
                    eps=opt_config.eps,
                )
            except ImportError:
                logger.warning("bitsandbytes not available, falling back to AdamW")
                optimizer = torch.optim.AdamW(
                    optimizer_grouped_parameters,
                    lr=opt_config.learning_rate,
                    betas=(opt_config.beta1, opt_config.beta2),
                    eps=opt_config.eps,
                )
        else:
            raise ValueError(f"Unsupported optimizer: {opt_config.name}")

        return optimizer

    def _create_scheduler(self) -> LRScheduler:
        opt_config = self.config.trainer.optimizer
        num_training_steps = self._calculate_training_steps()

        scheduler = get_scheduler(
            opt_config.lr_scheduler_type,
            optimizer=self.optimizer,
            num_warmup_steps=opt_config.warmup_steps
            if opt_config.warmup_steps > 0
            else int(opt_config.warmup_ratio * num_training_steps),
            num_training_steps=num_training_steps,
            scheduler_specific_kwargs={"num_cycles": opt_config.num_cycles} if opt_config.lr_scheduler_type == "cosine" else {},
        )
        return scheduler

    def _calculate_training_steps(self) -> int:
        if self.config.trainer.max_steps > 0:
            return self.config.trainer.max_steps

        num_update_steps_per_epoch = len(self.train_dataloader) // self.gradient_accumulation_steps
        num_update_steps_per_epoch = max(num_update_steps_per_epoch, 1)
        return num_update_steps_per_epoch * self.config.trainer.num_train_epochs

    def train(self) -> Dict[str, float]:
        logger.info("Starting training")
        self.model.train()

        total_steps = self._calculate_training_steps()
        progress_bar = None
        if self.accelerator.is_main_process:
            from tqdm.auto import tqdm
            progress_bar = tqdm(total=total_steps, desc="Training")

        train_loss = 0.0
        start_time = time.time()

        for epoch in range(self.config.trainer.num_train_epochs):
            self.epoch = epoch
            for step, batch in enumerate(self.train_dataloader):
                with self.accelerator.accumulate(self.model):
                    loss = self._training_step(batch)
                    train_loss += loss.item()

                if self.accelerator.sync_gradients:
                    self.global_step += 1
                    if progress_bar:
                        progress_bar.update(1)
                        progress_bar.set_postfix({"loss": loss.item()})

                    if self.global_step % self.config.trainer.logging_steps == 0:
                        self._log_metrics({"train/loss": train_loss / self.config.trainer.logging_steps}, step=self.global_step)
                        train_loss = 0.0

                    if self.global_step % self.config.trainer.eval_steps == 0 and self.eval_dataloader is not None:
                        metrics = self.evaluate()
                        self._log_metrics({f"eval/{k}": v for k, v in metrics.items()}, step=self.global_step)
                        self._save_checkpoint(metrics)

                    if self.config.trainer.max_steps > 0 and self.global_step >= self.config.trainer.max_steps:
                        break

            if self.config.trainer.max_steps > 0 and self.global_step >= self.config.trainer.max_steps:
                break

        if progress_bar:
            progress_bar.close()

        final_metrics = self.evaluate() if self.eval_dataloader is not None else {}
        self._log_metrics({f"eval/{k}": v for k, v in final_metrics.items()}, step=self.global_step)
        self._save_checkpoint(final_metrics, is_final=True)

        logger.info(f"Training completed in {time.time() - start_time:.2f}s")
        return final_metrics

    def _training_step(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        outputs = self.model(**batch)
        loss = outputs.loss

        if self.config.trainer.optimizer.max_grad_norm > 0:
            self.accelerator.clip_grad_norm_(self.model.parameters(), self.config.trainer.optimizer.max_grad_norm)

        self.accelerator.backward(loss)
        self.optimizer.step()
        self.lr_scheduler.step()
        self.optimizer.zero_grad()

        return loss.detach()

    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        if self.eval_dataloader is None:
            return {}

        logger.info("Running evaluation")
        self.model.eval()

        total_loss = 0.0
        total_tokens = 0
        all_preds = []
        all_labels = []

        for batch in self.eval_dataloader:
            outputs = self.model(**batch)
            loss = outputs.loss
            total_loss += loss.item() * batch["input_ids"].size(0)
            total_tokens += batch["input_ids"].size(0)

            if self.config.evaluation.metrics and "accuracy" in self.config.evaluation.metrics:
                logits = outputs.logits
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = batch["labels"][..., 1:].contiguous()
                preds = shift_logits.argmax(dim=-1)
                mask = shift_labels != -100
                all_preds.append(preds[mask])
                all_labels.append(shift_labels[mask])

        avg_loss = total_loss / total_tokens if total_tokens > 0 else 0.0
        perplexity = torch.exp(torch.tensor(avg_loss)).item()

        metrics = {"loss": avg_loss, "perplexity": perplexity}

        if all_preds and all_labels:
            all_preds = torch.cat(all_preds)
            all_labels = torch.cat(all_labels)
            accuracy = (all_preds == all_labels).float().mean().item()
            metrics["accuracy"] = accuracy

        self.model.train()
        return metrics

    def _log_metrics(self, metrics: Dict[str, float], step: int):
        if self.accelerator.is_main_process:
            logger.info(f"Step {step}: {metrics}")
            if self.config.wandb.enabled:
                import wandb
                wandb.log(metrics, step=step)

    def _save_checkpoint(self, metrics: Dict[str, float], is_final: bool = False):
        if not self.accelerator.is_main_process:
            return

        output_dir = Path(self.config.trainer.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if is_final:
            checkpoint_dir = output_dir / "final"
        else:
            checkpoint_dir = output_dir / f"checkpoint-{self.global_step}"

        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.accelerator.save_state(checkpoint_dir)
        self.tokenizer.save_pretrained(checkpoint_dir)

        if self.config.trainer.save_total_limit > 0:
            self._rotate_checkpoints(output_dir)

        if not is_final and self.config.trainer.load_best_model_at_end:
            metric_value = metrics.get(self.config.trainer.metric_for_best_model, float("inf"))
            if (self.config.trainer.greater_is_better and metric_value > self.best_metric) or \
               (not self.config.trainer.greater_is_better and metric_value < self.best_metric):
                self.best_metric = metric_value
                best_dir = output_dir / "best"
                if best_dir.exists():
                    import shutil
                    shutil.rmtree(best_dir)
                import shutil
                shutil.copytree(checkpoint_dir, best_dir)
                logger.info(f"New best model saved with {self.config.trainer.metric_for_best_model}={metric_value:.4f}")

    def _rotate_checkpoints(self, output_dir: Path):
        checkpoints = sorted(
            [d for d in output_dir.iterdir() if d.is_dir() and d.name.startswith("checkpoint-")],
            key=lambda x: int(x.name.split("-")[1]),
        )
        while len(checkpoints) >= self.config.trainer.save_total_limit:
            oldest = checkpoints.pop(0)
            import shutil
            shutil.rmtree(oldest)
            logger.info(f"Removed old checkpoint: {oldest}")

    def _load_checkpoint(self, checkpoint_path: str):
        logger.info(f"Resuming from checkpoint: {checkpoint_path}")
        self.accelerator.load_state(checkpoint_path)
        checkpoint_dir = Path(checkpoint_path)
        trainer_state_path = checkpoint_dir / "trainer_state.json"
        if trainer_state_path.exists():
            import json
            with open(trainer_state_path) as f:
                state = json.load(f)
                self.global_step = state.get("global_step", 0)
                self.epoch = state.get("epoch", 0)
                self.best_metric = state.get("best_metric", float("inf"))


def create_trainer(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    config: Config,
    train_dataloader: DataLoader,
    eval_dataloader: Optional[DataLoader] = None,
) -> LLMTrainer:
    return LLMTrainer(
        model=model,
        tokenizer=tokenizer,
        config=config,
        train_dataloader=train_dataloader,
        eval_dataloader=eval_dataloader,
    )