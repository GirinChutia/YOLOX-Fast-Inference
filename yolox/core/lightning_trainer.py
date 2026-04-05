#!/usr/bin/env python3
# Copyright (c) Megvii Inc. and its affiliates.

"""
PyTorch Lightning trainer for YOLOX.

Orchestrates the Lightning Trainer with YOLOX-specific configurations.
"""

import os
from typing import Any, Dict, Optional

import lightning as L
import torch
from lightning.pytorch.loggers import TensorBoardLogger, WandbLogger as LWandbLogger
from loguru import logger

from yolox.core.lightning_callbacks import (
    YOLOXAugmentationCallback,
    YOLOXCheckpointCallback,
    YOLOXEMACallback,
    YOLOXLRSchedulerCallback,
    YOLOXLoggingCallback,
    YOLOXValidationCallback,
)
from yolox.core.lightning_module import YOLOXLitModule
from yolox.utils import WandbLogger


class LightningTrainerBuilder:
    """
    Builder class to create and configure a PyTorch Lightning Trainer for YOLOX.
    """

    def __init__(self, exp: Any, args: Any, evaluator: Any = None):
        """
        Args:
            exp: Experiment configuration object (BaseExp)
            args: Training arguments
            evaluator: Optional evaluator for validation (creates if None)
        """
        self.exp = exp
        self.args = args
        self.evaluator = evaluator
        self.callbacks = []
        self.loggers = []

    def build_trainer(self) -> L.Trainer:
        """
        Build and return a configured Lightning Trainer.
        
        Returns:
            L.Trainer instance
        """
        # Setup logging directory
        log_dir = os.path.join(self.exp.output_dir, self.args.experiment_name)
        os.makedirs(log_dir, exist_ok=True)

        # Setup callbacks
        self._setup_callbacks(log_dir)

        # Setup loggers
        self._setup_loggers(log_dir)

        # Determine device and strategy
        devices = self.args.devices if hasattr(self.args, "devices") else "auto"
        strategy = "auto"  # Lightning auto-selects (DDP if multi-GPU)

        # Determine precision
        precision = "16-mixed" if self.args.fp16 else "32"

        # Create trainer
        trainer = L.Trainer(
            max_epochs=self.exp.max_epoch,
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=devices,
            strategy=strategy,
            precision=precision,
            callbacks=self.callbacks,
            logger=self.loggers if self.loggers else False,
            log_every_n_steps=self.exp.print_interval,
            enable_progress_bar=True,
            enable_model_summary=False,  # YOLOX has its own model summary
            num_sanity_val_steps=0,  # Skip sanity check
            gradient_clip_val=0.0,  # Handled by YOLOX if needed
            enable_checkpointing=False,  # Using custom checkpoint callback
        )

        return trainer

    def _setup_callbacks(self, log_dir: str) -> None:
        """Setup Lightning callbacks for YOLOX training."""
        # Augmentation callback
        self.callbacks.append(YOLOXAugmentationCallback(self.exp))

        # LR Scheduler callback (per-iteration updates)
        self.callbacks.append(YOLOXLRSchedulerCallback(self.exp, self.args))

        # EMA callback
        if self.exp.ema:
            self.callbacks.append(YOLOXEMACallback())

        # Validation callback
        if self.evaluator is not None:
            self.callbacks.append(YOLOXValidationCallback(self.exp, self.evaluator))

        # Checkpoint callback
        ckpt_dir = os.path.join(log_dir, "checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)
        self.callbacks.append(
            YOLOXCheckpointCallback(
                dirpath=ckpt_dir,
                exp=self.exp,
                args=self.args,
                save_best=True,
                save_last=True,
                save_hist=self.exp.save_history_ckpt,
            )
        )

        # Logging callback
        self.callbacks.append(
            YOLOXLoggingCallback(self.exp, self.args, self.exp.print_interval)
        )

    def _setup_loggers(self, log_dir: str) -> None:
        """Setup Lightning loggers for YOLOX training."""
        if self.args.logger == "tensorboard":
            tb_logger = TensorBoardLogger(
                save_dir=log_dir,
                name="tensorboard",
                version="",
            )
            self.loggers.append(tb_logger)

        elif self.args.logger == "wandb":
            # Use YOLOX's WandbLogger initialization if available
            wandb_logger = WandbLogger.initialize_wandb_logger(
                self.args, self.exp, None  # Dataset passed during training
            )
            if wandb_logger:
                self.loggers.append(wandb_logger)

        elif self.args.logger == "mlflow":
            # Import MLflow logger (to be implemented)
            logger.info("MLflow logger will be configured in training runner")

    @staticmethod
    def create_lit_module(
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        exp: Any,
        args: Any,
    ) -> YOLOXLitModule:
        """
        Create a YOLOXLitModule instance.
        
        Args:
            model: YOLOX model
            optimizer: PyTorch optimizer
            exp: Experiment configuration
            args: Training arguments
            
        Returns:
            YOLOXLitModule instance
        """
        return YOLOXLitModule(
            model=model,
            optimizer=optimizer,
            exp=exp,
            args=args,
        )
