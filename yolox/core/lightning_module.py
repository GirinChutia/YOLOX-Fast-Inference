#!/usr/bin/env python3
# Copyright (c) Megvii Inc. and its affiliates.

"""PyTorch Lightning module for YOLOX training."""

from typing import Any, Dict, Optional, Sequence

import lightning as L
import torch
import torch.nn as nn
from torch.optim import Optimizer

from yolox.utils import ModelEMA, is_parallel


class YOLOXLitModule(L.LightningModule):
    """
    PyTorch Lightning module for YOLOX.
    
    Wraps the YOLOX model and defines training/validation steps, optimizer,
    and learning rate scheduling. Handles EMA, mixed precision, and distributed training.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        exp: Any,
        args: Any = None,
    ):
        """
        Args:
            model: YOLOX model instance
            optimizer: PyTorch optimizer
            exp: Experiment config object (BaseExp or similar)
            args: Training arguments (for compatibility)
        """
        super().__init__()
        self.model = model
        self.optimizer_config = optimizer
        self.exp = exp
        self.args = args

        # Training configuration
        self.amp_training = args.fp16 if args else False
        self.use_model_ema = exp.ema
        self.ema_decay = 0.9998
        self.input_size = exp.input_size
        self.test_size = exp.test_size if hasattr(exp, "test_size") else self.input_size

        # Initialize EMA model if enabled
        if self.use_model_ema:
            self.ema_model = ModelEMA(
                self.model,
                decay=self.ema_decay,
                updates=0,
            )
        else:
            self.ema_model = None

        # Tracking metrics
        self.best_ap = 0.0
        self.current_epoch_start = 0

    def forward(self, x: torch.Tensor, targets: Optional[torch.Tensor] = None):
        """Forward pass through the model."""
        return self.model(x, targets)

    def training_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        """
        Training step. Called for each batch.
        
        Args:
            batch: Tuple of (images, targets)
            batch_idx: Index of batch in epoch
            
        Returns:
            Loss tensor
        """
        inps, targets = self._extract_train_inputs(batch)
        inps = inps.to(dtype=self._get_input_dtype())
        targets = targets.to(inps.dtype)
        targets.requires_grad = False

        # Preprocess inputs and targets
        inps, targets = self.exp.preprocess(inps, targets, self.input_size)

        # Forward pass with automatic mixed precision(handled by Lightning)
        outputs = self(inps, targets)

        loss = outputs["total_loss"]

        # Log losses
        self.log("train/total_loss", loss, on_step=True, on_epoch=False, prog_bar=True)
        if "iou_loss" in outputs:
            self.log("train/iou_loss", outputs["iou_loss"], on_step=False, on_epoch=True)
        if "l1_loss" in outputs:
            self.log("train/l1_loss", outputs["l1_loss"], on_step=False, on_epoch=True)
        if "conf_loss" in outputs:
            self.log("train/conf_loss", outputs["conf_loss"], on_step=False, on_epoch=True)
        if "cls_loss" in outputs:
            self.log("train/cls_loss", outputs["cls_loss"], on_step=False, on_epoch=True)

        return loss

    def validation_step(self, batch: tuple, batch_idx: int) -> Dict[str, torch.Tensor]:
        """
        Validation step. Called for each batch during validation.
        
        Args:
            batch: Tuple of (images, targets)
            batch_idx: Index of batch in validation set
            
        Returns:
            Dictionary of validation outputs
        """
        inps, _ = self._extract_train_inputs(batch)
        inps = inps.to(dtype=self._get_input_dtype())
        outputs = self(inps, None)

        return {"outputs": outputs}

    def configure_optimizers(self) -> Dict[str, Any]:
        """
        Configure optimizer and learning rate scheduler.
        
        Returns:
            Dictionary with optimizer and scheduler configuration
        """
        # For PyTorch Lightning, return optimizer and optional scheduler
        # The actual LR scheduler logic will be handled by LRSchedulerCallback
        # to support per-iteration updates
        
        # Return just the optimizer; LR scheduling handled in callback
        return {"optimizer": self.optimizer_config}

    def get_model_for_inference(self) -> nn.Module:
        """
        Get the model for inference (uses EMA if available).
        
        Returns:
            Model ready for inference
        """
        if self.use_model_ema:
            return self.ema_model.ema
        else:
            return self.model.module if is_parallel(self.model) else self.model

    def _get_input_dtype(self) -> torch.dtype:
        if self.amp_training and torch.cuda.is_available():
            return torch.float16
        return torch.float32

    @staticmethod
    def _extract_train_inputs(batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(batch, Sequence) and len(batch) >= 2:
            return batch[0], batch[1]
        raise ValueError("Expected training batch with at least (images, targets)")
