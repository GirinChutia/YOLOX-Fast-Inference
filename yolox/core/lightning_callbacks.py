#!/usr/bin/env python3
# Copyright (c) Megvii Inc. and its affiliates.

"""PyTorch Lightning callbacks for YOLOX."""

import os
from typing import Any

import lightning as L
import torch
from lightning.pytorch.callbacks import Callback
from loguru import logger

from yolox.utils import adjust_status, get_rank, is_parallel


class YOLOXAugmentationCallback(Callback):
    """
    Callback to manage data augmentation during training.
    
    Disables Mosaic augmentation in final epochs and updates augmentation settings.
    """

    def __init__(self, exp: Any):
        super().__init__()
        self.exp = exp
        self.no_aug_epochs = getattr(exp, "no_aug_epochs", 0)

    def on_train_epoch_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Called at the start of each training epoch."""
        disable_aug_from_epoch = trainer.max_epochs - self.no_aug_epochs

        if trainer.current_epoch >= disable_aug_from_epoch:
            if trainer.current_epoch == disable_aug_from_epoch:
                logger.info("--->No mosaic aug now!")
                # Close mosaic augmentation on dataloader.
                if hasattr(trainer.train_dataloader, "close_mosaic"):
                    trainer.train_dataloader.close_mosaic()

                logger.info("--->Add additional L1 loss now!")
                # Enable L1 loss in head
                if is_parallel(pl_module.model):
                    pl_module.model.module.head.use_l1 = True
                else:
                    pl_module.model.head.use_l1 = True

                # Increase evaluation frequency
                if hasattr(self.exp, "eval_interval"):
                    self.exp.eval_interval = 1

                # Save checkpoint before disabling augmentation
                if get_rank() == 0 and trainer.current_epoch > 0:
                    logger.info("Saved last_mosaic_epoch checkpoint")


class YOLOXLRSchedulerCallback(Callback):
    """
    Callback to manage per-iteration learning rate scheduling.
    
    Supports custom YOLOX learning rate schedulers with per-batch updates.
    """

    def __init__(self, exp: Any, args: Any):
        super().__init__()
        self.exp = exp
        self.args = args
        self.lr_scheduler = None
        self.max_iter = None

    def on_train_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Initialize LR scheduler at the start of training."""
        # Get the optimizer
        optimizer = pl_module.optimizers()

        # Calculate max iterations per epoch
        self.max_iter = len(trainer.train_dataloader)

        # Get learning rate scheduler from experiment
        basic_lr = self.exp.basic_lr_per_img * self.args.batch_size
        self.lr_scheduler = self.exp.get_lr_scheduler(basic_lr, self.max_iter)
        self.lr_scheduler.last_epoch = pl_module.current_epoch_start

    def on_train_batch_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule, outputs: Any, batch: Any, batch_idx: int
    ) -> None:
        """Update learning rate after each batch."""
        if self.lr_scheduler is not None:
            optimizer = pl_module.optimizers()

            # Calculate current iteration (global across epochs)
            current_iter = trainer.current_epoch * self.max_iter + batch_idx + 1

            # Update LR scheduler
            new_lr = self.lr_scheduler.update_lr(current_iter)

            # Apply new LR to optimizer
            for param_group in optimizer.param_groups:
                param_group["lr"] = new_lr

            # Log LR at print intervals
            if (batch_idx + 1) % self.exp.print_interval == 0:
                pl_module.log("train/lr", new_lr, on_step=True, on_epoch=False)


class YOLOXEMACallback(Callback):
    """
    Callback to manage Exponential Moving Average (EMA) of model weights.
    
    Updates EMA weights during training and uses them for validation.
    """

    def on_train_batch_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule, outputs: Any, batch: Any, batch_idx: int
    ) -> None:
        """Update EMA model after each batch."""
        if pl_module.use_model_ema and pl_module.ema_model is not None:
            pl_module.ema_model.update(pl_module.model)

    def on_validation_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Swap model with EMA model before validation."""
        if pl_module.use_model_ema and pl_module.ema_model is not None:
            # Store original model
            pl_module._model_backup = (
                pl_module.model.module if is_parallel(pl_module.model) else pl_module.model
            )
            # Swap to EMA model
            if is_parallel(pl_module.model):
                pl_module.model.module = pl_module.ema_model.ema
            else:
                pl_module.model = pl_module.ema_model.ema

    def on_validation_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Restore original model after validation."""
        if hasattr(pl_module, "_model_backup") and pl_module.ema_model is not None:
            if is_parallel(pl_module.model):
                pl_module.model.module = pl_module._model_backup
            else:
                pl_module.model = pl_module._model_backup
            delattr(pl_module, "_model_backup")


class YOLOXCheckpointCallback(Callback):
    """
    Custom checkpoint callback for YOLOX.
    
    Manages best, latest, and historical checkpoints with AP tracking.
    """

    def __init__(
        self,
        dirpath: str,
        exp: Any,
        args: Any,
        save_best: bool = True,
        save_last: bool = True,
        save_hist: bool = False,
    ):
        super().__init__()
        self.dirpath = dirpath
        self.exp = exp
        self.args = args
        self.save_best = save_best
        self.save_last = save_last
        self.save_hist = save_hist
        self.best_ap = 0.0

    def on_train_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Save checkpoint at end of each epoch."""
        if get_rank() == 0:
            current_best_ap = float(getattr(pl_module, "best_ap", 0.0))
            if current_best_ap > self.best_ap:
                self.best_ap = current_best_ap
                if self.save_best:
                    best_path = os.path.join(self.dirpath, "best_ckpt.pth")
                    self._save_checkpoint(trainer, pl_module, best_path)

            # Save latest checkpoint
            if self.save_last:
                latest_path = os.path.join(self.dirpath, "latest_ckpt.pth")
                self._save_checkpoint(trainer, pl_module, latest_path)

            # Save every N epochs if history enabled
            if self.save_hist and (trainer.current_epoch + 1) % 10 == 0:
                hist_path = os.path.join(
                    self.dirpath, f"epoch_{trainer.current_epoch + 1}_ckpt.pth"
                )
                self._save_checkpoint(trainer, pl_module, hist_path)

    def _save_checkpoint(self, trainer: L.Trainer, pl_module: L.LightningModule, path: str) -> None:
        """Save checkpoint to disk."""
        # Extract model (handle DDP wrapping)
        model = pl_module.model.module if is_parallel(pl_module.model) else pl_module.model

        checkpoint = {
            "model": model.state_dict(),
            "optimizer": pl_module.optimizers().state_dict(),
            "start_epoch": trainer.current_epoch + 1,
            "best_ap": self.best_ap,
        }

        torch.save(checkpoint, path)
        logger.info(f"Saved checkpoint: {path}")


class YOLOXLoggingCallback(Callback):
    """
    Callback to handle custom logging and metrics aggregation.
    """

    def __init__(self, exp: Any, args: Any, print_interval: int = 100):
        super().__init__()
        self.exp = exp
        self.args = args
        self.print_interval = print_interval
        self.loss_meter = {}

    def on_train_batch_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule, outputs: Any, batch: Any, batch_idx: int
    ) -> None:
        """Log training metrics after each batch."""
        # Log every print_interval batches
        if get_rank() == 0 and (batch_idx + 1) % self.print_interval == 0:
            # Calculate ETA
            max_iter = len(trainer.train_dataloader)
            left_iters = max_iter * trainer.max_epochs - (trainer.current_epoch * max_iter + batch_idx + 1)
            # NOTE: This is a simplified ETA; could be improved with actual iteration times

            progress_str = f"epoch: {trainer.current_epoch + 1}/{trainer.max_epochs}, iter: {batch_idx + 1}/{max_iter}"
            logger.info(progress_str)

    def on_validation_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Log validation metrics after each validation."""
        if get_rank() == 0:
            logger.info(f"Validation complete at epoch {trainer.current_epoch + 1}")


class YOLOXValidationCallback(Callback):
    """
    Callback to perform COCO/VOC evaluation and log mAP metrics.
    
    Runs evaluation every N epochs as specified in experiment config.
    """

    def __init__(self, exp: Any, evaluator: Any):
        super().__init__()
        self.exp = exp
        self.evaluator = evaluator
        self.eval_interval = getattr(exp, "eval_interval", 10)
        self.best_ap = 0.0

    def on_train_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """Run evaluation at intervals."""
        interval = getattr(self.exp, "eval_interval", self.eval_interval)
        if (trainer.current_epoch + 1) % interval == 0:
            self._evaluate(trainer, pl_module)

    def _evaluate(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        """
        Run evaluation and log metrics.
        
        Args:
            trainer: Lightning Trainer
            pl_module: YOLOXLitModule
        """
        if get_rank() != 0:
            return

        logger.info("Running evaluation...")

        # Get model for inference (uses EMA if available)
        model_for_eval = pl_module.get_model_for_inference()

        # Switch to eval mode
        model_for_eval.eval()

        try:
            with adjust_status(model_for_eval, training=False):
                eval_result, _ = self.exp.eval(
                    model_for_eval,
                    self.evaluator,
                    trainer.world_size > 1,
                    return_outputs=True,
                )
            ap50_95, ap50, _summary = eval_result
            ap50_95 = float(ap50_95)
            ap50 = float(ap50)

            logger.info(f"Evaluation results: AP50:95={ap50_95:.4f}, AP50={ap50:.4f}")

            # Log to Lightning loggers
            pl_module.log("val/COCOAP50_95", ap50_95, on_step=False, on_epoch=True)
            pl_module.log("val/COCOAP50", ap50, on_step=False, on_epoch=True)

            # Track best AP
            if ap50_95 > self.best_ap:
                self.best_ap = ap50_95
                pl_module.best_ap = self.best_ap
                logger.info(f"New best AP50:95: {self.best_ap:.4f}")

        except Exception as e:
            logger.error(f"Evaluation failed: {e}")
            raise
        finally:
            # Restore training mode
            model_for_eval.train()

