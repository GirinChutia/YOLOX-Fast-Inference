#!/usr/bin/env python3
# Copyright (c) Megvii Inc. and its affiliates.

"""
Adapter to convert YOLOX Exp configuration to Lightning-compatible format.

Provides utilities to wrap existing BaseExp classes for use with PyTorch Lightning.
"""

from typing import Any, Callable, Dict, Optional, Tuple

import torch
from torch.utils.data import DataLoader

from yolox.exp import BaseExp


class LightningExpAdapter:
    """
    Adapter to make BaseExp compatible with PyTorch Lightning Trainer.
    
    Converts YOLOX experiment configuration to Lightning-compatible format
    without modifying the original Exp classes.
    """

    def __init__(self, exp: BaseExp):
        """
        Args:
            exp: BaseExp instance from YOLOX
        """
        self.exp = exp

    def get_model(self) -> torch.nn.Module:
        """Get the model from the experiment."""
        return self.exp.get_model()

    def get_optimizer(self, batch_size: int) -> torch.optim.Optimizer:
        """Get the optimizer from the experiment."""
        return self.exp.get_optimizer(batch_size)

    def get_lr_scheduler(
        self, lr: float, iters_per_epoch: int, **kwargs
    ) -> Any:
        """Get the learning rate scheduler from the experiment."""
        return self.exp.get_lr_scheduler(lr, iters_per_epoch, **kwargs)

    def get_train_loader(
        self, batch_size: int, is_distributed: bool = False
    ) -> DataLoader:
        """Get the training data loader."""
        loaders = self.exp.get_data_loader(
            batch_size=batch_size,
            is_distributed=is_distributed,
            no_aug=False,
            cache_img=False,
        )
        return loaders.get("train", loaders.get("train_loader", None))

    def get_val_loader(
        self, batch_size: int, is_distributed: bool = False
    ) -> Optional[DataLoader]:
        """Get the validation data loader."""
        loaders = self.exp.get_data_loader(
            batch_size=batch_size,
            is_distributed=is_distributed,
            no_aug=False,
            cache_img=False,
        )
        return loaders.get("val", loaders.get("val_loader", None))

    def get_evaluator(
        self, batch_size: int, is_distributed: bool = False
    ) -> Any:
        """Get the evaluator from the experiment."""
        return self.exp.get_evaluator(
            batch_size=batch_size,
            is_distributed=is_distributed,
        )

    def get_dataset(self, cache: bool = False, cache_type: str = "ram") -> Any:
        """Get the dataset from the experiment."""
        return self.exp.get_dataset(cache=cache, cache_type=cache_type)

    # Delegate access to experiment attributes
    def __getattr__(self, name: str) -> Any:
        """Delegate attribute access to the wrapped exp instance."""
        try:
            return super().__getattribute__(name)
        except AttributeError:
            return getattr(self.exp, name)


class LightningDataModule:
    """
    Simple data module wrapper for Lightning integration.
    
    Wraps YOLOX data loading to be compatible with Lightning's DataModule interface.
    """

    def __init__(
        self,
        exp: BaseExp,
        batch_size: int,
        num_workers: int = 4,
        pin_memory: bool = True,
    ):
        """
        Args:
            exp: BaseExp instance
            batch_size: Batch size for training/validation
            num_workers: Number of data loading workers
            pin_memory: Whether to pin memory for GPU
        """
        self.exp = exp
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory

        self.train_loader = None
        self.val_loader = None

    def setup(self, stage: Optional[str] = None) -> None:
        """
        Setup data loaders.
        
        Args:
            stage: "fit", "validate", or "test"
        """
        is_distributed = torch.distributed.is_available() and torch.distributed.is_initialized()

        if stage == "fit" or stage is None:
            # Get data loaders from experiment
            loaders = self.exp.get_data_loader(
                batch_size=self.batch_size,
                is_distributed=is_distributed,
                no_aug=False,
                cache_img=False,
            )
            self.train_loader = loaders.get("train", loaders.get("train_loader", None))
            self.val_loader = loaders.get("val", loaders.get("val_loader", None))

    def train_dataloader(self) -> DataLoader:
        """Return the training data loader."""
        if self.train_loader is None:
            self.setup("fit")
        return self.train_loader

    def val_dataloader(self) -> Optional[DataLoader]:
        """Return the validation data loader."""
        if self.val_loader is None:
            self.setup("fit")
        return self.val_loader


class LightningExpConfig:
    """
    Configuration class for Lightning training with YOLOX.
    
    Provides a unified interface for accessing experiment parameters
    and managing Lightning-specific settings.
    """

    def __init__(self, exp: BaseExp, args: Any):
        """
        Args:
            exp: YOLOX BaseExp instance
            args: Training arguments (from CLI or config)
        """
        self.exp = exp
        self.args = args
        self.adapter = LightningExpAdapter(exp)

    def to_trainer_kwargs(self) -> Dict[str, Any]:
        """
        Convert experiment config to Lightning Trainer kwargs.
        
        Returns:
            Dictionary of kwargs for L.Trainer initialization
        """
        kwargs = {
            "max_epochs": self.exp.max_epoch,
            "precision": "16-mixed" if self.args.fp16 else "32",
            "log_every_n_steps": self.exp.print_interval,
            "enable_progress_bar": True,
            "num_sanity_val_steps": 0,
        }

        # Add device configuration
        if hasattr(self.args, "devices"):
            kwargs["devices"] = self.args.devices
        else:
            kwargs["devices"] = "auto"

        # Add strategy
        if hasattr(self.args, "strategy"):
            kwargs["strategy"] = self.args.strategy
        else:
            kwargs["strategy"] = "auto"

        return kwargs

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert config to dictionary representation.
        
        Returns:
            Dictionary of all configuration parameters
        """
        config_dict = {
            "exp": vars(self.exp),
            "args": vars(self.args),
        }
        return config_dict

    @staticmethod
    def from_dict(config_dict: Dict[str, Any]) -> "LightningExpConfig":
        """
        Create LightningExpConfig from dictionary.
        
        Args:
            config_dict: Dictionary with "exp" and "args" keys
            
        Returns:
            LightningExpConfig instance
        """
        # Reconstruct exp and args from dictionary
        # Note: This is a simplified version; actual implementation
        # may need to handle object reconstruction more carefully
        raise NotImplementedError("Reconstruction from dict not yet implemented")
