#!/usr/bin/env python3
# Copyright (c) Megvii Inc. and its affiliates.

"""
Integration test for YOLOX PyTorch Lightning trainer.

Tests basic functionality of Phase 1-2 implementation.
"""

import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from yolox.core.lightning_module import YOLOXLitModule
from yolox.core.lightning_callbacks import (
    YOLOXCheckpointCallback,
    YOLOXEMACallback,
    YOLOXValidationCallback,
)
from yolox.exp.base_exp import BaseExp


class DummyYOLOXModel(nn.Module):
    """Minimal YOLOX-like model for tests."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size=1)
        self.head = MagicMock()
        self.head.use_l1 = False

    def forward(self, x, targets=None):
        out = self.conv(x)
        if targets is None:
            return out
        total = out.mean()
        return {
            "total_loss": total,
            "iou_loss": total * 0.1,
            "l1_loss": total * 0.2,
            "conf_loss": total * 0.3,
            "cls_loss": total * 0.4,
        }


class MockExp(BaseExp):
    """Mock experiment for testing."""

    def __init__(self):
        super().__init__()
        self.ema = True
        self.no_aug_epochs = 5
        self.max_epoch = 10
        self.print_interval = 10
        self.eval_interval = 1
        self.save_history_ckpt = False
        self.basic_lr_per_img = 0.01
        self.input_size = (416, 416)
        self.test_size = (416, 416)

    def get_model(self) -> nn.Module:
        """Return a simple mock YOLOX-like model."""
        return DummyYOLOXModel()

    def get_dataset(self, cache: bool = False, cache_type: str = "ram"):
        """Mock dataset."""
        return None

    def get_data_loader(
        self,
        batch_size: int,
        is_distributed: bool,
        no_aug: bool = False,
        cache_img: bool = False,
    ):
        """Mock data loader."""
        self.last_no_aug = no_aug
        self.last_cache_img = cache_img
        return MagicMock()

    def get_optimizer(self, batch_size: int) -> torch.optim.Optimizer:
        """Return mock optimizer."""
        model = self.get_model()
        return torch.optim.SGD(model.parameters(), lr=0.01)

    def get_lr_scheduler(self, lr: float, iters_per_epoch: int, **kwargs):
        """Return mock scheduler."""
        return MagicMock()

    def get_evaluator(self, batch_size=None, is_distributed=False):
        """Return mock evaluator."""
        return MagicMock()

    def eval(self, model, evaluator, is_distributed, half=False, return_outputs=False):
        """Mock evaluation."""
        result = (0.5, 0.6, "summary")
        outputs = {"predictions": []}
        if return_outputs:
            return result, outputs
        return result

    def preprocess(self, inps, targets, input_size):
        """Mock preprocessing."""
        return inps, targets


class MockArgs:
    """Mock arguments for testing."""

    def __init__(self):
        self.fp16 = False
        self.batch_size = 32
        self.logger = "tensorboard"
        self.cache = None
        self.experiment_name = "test"
        self.ckpt = None
        self.resume = False


class TestYOLOXLightningModule(unittest.TestCase):
    """Test YOLOXLitModule functionality."""

    def setUp(self):
        """Set up test fixtures."""
        self.exp = MockExp()
        self.args = MockArgs()
        self.model = self.exp.get_model()
        self.optimizer = self.exp.get_optimizer(self.args.batch_size)

    def test_module_creation(self):
        """Test that LightningModule can be created."""
        lit_module = YOLOXLitModule(
            model=self.model,
            optimizer=self.optimizer,
            exp=self.exp,
            args=self.args,
        )
        self.assertIsNotNone(lit_module)
        self.assertTrue(lit_module.use_model_ema)

    def test_module_forward(self):
        """Test forward pass through the module."""
        lit_module = YOLOXLitModule(
            model=self.model,
            optimizer=self.optimizer,
            exp=self.exp,
            args=self.args,
        )
        x = torch.randn(2, 3, 416, 416)
        output = lit_module(x)
        self.assertIsNotNone(output)

    def test_configure_optimizers(self):
        """Test optimizer configuration."""
        lit_module = YOLOXLitModule(
            model=self.model,
            optimizer=self.optimizer,
            exp=self.exp,
            args=self.args,
        )
        # Mock trainer methods
        lit_module.trainer = MagicMock()
        lit_module.trainer.strategy = MagicMock()

        # This should return optimizer config
        opt_config = lit_module.configure_optimizers()
        self.assertIsNotNone(opt_config)
        self.assertIn("optimizer", opt_config)

    def test_ema_model_created(self):
        """Test that EMA model is created when enabled."""
        lit_module = YOLOXLitModule(
            model=self.model,
            optimizer=self.optimizer,
            exp=self.exp,
            args=self.args,
        )
        self.assertIsNotNone(lit_module.ema_model)
        self.assertTrue(lit_module.use_model_ema)

    def test_ema_model_not_created_when_disabled(self):
        """Test that EMA model is not created when disabled."""
        self.exp.ema = False
        lit_module = YOLOXLitModule(
            model=self.model,
            optimizer=self.optimizer,
            exp=self.exp,
            args=self.args,
        )
        self.assertIsNone(lit_module.ema_model)
        self.assertFalse(lit_module.use_model_ema)

    def test_get_model_for_inference(self):
        """Test getting model for inference."""
        lit_module = YOLOXLitModule(
            model=self.model,
            optimizer=self.optimizer,
            exp=self.exp,
            args=self.args,
        )
        inference_model = lit_module.get_model_for_inference()
        self.assertIsNotNone(inference_model)

    def test_training_step_accepts_four_item_batch(self):
        """Training step should support YOLOX 4-item batches."""
        lit_module = YOLOXLitModule(
            model=self.model,
            optimizer=self.optimizer,
            exp=self.exp,
            args=self.args,
        )
        lit_module.log = MagicMock()
        inps = torch.randn(2, 3, 32, 32)
        targets = torch.randn(2, 10, 5)
        batch = (inps, targets, ("img_info",), torch.tensor([1, 2]))
        loss = lit_module.training_step(batch, 0)
        self.assertIsNotNone(loss)
        self.assertTrue(torch.is_tensor(loss))

    def test_ema_updated_once_via_callback(self):
        """EMA update should happen in callback only once per batch."""
        lit_module = YOLOXLitModule(
            model=self.model,
            optimizer=self.optimizer,
            exp=self.exp,
            args=self.args,
        )
        lit_module.log = MagicMock()
        lit_module.ema_model.update = MagicMock()

        batch = (
            torch.randn(2, 3, 32, 32),
            torch.randn(2, 10, 5),
            ("img_info",),
            torch.tensor([1, 2]),
        )
        _ = lit_module.training_step(batch, 0)
        lit_module.ema_model.update.assert_not_called()

        cb = YOLOXEMACallback()
        cb.on_train_batch_end(MagicMock(), lit_module, None, batch, 0)
        lit_module.ema_model.update.assert_called_once()


class TestLightningTrainerBuilder(unittest.TestCase):
    """Test LightningTrainerBuilder functionality."""

    def setUp(self):
        """Set up test fixtures."""
        self.exp = MockExp()
        self.args = MockArgs()

    def test_builder_creation(self):
        """Test that builder can be created."""
        from yolox.core.lightning_trainer import LightningTrainerBuilder

        builder = LightningTrainerBuilder(self.exp, self.args)
        self.assertIsNotNone(builder)

    def test_trainer_kwargs(self):
        """Test that trainer kwargs are generated correctly."""
        from yolox.core.lightning_trainer import LightningTrainerBuilder

        builder = LightningTrainerBuilder(self.exp, self.args)
        # Test callback setup
        builder._setup_callbacks(tempfile.gettempdir())
        self.assertGreater(len(builder.callbacks), 0)


class TestLightningCallbacks(unittest.TestCase):
    """Targeted callback tests for training correctness."""

    def setUp(self):
        self.exp = MockExp()
        self.args = MockArgs()
        self.model = self.exp.get_model()
        self.optimizer = self.exp.get_optimizer(self.args.batch_size)
        self.module = YOLOXLitModule(
            model=self.model,
            optimizer=self.optimizer,
            exp=self.exp,
            args=self.args,
        )
        self.module.log = MagicMock()

    def test_validation_callback_uses_exp_eval(self):
        cb = YOLOXValidationCallback(self.exp, self.exp.get_evaluator())
        trainer = MagicMock()
        trainer.current_epoch = 0
        trainer.world_size = 1
        cb.on_train_epoch_end(trainer, self.module)
        self.assertGreaterEqual(self.module.log.call_count, 2)
        self.assertEqual(self.module.best_ap, 0.5)

    def test_checkpoint_callback_saves_best_and_latest(self):
        td = os.path.join(os.getcwd(), "tests")
        cb = YOLOXCheckpointCallback(
            dirpath=td,
            exp=self.exp,
            args=self.args,
            save_best=True,
            save_last=True,
            save_hist=False,
        )
        trainer = MagicMock()
        trainer.current_epoch = 2
        self.module.best_ap = 0.7
        self.module.optimizers = MagicMock(return_value=self.optimizer)

        saved_calls = []

        def _fake_save(payload, path):
            saved_calls.append((payload, path))

        with patch("yolox.core.lightning_callbacks.torch.save", side_effect=_fake_save):
            cb.on_train_epoch_end(trainer, self.module)

        saved_paths = [p for _, p in saved_calls]
        self.assertTrue(any(p.endswith("best_ckpt.pth") for p in saved_paths))
        self.assertTrue(any(p.endswith("latest_ckpt.pth") for p in saved_paths))
        latest_payload = [pl for pl, p in saved_calls if p.endswith("latest_ckpt.pth")][0]
        self.assertIn("model", latest_payload)
        self.assertIn("optimizer", latest_payload)
        self.assertEqual(latest_payload["start_epoch"], 3)
        self.assertEqual(latest_payload["best_ap"], 0.7)


class TestExpAdapter(unittest.TestCase):
    """Test LightningExpAdapter functionality."""

    def setUp(self):
        """Set up test fixtures."""
        self.exp = MockExp()

    def test_adapter_creation(self):
        """Test that adapter can be created."""
        from yolox.exp.lightning_exp_adapter import LightningExpAdapter

        adapter = LightningExpAdapter(self.exp)
        self.assertIsNotNone(adapter)

    def test_adapter_delegates_attributes(self):
        """Test that adapter properly delegates to wrapped exp."""
        from yolox.exp.lightning_exp_adapter import LightningExpAdapter

        adapter = LightningExpAdapter(self.exp)
        self.assertEqual(adapter.ema, self.exp.ema)
        self.assertEqual(adapter.no_aug_epochs, self.exp.no_aug_epochs)


class TestLightningRunner(unittest.TestCase):
    """Runner-level behavior tests."""

    def test_runner_uses_dataloader_object_directly(self):
        from yolox.core.lightning_runner import run_lightning_training

        exp = MockExp()
        args = MockArgs()

        fake_trainer = MagicMock()
        fake_trainer.fit_loop.epoch_progress.current.completed = 0
        fake_builder = MagicMock()
        fake_builder.build_trainer.return_value = fake_trainer
        fake_loader = MagicMock()
        exp.get_data_loader = MagicMock(return_value=fake_loader)

        with patch("yolox.core.lightning_trainer.LightningTrainerBuilder", return_value=fake_builder):
            run_lightning_training(exp, args)

        fake_trainer.fit.assert_called_once()
        _, kwargs = fake_trainer.fit.call_args
        self.assertIs(kwargs["train_dataloaders"], fake_loader)

    def test_runner_resume_wires_no_aug_from_start_epoch(self):
        from yolox.core.lightning_runner import run_lightning_training

        exp = MockExp()
        args = MockArgs()
        args.resume = True
        model = exp.get_model()
        optimizer = exp.get_optimizer(args.batch_size)
        args.ckpt = "resume_dummy.pth"

        fake_trainer = MagicMock()
        fake_trainer.fit_loop.epoch_progress.current.completed = 0
        fake_builder = MagicMock()
        fake_builder.build_trainer.return_value = fake_trainer

        ckpt = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "start_epoch": 8,
            "best_ap": 0.9,
        }
        with patch("yolox.core.lightning_runner.torch.load", return_value=ckpt):
            with patch("yolox.core.lightning_trainer.LightningTrainerBuilder", return_value=fake_builder):
                run_lightning_training(exp, args)

        self.assertTrue(exp.last_no_aug)
        self.assertEqual(fake_trainer.fit_loop.epoch_progress.current.completed, 8)


if __name__ == "__main__":
    unittest.main()
