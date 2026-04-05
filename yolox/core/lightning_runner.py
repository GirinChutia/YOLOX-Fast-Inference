#!/usr/bin/env python3
# Copyright (c) Megvii Inc. and its affiliates.

"""
PyTorch Lightning runner for YOLOX training.

CLI entry point for training YOLOX models using PyTorch Lightning.
"""

import os
import argparse

import torch
from loguru import logger

from yolox.core.launch import launch_lightning_trainer
from yolox.exp import get_exp
from yolox.utils import load_ckpt


def make_parser() -> argparse.ArgumentParser:
    """Create argument parser for Lightning training."""
    parser = argparse.ArgumentParser("YOLOX Lightning Trainer")

    # Experiment config
    parser.add_argument(
        "-n",
        "--name",
        type=str,
        default="yolox_s",
        help="model name (e.g., yolox_s, yolox_m, yolox_l)",
    )
    parser.add_argument(
        "-d",
        "--devices",
        type=int,
        default=1,
        help="number of GPU devices to use, or device indices (e.g., 0,1,2,3)",
    )
    parser.add_argument(
        "-b",
        "--batch-size",
        type=int,
        default=128,
        help="batch size per device",
    )
    parser.add_argument(
        "--fp16",
        dest="fp16",
        default=False,
        action="store_true",
        help="use mixed precision training (FP16)",
    )

    # Output and checkpoint
    parser.add_argument(
        "-c",
        "--ckpt",
        default=None,
        type=str,
        help="checkpoint path to load model weights from",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume training from checkpoint (load epoch info as well)",
    )
    parser.add_argument(
        "-e",
        "--exp-file",
        default=None,
        type=str,
        help="experiment description file path",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./YOLOX_outputs",
        help="output directory for logs and checkpoints",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default="train",
        help="experiment name (used for output directory)",
    )

    # Logger
    parser.add_argument(
        "--logger",
        type=str,
        default="tensorboard",
        choices=["tensorboard", "wandb", "mlflow"],
        help="which logger to use",
    )

    # Distributed training
    parser.add_argument(
        "--num-machines",
        type=int,
        default=1,
        help="number of machines for distributed training",
    )
    parser.add_argument(
        "--machine-rank",
        type=int,
        default=0,
        help="rank of this machine in distributed training",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="nccl",
        help="distributed backend (nccl or gloo)",
    )

    # Data and augmentation
    parser.add_argument(
        "--cache",
        type=str,
        default=None,
        choices=["ram", "disk"],
        help="cache images in ram or disk",
    )

    # Other options
    parser.add_argument(
        "--opts",
        nargs="+",
        default=[],
        help="options to override config (key value pairs)",
    )

    return parser


def run_lightning_training(exp, args):
    """
    Run Lightning training with YOLOX experiment config.
    
    Args:
        exp: BaseExp instance
        args: Training arguments
    """
    from yolox.core.lightning_trainer import LightningTrainerBuilder
    from yolox.core.lightning_module import YOLOXLitModule
    from yolox.utils import get_world_size

    # Get model and optimizer
    model = exp.get_model()
    optimizer = exp.get_optimizer(args.batch_size)
    start_epoch = 0

    # Restore weights/states if requested.
    if args.resume:
        if args.ckpt is None:
            ckpt_file = os.path.join(
                exp.output_dir, args.experiment_name, "checkpoints", "latest_ckpt.pth"
            )
        else:
            ckpt_file = args.ckpt
        logger.info(f"Resuming Lightning training from: {ckpt_file}")
        ckpt = torch.load(ckpt_file, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = int(ckpt.get("start_epoch", 0))
        best_ap = float(ckpt.get("best_ap", 0.0))
    elif args.ckpt is not None:
        logger.info(f"Loading checkpoint for fine tuning: {args.ckpt}")
        ckpt = torch.load(args.ckpt, map_location="cpu")
        model_state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model = load_ckpt(model, model_state)
        best_ap = 0.0
    else:
        best_ap = 0.0

    # Get evaluator
    is_distributed = get_world_size() > 1
    evaluator = exp.get_evaluator(
        batch_size=args.batch_size,
        is_distributed=is_distributed,
    )

    # Create Lightning module
    lit_module = YOLOXLitModule(
        model=model,
        optimizer=optimizer,
        exp=exp,
        args=args,
    )
    lit_module.current_epoch_start = start_epoch
    lit_module.best_ap = best_ap

    # Build Lightning trainer (pass evaluator)
    trainer_builder = LightningTrainerBuilder(exp, args, evaluator=evaluator)
    trainer = trainer_builder.build_trainer()

    # Get data loaders
    no_aug = start_epoch >= exp.max_epoch - exp.no_aug_epochs
    train_loader = exp.get_data_loader(
        batch_size=args.batch_size,
        is_distributed=is_distributed,
        no_aug=no_aug,
        cache_img=args.cache if args.cache else False,
    )

    # Start training
    logger.info("Starting Lightning training...")
    if start_epoch > 0:
        trainer.fit_loop.epoch_progress.current.completed = start_epoch
    trainer.fit(lit_module, train_dataloaders=train_loader)

    logger.info(f"Training complete! Best AP: {lit_module.best_ap:.4f}")


def main(args=None):
    """Main entry point for Lightning training."""
    if args is None:
        args = make_parser().parse_args()

    # Setup logging
    from yolox.utils import setup_logger

    log_dir = os.path.join(args.output_dir, args.experiment_name)
    os.makedirs(log_dir, exist_ok=True)
    setup_logger(
        log_dir,
        distributed_rank=0,
        filename="train_log_lightning.txt",
        mode="a",
    )

    logger.info("args: {}".format(args))

    # Get experiment config
    exp = get_exp(exp_file=args.exp_file, exp_name=args.name)

    # Merge CLI options
    if args.opts:
        exp.merge(args.opts)

    # Update paths
    exp.output_dir = args.output_dir

    logger.info("exp value:\n{}".format(exp))

    # Set batch size for experiment
    if not hasattr(args, "batch_size"):
        args.batch_size = 128

    # Run training with appropriate launcher
    if args.num_machines == 1:
        # Single machine, use run_lightning_training directly
        run_lightning_training(exp, args)
    else:
        # Multi-machine distributed training
        launch_lightning_trainer(
            exp,
            args,
            args.num_machines,
            args.machine_rank,
            args.backend,
        )


if __name__ == "__main__":
    main()
