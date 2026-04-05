#!/usr/bin/env python3
# Copyright (c) Megvii Inc. and its affiliates.

"""
Command-line interface for YOLOX training with PyTorch Lightning.

This is the main entry point for training YOLOX models using PyTorch Lightning.
Usage:
    python tools/lightning_train.py -n yolox_s -d 1 -b 128 --fp16
"""

if __name__ == "__main__":
    from yolox.core.lightning_runner import main

    main()
