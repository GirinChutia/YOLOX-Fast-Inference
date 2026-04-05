#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# Copyright (c) Megvii, Inc. and its affiliates.

import argparse
import os
from loguru import logger

import torch
from torch import nn

from yolox.exp import get_exp
from yolox.models.network_blocks import SiLU
from yolox.utils import replace_module


class End2EndONNXWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        outputs = self.model(x)
        boxes = outputs[..., :4]
        obj_conf = outputs[..., 4:5]
        cls_conf = outputs[..., 5:]
        scores = obj_conf * cls_conf

        boxes_xyxy = torch.empty_like(boxes)
        boxes_xyxy[..., 0] = boxes[..., 0] - boxes[..., 2] / 2
        boxes_xyxy[..., 1] = boxes[..., 1] - boxes[..., 3] / 2
        boxes_xyxy[..., 2] = boxes[..., 0] + boxes[..., 2] / 2
        boxes_xyxy[..., 3] = boxes[..., 1] + boxes[..., 3] / 2
        return boxes_xyxy, scores


def make_parser():
    parser = argparse.ArgumentParser("YOLOX onnx deploy")
    parser.add_argument(
        "--output-name", type=str, default="yolox.onnx", help="output name of models"
    )
    parser.add_argument(
        "--input", default="images", type=str, help="input node name of onnx model"
    )
    parser.add_argument(
        "--output", default="output", type=str, help="output node name of onnx model"
    )
    parser.add_argument(
        "-o", "--opset", default=11, type=int, help="onnx opset version"
    )
    parser.add_argument("--batch-size", type=int, default=1, help="batch size")
    parser.add_argument(
        "--dynamic", action="store_true", help="whether the input shape should be dynamic or not"
    )
    parser.add_argument("--no-onnxsim", action="store_true", help="use onnxsim or not")
    parser.add_argument(
        "-f",
        "--exp_file",
        default=None,
        type=str,
        help="experiment description file",
    )
    parser.add_argument("-expn", "--experiment-name", type=str, default=None)
    parser.add_argument("-n", "--name", type=str, default=None, help="model name")
    parser.add_argument("-c", "--ckpt", default=None, type=str, help="ckpt path")
    parser.add_argument(
        "--decode_in_inference",
        action="store_true",
        help="decode in inference or not",
    )
    parser.add_argument(
        "--end2end",
        action="store_true",
        help="Export decoded boxes and per-class scores as separate outputs.",
    )
    parser.add_argument(
        "opts",
        help="Modify config options using the command-line",
        default=None,
        nargs=argparse.REMAINDER,
    )

    return parser


def get_dynamic_axes(args):
    if not args.dynamic:
        return None
    dynamic_axes = {args.input: {0: "batch"}}
    if args.end2end:
        dynamic_axes["boxes"] = {0: "batch"}
        dynamic_axes["scores"] = {0: "batch"}
    else:
        dynamic_axes[args.output] = {0: "batch"}
    return dynamic_axes


@logger.catch
def main():
    args = make_parser().parse_args()
    logger.info("args value: {}", args)
    exp = get_exp(args.exp_file, args.name)
    exp.merge(args.opts)

    if not args.experiment_name:
        args.experiment_name = exp.exp_name

    model = exp.get_model()
    if args.ckpt is None:
        file_name = os.path.join(exp.output_dir, args.experiment_name)
        ckpt_file = os.path.join(file_name, "best_ckpt.pth")
    else:
        ckpt_file = args.ckpt

    ckpt = torch.load(ckpt_file, map_location="cpu")

    model.eval()
    if "model" in ckpt:
        ckpt = ckpt["model"]
    model.load_state_dict(ckpt)
    model = replace_module(model, nn.SiLU, SiLU)
    model.head.decode_in_inference = args.decode_in_inference or args.end2end

    export_model = End2EndONNXWrapper(model) if args.end2end else model

    logger.info("loading checkpoint done.")
    dummy_input = torch.randn(args.batch_size, 3, exp.test_size[0], exp.test_size[1])

    output_names = ["boxes", "scores"] if args.end2end else [args.output]
    torch.onnx._export(
        export_model,
        dummy_input,
        args.output_name,
        input_names=[args.input],
        output_names=output_names,
        dynamic_axes=get_dynamic_axes(args),
        opset_version=args.opset,
    )
    logger.info("generated onnx model named {}", args.output_name)

    if not args.no_onnxsim:
        import onnx
        from onnxsim import simplify

        onnx_model = onnx.load(args.output_name)
        model_simp, check = simplify(onnx_model)
        assert check, "Simplified ONNX model could not be validated"
        onnx.save(model_simp, args.output_name)
        logger.info("generated simplified onnx model named {}", args.output_name)


if __name__ == "__main__":
    main()
