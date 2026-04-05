#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# Copyright (c) Megvii, Inc. and its affiliates.

import argparse
import os
import shutil
import tempfile
from glob import glob
from loguru import logger

import cv2
import numpy as np
import tensorrt as trt
import torch

from yolox.data.data_augment import preproc
from yolox.exp import get_exp
from yolox.models.network_blocks import SiLU
from yolox.utils import replace_module


def parse_shape(value):
    shape = value.replace("x", ",").split(",")
    shape = [int(v) for v in shape if v]
    if len(shape) != 4:
        raise argparse.ArgumentTypeError("shape must contain 4 integers, e.g. 1,3,640,640")
    return tuple(shape)


def get_image_list(path):
    patterns = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]
    images = []
    for pattern in patterns:
        images.extend(glob(os.path.join(path, "**", pattern), recursive=True))
    return sorted(images)


class ImageEntropyCalibrator(trt.IInt8EntropyCalibrator2):
    def __init__(self, image_paths, input_shape, cache_file, batch_size):
        super().__init__()
        self.image_paths = image_paths
        self.input_shape = input_shape
        self.cache_file = cache_file
        self.batch_size = batch_size
        self.index = 0
        self.device_input = torch.empty(*input_shape, device="cuda", dtype=torch.float32)

    def get_batch_size(self):
        return self.batch_size

    def get_batch(self, names):
        if self.index >= len(self.image_paths):
            return None
        batch_paths = self.image_paths[self.index:self.index + self.batch_size]
        if len(batch_paths) < self.batch_size:
            return None

        batch = []
        for image_path in batch_paths:
            image = cv2.imread(image_path)
            if image is None:
                continue
            processed, _ = preproc(image, self.input_shape[-2:])
            batch.append(processed)

        if len(batch) != self.batch_size:
            return None

        batch_tensor = torch.from_numpy(np.stack(batch)).cuda()
        self.device_input.copy_(batch_tensor)
        self.index += self.batch_size
        return [int(self.device_input.data_ptr())]

    def read_calibration_cache(self):
        if os.path.exists(self.cache_file):
            with open(self.cache_file, "rb") as cache:
                logger.info("Using existing TensorRT calibration cache: {}", self.cache_file)
                return cache.read()
        return None

    def write_calibration_cache(self, cache):
        with open(self.cache_file, "wb") as cache_file:
            cache_file.write(cache)


def export_onnx_model(exp, args, output_path):
    import torch.onnx

    model = exp.get_model()
    ckpt_file = args.ckpt or os.path.join(exp.output_dir, args.experiment_name, "best_ckpt.pth")
    ckpt = torch.load(ckpt_file, map_location="cpu")
    if "model" in ckpt:
        ckpt = ckpt["model"]
    model.load_state_dict(ckpt)
    model.eval()
    model = replace_module(model, torch.nn.SiLU, SiLU)
    model.head.decode_in_inference = args.end2end

    if args.end2end:
        class End2EndWrapper(torch.nn.Module):
            def __init__(self, wrapped):
                super().__init__()
                self.wrapped = wrapped

            def forward(self, x):
                outputs = self.wrapped(x)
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

        model = End2EndWrapper(model)
        output_names = ["boxes", "scores"]
    else:
        output_names = ["output"]

    dummy_input = torch.randn(*args.opt_shape)
    torch.onnx._export(
        model,
        dummy_input,
        output_path,
        input_names=["images"],
        output_names=output_names,
        opset_version=args.opset,
        dynamic_axes={"images": {0: "batch"}, **{name: {0: "batch"} for name in output_names}},
    )

    if not args.no_onnxsim:
        import onnx
        from onnxsim import simplify

        onnx_model = onnx.load(output_path)
        model_simp, check = simplify(onnx_model)
        assert check, "Simplified ONNX model could not be validated"
        onnx.save(model_simp, output_path)


def set_workspace(config, workspace_gib):
    workspace_size = int(workspace_gib * (1 << 30))
    if hasattr(config, "set_memory_pool_limit"):
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_size)
    else:
        config.max_workspace_size = workspace_size


def add_efficient_nms(network, args):
    registry = trt.get_plugin_registry()
    creator = registry.get_plugin_creator("EfficientNMS_TRT", "1", "")
    if creator is None:
        logger.warning("TensorRT NMS plugin was not found. Engine will keep decoded boxes/scores outputs.")
        return

    boxes = network.get_output(0)
    scores = network.get_output(1)

    fields = [
        trt.PluginField("background_class", torch.tensor([-1], dtype=torch.int32).numpy(), trt.PluginFieldType.INT32),
        trt.PluginField("score_threshold", torch.tensor([args.score_thr], dtype=torch.float32).numpy(), trt.PluginFieldType.FLOAT32),
        trt.PluginField("iou_threshold", torch.tensor([args.nms_thr], dtype=torch.float32).numpy(), trt.PluginFieldType.FLOAT32),
        trt.PluginField("max_output_boxes", torch.tensor([args.max_output_boxes], dtype=torch.int32).numpy(), trt.PluginFieldType.INT32),
        trt.PluginField("box_coding", torch.tensor([0], dtype=torch.int32).numpy(), trt.PluginFieldType.INT32),
    ]
    fields.extend(
        [
            trt.PluginField("score_activation", torch.tensor([0], dtype=torch.int32).numpy(), trt.PluginFieldType.INT32),
            trt.PluginField("class_agnostic", torch.tensor([0], dtype=torch.int32).numpy(), trt.PluginFieldType.INT32),
        ]
    )
    try:
        plugin = creator.create_plugin("nms", trt.PluginFieldCollection(fields))
    except Exception as exc:
        logger.warning("Failed to create EfficientNMS plugin: {}", exc)
        return
    layer = network.add_plugin_v2([boxes, scores], plugin)
    if layer is None:
        logger.warning("Failed to add TensorRT NMS plugin. Keeping decoded boxes/scores outputs.")
        return

    while network.num_outputs:
        network.unmark_output(network.get_output(0))
    for index in range(layer.num_outputs):
        output = layer.get_output(index)
        output.name = ("num_dets", "det_boxes", "det_scores", "det_classes")[index]
        network.mark_output(output)


def build_engine(onnx_path, engine_path, args):
    trt_logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(trt_logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, trt_logger)
    config = builder.create_builder_config()
    set_workspace(config, args.workspace)

    if args.fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    if args.int8:
        if not builder.platform_has_fast_int8:
            raise RuntimeError("TensorRT INT8 is not supported on this platform.")
        if not args.calib_data:
            raise ValueError("--int8 requires --calib-data")
        config.set_flag(trt.BuilderFlag.INT8)
        image_paths = get_image_list(args.calib_data)
        if len(image_paths) < args.opt_shape[0]:
            raise ValueError("Calibration data must contain at least one full batch of images.")
        config.int8_calibrator = ImageEntropyCalibrator(
            image_paths,
            args.opt_shape,
            args.calib_cache,
            args.opt_shape[0],
        )

    with open(onnx_path, "rb") as model:
        if not parser.parse(model.read()):
            for idx in range(parser.num_errors):
                logger.error(parser.get_error(idx))
            raise RuntimeError("Failed to parse ONNX model for TensorRT.")

    profile = builder.create_optimization_profile()
    input_name = network.get_input(0).name
    profile.set_shape(input_name, args.min_shape, args.opt_shape, args.max_shape)
    config.add_optimization_profile(profile)

    if args.end2end:
        add_efficient_nms(network, args)

    if hasattr(builder, "build_serialized_network"):
        serialized_engine = builder.build_serialized_network(network, config)
    else:
        engine = builder.build_engine(network, config)
        serialized_engine = engine.serialize()

    if serialized_engine is None:
        raise RuntimeError("TensorRT engine build failed.")

    with open(engine_path, "wb") as engine_file:
        engine_file.write(serialized_engine)
    logger.info("TensorRT engine saved to {}", engine_path)


def legacy_torch2trt(exp, args):
    from torch2trt import torch2trt

    model = exp.get_model()
    file_name = os.path.join(exp.output_dir, args.experiment_name)
    ckpt_file = args.ckpt or os.path.join(file_name, "best_ckpt.pth")
    ckpt = torch.load(ckpt_file, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model.eval()
    model.cuda()
    model.head.decode_in_inference = False
    x = torch.ones(*args.opt_shape).cuda()
    if args.int8:
        logger.warning("Legacy torch2trt export does not wire PTQ calibration in this script. Building FP16/FP32 legacy weights instead.")

    model_trt = torch2trt(
        model,
        [x],
        fp16_mode=args.fp16,
        int8_mode=False,
        log_level=trt.Logger.INFO,
        max_workspace_size=int(args.workspace * (1 << 30)),
        max_batch_size=args.opt_shape[0],
    )

    state_dict_path = os.path.join(file_name, "model_trt.pth")
    torch.save(model_trt.state_dict(), state_dict_path)
    logger.info("Legacy torch2trt weights saved to {}", state_dict_path)

    engine_file = args.output_engine or os.path.join(file_name, "model_trt.engine")
    with open(engine_file, "wb") as f:
        f.write(model_trt.engine.serialize())

    engine_file_demo = os.path.join("demo", "TensorRT", "cpp", "model_trt.engine")
    shutil.copyfile(engine_file, engine_file_demo)
    logger.info("Converted TensorRT model engine file is saved for C++ inference.")


def make_parser():
    parser = argparse.ArgumentParser("YOLOX TensorRT deploy")
    parser.add_argument("-expn", "--experiment-name", type=str, default=None)
    parser.add_argument("-n", "--name", type=str, default=None, help="model name")
    parser.add_argument(
        "-f",
        "--exp_file",
        default=None,
        type=str,
        help="please input your experiment description file",
    )
    parser.add_argument("-c", "--ckpt", default=None, type=str, help="ckpt path")
    parser.add_argument("--onnx", default=None, type=str, help="existing ONNX model path")
    parser.add_argument("--output-engine", default=None, type=str, help="output TensorRT engine path")
    parser.add_argument("--opset", default=13, type=int, help="ONNX opset version")
    parser.add_argument("--no-onnxsim", action="store_true", help="skip onnx simplification")
    parser.add_argument("-w", "--workspace", type=float, default=4, help="workspace size in GiB")
    parser.add_argument("--fp16", action="store_true", help="enable FP16 engine build")
    parser.add_argument("--int8", action="store_true", help="enable INT8 PTQ engine build")
    parser.add_argument("--calib-data", default=None, type=str, help="directory with representative calibration images")
    parser.add_argument("--calib-cache", default="calibration.cache", type=str, help="path to TensorRT calibration cache")
    parser.add_argument("--min-shape", default="1,3,640,640", type=parse_shape, help="minimum optimization profile shape")
    parser.add_argument("--opt-shape", default="1,3,640,640", type=parse_shape, help="optimal optimization profile shape")
    parser.add_argument("--max-shape", default="1,3,640,640", type=parse_shape, help="maximum optimization profile shape")
    parser.add_argument("--end2end", action="store_true", help="export decoded boxes/scores and attach TensorRT NMS plugin when available")
    parser.add_argument("--score-thr", default=0.25, type=float, help="score threshold for TensorRT NMS plugin")
    parser.add_argument("--nms-thr", default=0.45, type=float, help="IoU threshold for TensorRT NMS plugin")
    parser.add_argument("--max-output-boxes", default=100, type=int, help="maximum number of detections to keep")
    parser.add_argument("--legacy-torch2trt", action="store_true", help="also build legacy torch2trt weights for tools/demo.py --trt")
    return parser


@logger.catch
@torch.no_grad()
def main():
    args = make_parser().parse_args()
    exp = get_exp(args.exp_file, args.name)
    if not args.experiment_name:
        args.experiment_name = exp.exp_name

    file_name = os.path.join(exp.output_dir, args.experiment_name)
    os.makedirs(file_name, exist_ok=True)
    engine_path = args.output_engine or os.path.join(file_name, "model_trt.engine")

    temp_dir = None
    onnx_path = args.onnx
    if onnx_path is None:
        temp_dir = tempfile.mkdtemp(prefix="yolox_trt_")
        onnx_path = os.path.join(temp_dir, "yolox.onnx")
        logger.info("Exporting ONNX model to {}", onnx_path)
        export_onnx_model(exp, args, onnx_path)

    build_engine(onnx_path, engine_path, args)

    if args.legacy_torch2trt:
        legacy_torch2trt(exp, args)

    if temp_dir is not None:
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
