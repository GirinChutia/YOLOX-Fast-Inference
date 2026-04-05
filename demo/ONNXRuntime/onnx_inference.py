#!/usr/bin/env python3
# Copyright (c) Megvii, Inc. and its affiliates.

import argparse
import os
import time

import cv2
import numpy as np
import onnxruntime
import torch

from yolox.data.data_augment import preproc as preprocess
from yolox.data.datasets import COCO_CLASSES
from yolox.utils import mkdir, multiclass_nms, demo_postprocess, vis


def make_parser():
    parser = argparse.ArgumentParser("onnxruntime inference sample")
    parser.add_argument(
        "-m",
        "--model",
        type=str,
        default="yolox.onnx",
        help="Input your onnx model.",
    )
    parser.add_argument(
        "-i",
        "--image_path",
        type=str,
        default="test_image.png",
        help="Path to your input image.",
    )
    parser.add_argument(
        "-o",
        "--output_dir",
        type=str,
        default="demo_output",
        help="Path to your output directory.",
    )
    parser.add_argument(
        "-s",
        "--score_thr",
        type=float,
        default=0.3,
        help="Score threshould to filter the result.",
    )
    parser.add_argument(
        "--input_shape",
        type=str,
        default="640,640",
        help="Specify an input shape for inference.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "gpu"],
        help="Execution provider target.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help="Warmup iterations before timing inference.",
    )
    parser.add_argument(
        "--end2end",
        action="store_true",
        help="Model outputs boxes and scores directly.",
    )
    return parser


def make_session(model_path, device):
    session_options = onnxruntime.SessionOptions()
    session_options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
    session_options.enable_mem_pattern = True
    session_options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL

    providers = ["CPUExecutionProvider"]
    if device == "gpu":
        providers = [("CUDAExecutionProvider", {"cudnn_conv_use_max_workspace": "1"}), "CPUExecutionProvider"]

    return onnxruntime.InferenceSession(
        model_path,
        sess_options=session_options,
        providers=providers,
    )


def run_session(session, img, device):
    input_name = session.get_inputs()[0].name
    if device != "gpu":
        return session.run(None, {input_name: img[None, :, :, :]})

    io_binding = session.io_binding()
    input_tensor = torch.from_numpy(img[None, :, :, :]).cuda()
    io_binding.bind_input(
        name=input_name,
        device_type="cuda",
        device_id=0,
        element_type=np.float32,
        shape=tuple(input_tensor.shape),
        buffer_ptr=input_tensor.data_ptr(),
    )
    output_names = [output.name for output in session.get_outputs()]
    for output_name in output_names:
        io_binding.bind_output(output_name, "cuda")

    session.run_with_iobinding(io_binding)
    outputs = [torch.tensor(output.numpy()) for output in io_binding.copy_outputs_to_cpu()]
    return [output.numpy() for output in outputs]


def decode_outputs(output, input_shape, ratio, score_thr, end2end):
    if end2end:
        boxes_xyxy, scores = output
        boxes_xyxy = boxes_xyxy[0] / ratio
        scores = scores[0]
        dets = multiclass_nms(boxes_xyxy, scores, nms_thr=0.45, score_thr=0.1)
    else:
        predictions = demo_postprocess(output[0], input_shape)[0]

        boxes = predictions[:, :4]
        scores = predictions[:, 4:5] * predictions[:, 5:]

        boxes_xyxy = np.ones_like(boxes)
        boxes_xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.0
        boxes_xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.0
        boxes_xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2.0
        boxes_xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2.0
        boxes_xyxy /= ratio
        dets = multiclass_nms(boxes_xyxy, scores, nms_thr=0.45, score_thr=0.1)

    if dets is None:
        return None, None, None
    final_boxes, final_scores, final_cls_inds = dets[:, :4], dets[:, 4], dets[:, 5]
    keep = final_scores >= score_thr
    return final_boxes[keep], final_scores[keep], final_cls_inds[keep]


if __name__ == "__main__":
    args = make_parser().parse_args()

    input_shape = tuple(map(int, args.input_shape.split(",")))
    origin_img = cv2.imread(args.image_path)
    img, ratio = preprocess(origin_img, input_shape)

    session = make_session(args.model, args.device)
    for _ in range(max(args.warmup, 0)):
        run_session(session, img, args.device)

    start = time.time()
    output = run_session(session, img, args.device)
    infer_time = time.time() - start

    final_boxes, final_scores, final_cls_inds = decode_outputs(
        output, input_shape, ratio, args.score_thr, args.end2end
    )
    if final_boxes is not None:
        origin_img = vis(
            origin_img,
            final_boxes,
            final_scores,
            final_cls_inds,
            conf=args.score_thr,
            class_names=COCO_CLASSES,
        )

    mkdir(args.output_dir)
    output_path = os.path.join(args.output_dir, os.path.basename(args.image_path))
    cv2.imwrite(output_path, origin_img)
    print("Inference time: {:.4f}s".format(infer_time))
