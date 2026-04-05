#!/usr/bin/env python3

import json
import os
import shutil
import unittest
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from tools.convert_coco_to_simple import convert_dataset
from yolox.data.datasets.coco import COCODataset
from yolox.exp.yolox_base import Exp


@contextmanager
def _workspace_tempdir():
    base_dir = Path(os.getcwd()) / "tests" / "_tmp"
    tmpdir = base_dir / f"case_{uuid4().hex}"
    tmpdir.mkdir(parents=True, exist_ok=False)
    try:
        yield str(tmpdir)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _write_image(path: Path, color: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((12, 16, 3), color, dtype=np.uint8)
    cv2.imwrite(str(path), image)


def _build_coco_json(file_name: str, image_id: int = 1):
    return {
        "images": [
            {
                "id": image_id,
                "file_name": file_name,
                "width": 16,
                "height": 12,
            }
        ],
        "annotations": [
            {
                "id": image_id,
                "image_id": image_id,
                "category_id": 1,
                "bbox": [1, 2, 6, 4],
                "area": 24,
                "iscrowd": 0,
            }
        ],
        "categories": [{"id": 1, "name": "object"}],
    }


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle)


class TestCOCODatasetLayouts(unittest.TestCase):
    def test_standard_coco_layout_still_loads(self):
        with _workspace_tempdir() as tmpdir:
            root = Path(tmpdir)
            _write_image(root / "train2017" / "sample.jpg", 50)
            _write_json(
                root / "annotations" / "instances_train2017.json",
                _build_coco_json("sample.jpg"),
            )

            dataset = COCODataset(
                data_dir=str(root),
                json_file="instances_train2017.json",
                name="train2017",
                dataset_layout="standard_coco",
                img_size=(32, 32),
            )

            self.assertEqual(dataset.annotation_path, str(root / "annotations" / "instances_train2017.json"))
            self.assertEqual(dataset.images_dir, str(root / "train2017"))
            image = dataset.load_image(0)
            self.assertEqual(image.shape[:2], (12, 16))

    def test_simple_coco_layout_uses_root_json_and_shared_images(self):
        with _workspace_tempdir() as tmpdir:
            root = Path(tmpdir)
            _write_image(root / "images" / "shared.jpg", 100)
            _write_json(root / "train.json", _build_coco_json("shared.jpg"))
            _write_json(root / "val.json", _build_coco_json("shared.jpg", image_id=2))

            train_dataset = COCODataset(
                data_dir=str(root),
                json_file="train.json",
                name="images",
                dataset_layout="simple_coco",
                img_size=(32, 32),
            )
            val_dataset = COCODataset(
                data_dir=str(root),
                json_file="val.json",
                name="images",
                dataset_layout="simple_coco",
                img_size=(32, 32),
            )

            self.assertEqual(train_dataset.annotation_path, str(root / "train.json"))
            self.assertEqual(train_dataset.images_dir, str(root / "images"))
            self.assertEqual(train_dataset.load_image(0).shape[:2], (12, 16))
            self.assertEqual(val_dataset.load_image(0).shape[:2], (12, 16))

    def test_missing_image_raises_clear_error(self):
        with _workspace_tempdir() as tmpdir:
            root = Path(tmpdir)
            _write_json(root / "train.json", _build_coco_json("missing.jpg"))
            dataset = COCODataset(
                data_dir=str(root),
                json_file="train.json",
                name="images",
                dataset_layout="simple_coco",
                img_size=(32, 32),
            )

            with self.assertRaisesRegex(AssertionError, "file named"):
                dataset.load_image(0)


class TestExpDatasetLayout(unittest.TestCase):
    def test_default_exp_uses_standard_coco_layout(self):
        exp = Exp()
        self.assertEqual(exp.dataset_layout, "standard_coco")
        self.assertEqual(exp._get_dataset_split_name("train"), "train2017")
        self.assertEqual(exp._get_dataset_split_name("val"), "val2017")

    def test_simple_layout_exp_builds_train_and_eval_datasets(self):
        with _workspace_tempdir() as tmpdir:
            root = Path(tmpdir)
            _write_image(root / "images" / "train.jpg", 10)
            _write_image(root / "images" / "val.jpg", 20)
            _write_json(root / "train.json", _build_coco_json("train.jpg"))
            _write_json(root / "val.json", _build_coco_json("val.jpg", image_id=2))

            exp = Exp()
            exp.data_dir = str(root)
            exp.dataset_layout = "simple_coco"
            exp.train_ann = "train.json"
            exp.val_ann = "val.json"
            exp.input_size = (32, 32)
            exp.test_size = (32, 32)

            train_dataset = exp.get_dataset(cache=False)
            val_dataset = exp.get_eval_dataset()

            self.assertEqual(train_dataset.dataset_layout, "simple_coco")
            self.assertEqual(val_dataset.dataset_layout, "simple_coco")
            self.assertEqual(train_dataset.images_dir, str(root / "images"))
            self.assertEqual(val_dataset.images_dir, str(root / "images"))
            self.assertEqual(train_dataset.load_image(0).shape[:2], (12, 16))
            self.assertEqual(val_dataset.load_image(0).shape[:2], (12, 16))


class TestConvertCocoToSimple(unittest.TestCase):
    def test_converter_creates_simple_layout_and_rewrites_paths(self):
        with _workspace_tempdir() as tmpdir:
            workspace = Path(tmpdir)
            source = workspace / "source"
            output = workspace / "simple"

            _write_image(source / "train2017" / "train.jpg", 30)
            _write_image(source / "val2017" / "val.jpg", 60)
            _write_json(
                source / "annotations" / "instances_train2017.json",
                _build_coco_json("train.jpg"),
            )
            _write_json(
                source / "annotations" / "instances_val2017.json",
                _build_coco_json("val.jpg", image_id=2),
            )

            modes = convert_dataset(
                source_root=source,
                output_root=output,
                splits=["train", "val"],
                link_mode="copy",
                overwrite=False,
            )

            self.assertEqual(modes, ["copy"])
            self.assertTrue((output / "train.json").exists())
            self.assertTrue((output / "val.json").exists())
            self.assertTrue((output / "images" / "train2017" / "train.jpg").exists())
            self.assertTrue((output / "images" / "val2017" / "val.jpg").exists())

            with (output / "train.json").open("r", encoding="utf-8") as handle:
                train_json = json.load(handle)
            with (output / "val.json").open("r", encoding="utf-8") as handle:
                val_json = json.load(handle)

            self.assertEqual(train_json["images"][0]["file_name"], "train2017/train.jpg")
            self.assertEqual(val_json["images"][0]["file_name"], "val2017/val.jpg")

            dataset = COCODataset(
                data_dir=str(output),
                json_file="train.json",
                name="images",
                dataset_layout="simple_coco",
                img_size=(32, 32),
            )
            self.assertEqual(dataset.load_image(0).shape[:2], (12, 16))

    def test_converter_handles_duplicate_basenames_deterministically(self):
        with _workspace_tempdir() as tmpdir:
            workspace = Path(tmpdir)
            source = workspace / "source"
            output = workspace / "simple"

            _write_image(source / "train2017" / "dup.jpg", 30)
            _write_image(source / "val2017" / "dup.jpg", 60)
            _write_json(
                source / "annotations" / "instances_train2017.json",
                _build_coco_json("dup.jpg"),
            )
            _write_json(
                source / "annotations" / "instances_val2017.json",
                _build_coco_json("dup.jpg", image_id=2),
            )

            convert_dataset(
                source_root=source,
                output_root=output,
                splits=["train", "val"],
                link_mode="copy",
                overwrite=False,
            )

            self.assertTrue((output / "images" / "train2017" / "dup.jpg").exists())
            self.assertTrue((output / "images" / "val2017" / "dup.jpg").exists())

            with (output / "train.json").open("r", encoding="utf-8") as handle:
                train_json = json.load(handle)
            with (output / "val.json").open("r", encoding="utf-8") as handle:
                val_json = json.load(handle)

            self.assertEqual(train_json["images"][0]["file_name"], "train2017/dup.jpg")
            self.assertEqual(val_json["images"][0]["file_name"], "val2017/dup.jpg")


if __name__ == "__main__":
    unittest.main()
