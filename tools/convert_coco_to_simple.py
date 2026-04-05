#!/usr/bin/env python3
"""Convert standard COCO layout into the simplified YOLOX layout."""

import argparse
import json
import os
import shutil
from pathlib import Path


DEFAULT_SPLITS = (
    ("train2017", "instances_train2017.json", "train.json"),
    ("val2017", "instances_val2017.json", "val.json"),
    ("test2017", "instances_test2017.json", "test.json"),
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert a standard COCO dataset into the simplified YOLOX layout."
    )
    parser.add_argument("source", help="Path to the standard COCO dataset root")
    parser.add_argument("output", help="Path to the simplified dataset root to create")
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=["train", "val", "test"],
        default=["train", "val"],
        help="Dataset splits to convert",
    )
    parser.add_argument(
        "--link-mode",
        choices=["auto", "symlink", "hardlink", "copy"],
        default="auto",
        help="How to expose images in the simplified layout",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Remove an existing output directory before conversion",
    )
    return parser.parse_args()


def ensure_output_dir(output_dir: Path, overwrite: bool) -> None:
    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output directory '{output_dir}' already exists. Use --overwrite to replace it."
            )
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


def load_annotations(annotation_path: Path):
    with annotation_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def dump_annotations(annotation_data, output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(annotation_data, handle)


def _try_symlink(src: Path, dst: Path) -> bool:
    try:
        os.symlink(src, dst)
        return True
    except OSError:
        return False


def _try_hardlink(src: Path, dst: Path) -> bool:
    try:
        os.link(src, dst)
        return True
    except OSError:
        return False


def materialize_image(src: Path, dst: Path, link_mode: str) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return "existing"

    if link_mode == "symlink":
        if _try_symlink(src, dst):
            return "symlink"
        raise OSError(f"Failed to create symlink for '{src}'")

    if link_mode == "hardlink":
        if _try_hardlink(src, dst):
            return "hardlink"
        raise OSError(f"Failed to create hardlink for '{src}'")

    if link_mode == "copy":
        shutil.copy2(src, dst)
        return "copy"

    if _try_symlink(src, dst):
        return "symlink"
    if _try_hardlink(src, dst):
        return "hardlink"

    shutil.copy2(src, dst)
    return "copy"


def convert_split(
    source_root: Path,
    output_root: Path,
    image_dir_name: str,
    annotation_name: str,
    output_json_name: str,
    link_mode: str,
):
    annotation_path = source_root / "annotations" / annotation_name
    if not annotation_path.exists():
        raise FileNotFoundError(f"Missing annotation file: {annotation_path}")

    image_root = source_root / image_dir_name
    if not image_root.exists():
        raise FileNotFoundError(f"Missing image directory: {image_root}")

    annotation_data = load_annotations(annotation_path)
    images_output_root = output_root / "images" / image_dir_name
    materialized_modes = set()

    for image in annotation_data.get("images", []):
        file_name = image["file_name"]
        src_image = image_root / file_name
        if not src_image.exists():
            raise FileNotFoundError(f"Missing image referenced by {annotation_name}: {src_image}")

        dst_image = images_output_root / file_name
        materialized_modes.add(materialize_image(src_image, dst_image, link_mode))
        image["file_name"] = str(Path(image_dir_name) / file_name).replace("\\", "/")

    dump_annotations(annotation_data, output_root / output_json_name)
    return materialized_modes


def convert_dataset(source_root: Path, output_root: Path, splits, link_mode: str, overwrite: bool):
    ensure_output_dir(output_root, overwrite=overwrite)
    images_root = output_root / "images"
    images_root.mkdir(parents=True, exist_ok=True)

    split_map = {
        "train": DEFAULT_SPLITS[0],
        "val": DEFAULT_SPLITS[1],
        "test": DEFAULT_SPLITS[2],
    }
    materialized_modes = set()

    for split in splits:
        image_dir_name, annotation_name, output_json_name = split_map[split]
        materialized_modes.update(
            convert_split(
                source_root=source_root,
                output_root=output_root,
                image_dir_name=image_dir_name,
                annotation_name=annotation_name,
                output_json_name=output_json_name,
                link_mode=link_mode,
            )
        )

    return sorted(materialized_modes)


def main():
    args = parse_args()
    modes = convert_dataset(
        source_root=Path(args.source),
        output_root=Path(args.output),
        splits=args.splits,
        link_mode=args.link_mode,
        overwrite=args.overwrite,
    )
    mode_summary = ", ".join(modes) if modes else "none"
    print(f"Created simplified dataset at '{args.output}' using: {mode_summary}")


if __name__ == "__main__":
    main()
