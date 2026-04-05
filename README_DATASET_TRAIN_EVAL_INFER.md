# YOLOX Quick Guide: Dataset, Training, Evaluation, Inference

This is a practical, copy-paste friendly guide for this repo.

## 1. Environment Setup

Use your local `.venv` from repo root:

```powershell
.\.venv\Scripts\python.exe -m pip install -e .
```

If you evaluate on COCO format datasets, make sure `pycocotools` is installed in `.venv`.

## 2. Dataset Preparation

YOLOX supports COCO and VOC. COCO format is the easiest path for custom data.

### 2.1 Recommended Simplified COCO Folder Layout

```text
YOLOX/
  datasets/
    my_dataset/
      images/
        train2017/
          0000001.jpg
          ...
        val2017/
          0001001.jpg
          ...
      train.json
      val.json
      test.json
```

This repo now supports both:

1. `simple_coco`:
   one shared `images/` directory plus root-level `train.json`, `val.json`, `test.json`
2. `standard_coco`:
   classic COCO layout with split folders and an `annotations/` directory

Use `simple_coco` for new custom datasets unless you already have tooling built around the standard layout.

### 2.2 Standard COCO Folder Layout

```text
YOLOX/
  datasets/
    COCO/
      train2017/
      val2017/
      annotations/
        instances_train2017.json
        instances_val2017.json
```

### 2.3 COCO Annotation Format (minimum fields)

Your JSON should include:

1. `images`: items with `id`, `file_name`, `width`, `height`
2. `annotations`: items with `id`, `image_id`, `category_id`, `bbox`, `area`, `iscrowd`
3. `categories`: items with `id`, `name`

`bbox` must be `[x, y, width, height]` in pixel units.

### 2.4 Custom Dataset Exp File

Use or copy:

```text
exps/example/custom/yolox_s.py
```

Then set:

1. `num_classes`
2. dataset paths/annotation file names
3. `dataset_layout` to either `simple_coco` or `standard_coco`
3. optional training hyperparameters

For more detail, see:

```text
docs/train_custom_data.md
```

Example for the simplified layout:

```python
self.data_dir = "datasets/my_dataset"
self.dataset_layout = "simple_coco"
self.train_ann = "train.json"
self.val_ann = "val.json"
```

Example for the standard layout:

```python
self.data_dir = "datasets/COCO"
self.dataset_layout = "standard_coco"
self.train_ann = "instances_train2017.json"
self.val_ann = "instances_val2017.json"
```

### 2.5 Convert Standard COCO to Simplified Layout

Use the converter when your data already exists in standard COCO form:

```powershell
.\.venv\Scripts\python.exe tools/convert_coco_to_simple.py datasets/COCO datasets/my_dataset --splits train val
```

The converter:

1. writes `train.json` and `val.json` at the output root
2. creates a shared `images/` directory
3. prefers links in `auto` mode and falls back to copying when links are unavailable

Useful options:

```powershell
.\.venv\Scripts\python.exe tools/convert_coco_to_simple.py datasets/COCO datasets/my_dataset --splits train val test --link-mode copy --overwrite
```

## 3. Training

## 3.1 Standard YOLOX Trainer (recommended baseline)

```powershell
.\.venv\Scripts\python.exe tools/train.py -f exps/example/custom/yolox_s.py -d 1 -b 8 --fp16 -o
```

With pretrained weights for fine-tuning:

```powershell
.\.venv\Scripts\python.exe tools/train.py -f exps/example/custom/yolox_s.py -d 1 -b 8 --fp16 -o -c path\to\yolox_s.pth
```

Resume interrupted training:

```powershell
.\.venv\Scripts\python.exe tools/train.py -f exps/example/custom/yolox_s.py -d 1 -b 8 --resume -c path\to\latest_ckpt.pth
```

## 3.2 PyTorch Lightning Trainer (this repo’s Lightning path)

```powershell
.\.venv\Scripts\python.exe tools/lightning_train.py -n yolox_s -d 1 -b 8 --fp16 --experiment-name my_run
```

With custom exp file:

```powershell
.\.venv\Scripts\python.exe tools/lightning_train.py --exp-file exps/example/custom/yolox_s.py -d 1 -b 8 --fp16 --experiment-name my_run
```

Resume Lightning training:

```powershell
.\.venv\Scripts\python.exe tools/lightning_train.py --exp-file exps/example/custom/yolox_s.py -d 1 -b 8 --resume -c .\YOLOX_outputs\my_run\checkpoints\latest_ckpt.pth --experiment-name my_run
```

## 4. Evaluation

Evaluate checkpoint on validation set:

```powershell
.\.venv\Scripts\python.exe tools/eval.py -f exps/example/custom/yolox_s.py -d 1 -b 8 -c path\to\best_ckpt.pth --conf 0.001 --fp16 --fuse
```

Notes:

1. `tools/eval.py` expects checkpoints with a `model` key (YOLOX `.pth` format).
2. Lightning checkpoints produced by this repo are compatible with this format.

## 5. Inference

## 5.1 Single Image

```powershell
.\.venv\Scripts\python.exe tools/demo.py image -f exps/example/custom/yolox_s.py -c path\to\best_ckpt.pth --path assets/dog.jpg --conf 0.25 --nms 0.45 --tsize 640 --save_result --device cpu
```

Use `--device gpu` to run on CUDA.

## 5.2 Video File

```powershell
.\.venv\Scripts\python.exe tools/demo.py video -f exps/example/custom/yolox_s.py -c path\to\best_ckpt.pth --path path\to\video.mp4 --conf 0.25 --nms 0.45 --tsize 640 --save_result --device gpu
```

## 5.3 Webcam

```powershell
.\.venv\Scripts\python.exe tools/demo.py webcam -f exps/example/custom/yolox_s.py -c path\to\best_ckpt.pth --camid 0 --device gpu
```

## 6. Where Outputs Are Saved

Default output root:

```text
YOLOX_outputs/
```

Typical artifacts:

1. training logs
2. `checkpoints/latest_ckpt.pth`
3. `checkpoints/best_ckpt.pth`
4. inference visuals under `vis_res/` when `--save_result` is used

## 7. Troubleshooting

1. If evaluation fails, verify your annotation JSON is valid COCO format.
2. If training starts but metrics look wrong, confirm `num_classes` matches your dataset.
3. If inference shows no boxes, lower `--conf` (for example `0.1` or `0.05`).
