# Fetal Craniofacial Measurement Pipeline

- Language: [中文](README.md) | English (this document)

This directory contains the reproducible training, testing, blind-prediction, and statistical-analysis pipeline. Use the files under `notebooks/pipeline/` for execution. The files under `notebooks/experiments/` are experimental records and comparison studies only; they are not maintained as directly executable pipeline entry points.

## Directory Structure

```text
code/
├── configs/
│   ├── paths.yaml
│   ├── roi_final.yaml
│   ├── landmark_final.yaml
│   └── all_path.yaml
├── notebooks/
│   ├── pipeline/
│   │   ├── 01_translate_data_type.ipynb
│   │   ├── 02_image_preprocessing.ipynb
│   │   ├── 03_ROI_model_training.ipynb
│   │   ├── 04_Landmark_model_training.ipynb
│   │   ├── 05_testing.ipynb
│   │   └── 06_Statistical_analysis.ipynb
│   └── experiments/
│       ├── roi_baseline_comparison.ipynb
│       ├── roi_augmentation_tuning.ipynb
│       ├── landmark_baseline_comparison.ipynb
│       ├── landmark_augmentation_tuning.ipynb
│       └── landmark_ablation.ipynb
├── scripts/
│   ├── _runner.py
│   ├── run_train.py
│   ├── run_test.py
│   └── run_predict.py
├── src/
│   ├── image_preprocessor.py
│   ├── keypoint_output_function.py
│   └── keypoint_output_evaluater.py
├── requirements.txt
├── README.md
└── README_EN.md
```

## Environment Setup

Use Windows with Python 3.10 or 3.11. Training and landmark inference require CUDA-enabled PyTorch and a CUDA-capable GPU.

Install a PyTorch/torchvision build that matches the local CUDA or CPU environment, then install the remaining dependencies:

```powershell
cd code
python -m pip install -r requirements.txt
python -m ipykernel install --user --name <kernel-name> --display-name "Python (<kernel-name>)"
```

Use the same project Python interpreter for installation and CLI execution. For example, with Conda:

```powershell
cd code
conda activate <environment-name>
python -m pip install -r requirements.txt
python -m ipykernel install --user --name <kernel-name> --display-name "Python (<environment-name>)"
python scripts/run_train.py --config configs/paths.yaml --kernel <kernel-name>
```

Run all commands below from the `code/` directory unless stated otherwise.

## Required Configuration

Edit `configs/paths.yaml`:

```yaml
mode: 1
training_base_dir: "<training-data-root>"
testing_base_dir: "<testing-data-root>"
```

- `mode` is used when opening notebooks manually: 1 for training, 2 for testing with ground truth, 3 for blind prediction.
- `training_base_dir` is the training dataset root.
- `testing_base_dir` is the testing dataset root or the mode-3 dataset root.
- The CLI scripts override the Notebook mode without modifying `paths.yaml`.
- `configs/roi_final.yaml` contains final ROI hyperparameters.
- `configs/landmark_final.yaml` contains final landmark and augmentation parameters.
- `configs/all_path.yaml` is documentation and path inventory only; notebooks and scripts do not load it.

## Training Data Layout

The training root must contain the following LabelMe folders:

```text
<training_base_dir>/
├── cannot_used/
│   ├── 001.png
│   └── 001.json
├── normal_non_standard/
│   ├── 002.png
│   └── 002.json
└── normal_standard/
    ├── 003.png
    └── 003.json
```

Every PNG should have a same-stem LabelMe JSON file. JSON and PNG filenames must match except for the extension.

## Pipeline Execution

### 1. Training: 01 → 02 → 03 → 04

```powershell
python scripts/run_train.py --config configs/paths.yaml --kernel <kernel-name>
```

The formal ROI and landmark training notebooks use up to 300 epochs. Complete training requires enough disk space, runtime, a CUDA GPU, paired training data, and the initial pretrained weights described below.

Execution order:

1. `01_translate_data_type.ipynb`
   - Reads LabelMe PNG/JSON pairs.
   - Creates the five-fold split.
   - Generates YOLO and ViTPose training formats.
2. `02_image_preprocessing.ipynb`
   - Reads ViTPose training crops from `01`.
   - Applies anisotropic diffusion sharpening and optional CLAHE.
   - Copies COCO JSON labels to the preprocessed dataset.
3. `03_ROI_model_training.ipynb`
   - Reads `configs/roi_final.yaml`.
   - Trains five YOLO26n ROI folds.
4. `04_Landmark_model_training.ipynb`
   - Reads `configs/landmark_final.yaml`.
   - Trains five ViTPose landmark folds with dynamic sigma and gray padding.

Training outputs:

```text
<training_base_dir>/split_dataset/fold{i}/...
<training_base_dir>/keypoint_dataset/fold{i}/...
<training_base_dir>/yolo_split_dataset/fold{i}.yaml
<training_base_dir>/vitpose_train_split_dataset/fold{i}/...
<training_base_dir>/vitpose_preprocessed_split_dataset/fold{i}/...

runs/detect/yolo26n_detection_Augmentation_ver1/yolo26n_fold{i}/weights/best.pt
result/ROI_detection/yolo26n_Augmentation_ver1.xlsx

result/Keypoint_detection/vitpose/fold{i}/best_vitpose.pth
result/Keypoint_detection/vitpose/fold{i}/train_history.csv
result/Keypoint_detection/vitpose/fold{i}/train_history.xlsx
result/Keypoint_detection/vitpose/vitpose_train_result.csv
result/Keypoint_detection/vitpose/vitpose_train_result.xlsx
```

Ultralytics `runs/` and landmark `result/` paths are relative to the `code/` working directory.

Before the final model weights are created, Notebook `01` generates these training artifacts:

```text
<training_base_dir>/dataset_category_list.xlsx
<training_base_dir>/split_dataset/fold{i}/images/{train,val}/
<training_base_dir>/split_dataset/fold{i}/labels/{train,val}/
<training_base_dir>/keypoint_dataset/fold{i}/...
<training_base_dir>/yolo_split_dataset/fold{i}.yaml
<training_base_dir>/yolo_split_dataset/fold{i}/images/{train,val}/
<training_base_dir>/yolo_split_dataset/fold{i}/labels/{train,val}/
<training_base_dir>/vitpose_train_split_dataset/fold{i}/pose_{train,val}.json
<training_base_dir>/vitpose_train_split_dataset/fold{i}/{train,val}/images/
```

Notebook `02` generates the preprocessed ViTPose training crops and copied COCO labels:

```text
<training_base_dir>/vitpose_preprocessed_split_dataset/fold{i}/pose_{train,val}.json
<training_base_dir>/vitpose_preprocessed_split_dataset/fold{i}/{train,val}/images/
```

| Path | Purpose |
|---|---|
| `configs/paths.yaml` | Training/testing dataset roots; CLI scripts override mode without modifying this file |
| `configs/roi_final.yaml` | Final ROI training parameters for Notebook `03` |
| `configs/landmark_final.yaml` | Final Landmark and augmentation parameters for Notebook `04` |
| `configs/all_path.yaml` | Path inventory and known conflicts; it is not loaded by the pipeline |
| `executed/<flow>/<run-id>/` | Executed Notebook copies saved by Papermill; source Notebooks remain unchanged |

## Execution Limitations

CLI arguments and project paths are checked before execution, but complete training, testing, and prediction require real data, the five-fold weights for both models, a CUDA GPU, and a registered Jupyter kernel. Full end-to-end execution was not guaranteed by static validation alone.

If Papermill execution fails, subsequent pipeline steps stop. The executed Notebook copy remains under `executed/` for inspection.

## Initial Model Weights

Training requires two initial pretrained components. These are not the final five-fold weights:

| Initial weight | How the code uses it | Where to prepare it |
|---|---|---|
| YOLO26n `yolo26n.pt` | `03_ROI_model_training.ipynb` calls `YOLO("yolo26n.pt")` | Ultralytics may download it automatically; for offline use, place it at `code/yolo26n.pt` or in Ultralytics' expected weight cache |
| ViTPose backbone `vit_small_patch16_224` | The landmark notebooks and 05 inference use timm with `pretrained=True` | With internet access, timm downloads it on first use; for offline use, pre-cache the checkpoint in the timm/PyTorch Hub cache, commonly `%USERPROFILE%\.cache\torch\hub\checkpoints\` on Windows |

The current notebooks do not expose a manual timm checkpoint path. Therefore, either allow network access on the training machine or cache the checkpoint under the same Python environment before running the pipeline.

After training completes, the pipeline creates the final fold weights here:

```text
runs/detect/yolo26n_detection_Augmentation_ver1/yolo26n_fold{1-5}/weights/best.pt
result/Keypoint_detection/vitpose/fold{1-5}/best_vitpose.pth
```

Both weight sets must exist before mode 2 testing or mode 3 blind prediction.

Verify initial weight availability before starting a full training run:

```powershell
python -c "import timm; print(timm.is_model('vit_small_patch16_224'))"
python -c "from ultralytics import YOLO; YOLO('yolo26n.pt')"
```

The `requirements.txt` pins Albumentations to 1.3.1 because the landmark notebook uses the `alpha_affine`, `value`, and `cval` parameters available in that release.

All three CLI scripts support `--config`, `--executed-dir`, and `--kernel`. Papermill saves executed copies under:

```text
<executed-dir>/<flow>/<timestamp>/<notebook-name>.ipynb
```

The default executed directory is `executed/` relative to `code/`. Source notebooks are never overwritten. Use `--executed-dir <directory>` to choose another output location.
