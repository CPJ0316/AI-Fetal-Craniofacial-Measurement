# Fetal Craniofacial Measurement Pipeline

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
└── README_ZH.md
```

## Environment Setup

Use Windows with Python 3.10 or 3.11. Training and landmark inference require CUDA-enabled PyTorch and a CUDA-capable GPU.

Install a PyTorch/torchvision build that matches the local CUDA or CPU environment, then install the remaining dependencies:

```powershell
cd code
python -m pip install -r requirements.txt
python -m ipykernel install --user --name <kernel-name> --display-name "Python (<kernel-name>)"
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

### 2. Testing with Ground Truth: 01 → 05(mode 2) → 06

```powershell
python scripts/run_test.py --config configs/paths.yaml --kernel <kernel-name>
```

`testing_base_dir` must contain the category folders and paired PNG/LabelMe JSON files. The training command must be run first or all existing 03/04 model weights must already exist.

`01` produces:

```text
<testing_base_dir>/yolo_test_split_dataset/<category>/images/
<testing_base_dir>/yolo_test_split_dataset/<category>/labels/
<testing_base_dir>/yolo_test_split_dataset/<category>/<category>.yaml
<testing_base_dir>/vitpose_test_split_dataset/pose_testing.json
<testing_base_dir>/vitpose_test_split_dataset/roi_coords_testing.xlsx
<testing_base_dir>/vitpose_test_split_dataset/testing/images/
```

`05` mode 2 loads:

```text
runs/detect/yolo26n_detection_Augmentation_ver1/yolo26n_fold{i}/weights/best.pt
result/Keypoint_detection/vitpose/fold{i}/best_vitpose.pth
```

It writes test reports under:

```text
<testing_base_dir>/pipeline_output/roi/
<testing_base_dir>/pipeline_output/keypoint/vitpose_Ensemble_Academic_Report_V1.xlsx
```

`06` reads `Clinical_Details_Raw` from the academic report and writes:

```text
<testing_base_dir>/pipeline_output/statistical_analysis/clinical_statistics.xlsx
<testing_base_dir>/pipeline_output/statistical_analysis/bland_altman_4_groups.png
```

### 3. Blind Prediction: 05(mode 3)

```powershell
python scripts/run_predict.py `
  --input "<prediction-image-directory>" `
  --output "<prediction-output-directory>" `
  --config configs/paths.yaml `
  --kernel <kernel-name>
```

`--input` must be a folder containing full-resolution PNG/JPG/JPEG files. Files must be directly inside this folder; recursive discovery is not used.

- `--output` is the prediction artifact root. It defaults to `<input-parent>/pipeline_output/`.
- If the output directory is not empty, execution stops unless `--overwrite` is supplied. `--overwrite` permits writing but does not clear the directory.
- Mode 3 is blind: it does not read ground-truth labels or execute `06` statistical analysis.
- Training must be completed before prediction so all ten fold weights exist.

Mode-3 ROI and landmark outputs:

```text
<output>/roi/pose_keypoint_yolo26n.xlsx
<output>/roi/yolo26n_5fold_BLIND_INFERENCE_REPORT.xlsx
<output>/roi/cut/
<output>/roi/ensemble_6grid_plots/
<output>/keypoint/Ensemble_5Fold_Clinical_Blind_Report_V1.xlsx
<output>/keypoint/predict_all/
```

## Notebook and Script Responsibilities

### Pipeline Notebooks

- `01_translate_data_type.ipynb`: LabelMe category inventory, 5-fold split, YOLO dataset conversion, and ViTPose COCO conversion.
- `02_image_preprocessing.ipynb`: grayscale enhancement and creation of the preprocessed ViTPose training dataset.
- `03_ROI_model_training.ipynb`: YOLO26n 5-fold training and validation.
- `04_Landmark_model_training.ipynb`: ViTPose 5-fold dynamic-sigma training and validation.
- `05_testing.ipynb`: ROI ensemble inference, landmark ensemble inference, and Excel/report export.
- `06_Statistical_analysis.ipynb`: paired clinical statistics and Bland-Altman plots.

### Scripts

- `scripts/run_train.py`: runs `01 → 02 → 03 → 04` in mode 1.
- `scripts/run_test.py`: runs `01 → 05 → 06` in mode 2.
- `scripts/run_predict.py`: runs `05` in mode 3 with blind inference.
- `scripts/_runner.py`: resolves paths, sets environment variables, invokes Papermill, and saves executed Notebook copies.

### Shared Source Modules

- `src/image_preprocessor.py`: bilateral filtering, anisotropic diffusion, CLAHE, and batch processing.
- `src/keypoint_output_function.py`: model loading, TTA/DARK coordinate decoding, and landmark inference wrappers.
- `src/keypoint_output_evaluater.py`: ROI/landmark ensemble evaluation, clinical indicators, plots, and Excel reports.

## Experiments Directory

`notebooks/experiments/` is for experimental records only. Its notebooks contain tuning, baseline comparisons, ablation studies, alternative augmentation strategies, and alternative loss experiments. They are not maintained as standalone reproducible pipeline entry points and must not be assumed to share the final pipeline path conventions.

For reproducible execution, use `notebooks/pipeline/` with the scripts above. Do not run an experiments notebook directly unless the experiment-specific path and dependencies have been separately checked.

## Executed Notebook Copies

Papermill writes executed copies to:

```text
executed/<flow>/<timestamp>/<notebook-name>.ipynb
```

Source notebooks remain unchanged. If a Notebook fails, subsequent pipeline steps stop and the executed copy remains for inspection.

## CLI Help

```powershell
python scripts/run_train.py --help
python scripts/run_test.py --help
python scripts/run_predict.py --help
```
