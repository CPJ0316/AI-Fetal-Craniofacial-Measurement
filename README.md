# AI-Fetal-Craniofacial-Measurement

A reproducible research project for fetal craniofacial ROI detection, keypoint estimation, ensemble inference, and clinical measurement.

The project contains both a Python pipeline for training/testing and a Dockerized web tool for inference.

## Languages

- [中文說明](README_ZH.md)
- [English documentation](README.md)

## Public Data

- Image dataset: https://data.mendeley.com/datasets/n2rbrb9t4f/1
  - This project mainly uses the `standard` subset of the public images.
- Annotation data: https://drive.google.com/drive/folders/1AZGaey6pZW4CJ_GXEIVROhg_69YXJXb5?usp=sharing
  - `normal_non_standard`: images with less standard or non-mid-sagittal profiles.
  - `normal_standard`: images with relatively standard profiles.

## Repository Structure

```text
.
├── code/
│   ├── configs/
│   ├── notebooks/pipeline/
│   ├── notebooks/experiments/
│   ├── scripts/
│   ├── src/
│   ├── requirements.txt
│   ├── README.md
│   ├── README_EN.md
│   └── README_ZH.md
├── tool/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   ├── main.py
│   ├── inference_engine.py
│   ├── models/detect/
│   ├── models/keypoint/
│   ├── static/
│   ├── requirements.txt
│   └── README.md
└── .gitattributes
```

## Folder Overview

- `code/configs/`: runtime paths and final ROI/landmark hyperparameters.
- `code/notebooks/pipeline/`: reproducible six-step data/training/testing pipeline.
- `code/notebooks/experiments/`: tuning, baseline, ablation, augmentation, and loss experiments. These files are records of experiments and are not direct final pipeline entry points.
- `code/scripts/`: Papermill command-line runners for training, testing, and blind prediction.
- `code/src/`: reusable image preprocessing and landmark inference/evaluation modules.
- `tool/`: Docker/FastAPI/HTML web application for loading 5 YOLO and 5 ViTPose weights and performing inference.
- `tool/models/detect/`: five YOLO fold weights.
- `tool/models/keypoint/`: five ViTPose fold weights.
- `tool/static/`: frontend HTML, CSS, JavaScript, and web assets.

## Initial Data Placement

Place the downloaded public images and annotations outside the source repository when possible.

Use `code/configs/paths.yaml` to set the roots:

```yaml
mode: 1
training_base_dir: "<training-data-root>"
testing_base_dir: "<testing-data-root>"
```

The training root should contain:

```text
<training-data-root>/
├── cannot_used/
├── normal_non_standard/
└── normal_standard/
```

Each PNG should have a same-stem LabelMe JSON file, for example:

```text
001.png
001.json
```

Do not place raw source images inside `tool/` for Docker inference unless they are intentionally used as local test inputs.

## Python Pipeline

All pipeline commands run from `code/`.

### Setup

```powershell
cd code
python -m pip install -r requirements.txt
python -m ipykernel install --user --name <kernel-name> --display-name "Python (<kernel-name>)"
```

A CUDA-enabled PyTorch build is required for 03/04 training and 05 inference.

### Training: 01 → 02 → 03 → 04

```powershell
python scripts/run_train.py --config configs/paths.yaml --kernel <kernel-name>
```

- `01_translate_data_type.ipynb`: data split and format conversion.
- `02_image_preprocessing.ipynb`: ViTPose crop preprocessing.
- `03_ROI_model_training.ipynb`: five-fold YOLO ROI training.
- `04_Landmark_model_training.ipynb`: five-fold ViTPose landmark training.

### Testing with Ground Truth: 01 → 05(mode 2) → 06

```powershell
python scripts/run_test.py --config configs/paths.yaml --kernel <kernel-name>
```

- `01`: creates the YOLO testing dataset and ViTPose testing COCO labels.
- `05`: runs ROI and landmark ensemble testing.
- `06`: generates paired statistical analysis and Bland-Altman plots.

### Blind Prediction: 05(mode 3)

```powershell
python scripts/run_predict.py `
  --input "<prediction-image-directory>" `
  --output "<prediction-output-directory>" `
  --config configs/paths.yaml `
  --kernel <kernel-name>
```

Blind prediction does not execute data translation or statistical analysis. It requires the five YOLO weights and five ViTPose weights.

## Tool Web Application

The `tool/` directory is a Dockerized FastAPI and HTML/CSS/JavaScript application for image inference and exports.

### Git LFS

The `.gitattributes` file tracks model weights with Git LFS:

```text
tool/models/**/*.pt filter=lfs diff=lfs merge=lfs -text
tool/models/**/*.pth filter=lfs diff=lfs merge=lfs -text
```

Install Git LFS before cloning or pulling this repository:

```powershell
git lfs install
git lfs pull
```

Confirm the weights exist:

```text
tool/models/detect/yolo_fold1_best.pt  ... yolo_fold5_best.pt
tool/models/keypoint/vitpose_fold1_best.pth  ... vitpose_fold5_best.pth
```

### Run with Docker Compose

```powershell
cd tool
docker compose up --build -d
docker compose logs -f fetal-profile
```

Open <http://localhost:7860> after `Model ensemble loaded successfully` and `Application startup complete` appear.

Stop and remove:

```powershell
cd tool
docker compose down
```

### Run with Docker directly

```powershell
cd tool
docker build -t fetal-profile-web:latest .
docker run --rm -p 127.0.0.1:7860:7860 --name fetal-profile fetal-profile-web:latest
```

Open <http://localhost:7860>.

Docker Desktop with Linux containers is required. CPU-only inference is supported but slower. GPU support requires the NVIDIA Container Toolkit and `--gpus all`.

## Tool UI Screenshots and Demo Video

### UI Screenshots

<!-- Add screenshots here. Suggested names: docs/ui-overview.png, docs/ui-upload.png, docs/ui-results.png. -->

```text
[ Insert UI overview screenshot ]
[ Insert upload interface screenshot ]
[ Insert prediction/result screenshot ]
```

### Demo Video

- Demo video link: [Add Google Drive / YouTube / OneDrive link here]
- Recommended demo: upload an image, execute the ensemble, inspect keypoints/measurements, and download the result export.

## File and Output Notes

- 03 ROI weights: `runs/detect/yolo26n_detection_Augmentation_ver1/yolo26n_fold{i}/weights/best.pt`
- 04 landmark weights: `result/Keypoint_detection/vitpose/fold{i}/best_vitpose.pth`
- 05 testing reports: `<testing-base>/pipeline_output/`
- 06 reports: `<testing-base>/pipeline_output/statistical_analysis/`
- Executed Papermill copies: `code/executed/<flow>/<timestamp>/`

## Experiments Directory Notice

`code/notebooks/experiments/` is for recording tuning, baselines, ablations, augmentation comparisons, and alternative implementations. It is not guaranteed to reproduce the final pipeline without separate path and dependency checks.

Use `code/notebooks/pipeline/` for reproducible execution.

## Disclaimer

This project is for research and measurement support only. It is not a medical device and does not replace qualified clinical review.
