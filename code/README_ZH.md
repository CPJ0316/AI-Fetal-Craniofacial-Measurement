# 胎兒顱顏量測 Pipeline

本目錄提供可重現的訓練、測試、盲測預測與統計分析流程。正式執行請使用 `notebooks/pipeline/`；`notebooks/experiments/` 只保留實驗、tuning、baseline、ablation 與不同損失函數的紀錄程式碼，不是維護良好的正式執行入口，也無法直接視為可重現流程。

## 目錄結構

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

## 安裝環境

使用 Windows、Python 3.10 或 3.11。03/04 訓練與 05 推論需要 CUDA 版 PyTorch、CUDA GPU，以及可用的 Jupyter kernel。

先安裝與本機 CUDA 相符的 PyTorch/torchvision，再從 `code/` 安裝其他套件：

```powershell
cd code
python -m pip install -r requirements.txt
python -m ipykernel install --user --name <kernel-name> --display-name "Python (<kernel-name>)"
```

所有指令若無特別說明，預設從 `code/` 目錄執行。

## 設定資料路徑

編輯 `configs/paths.yaml`：

```yaml
mode: 1
training_base_dir: "<training-data-root>"
testing_base_dir: "<testing-data-root>"
```

- `mode=1`：訓練。
- `mode=2`：有答案的測試。
- `mode=3`：無答案盲測。
- `training_base_dir`：原始訓練資料根目錄。
- `testing_base_dir`：測試資料根目錄。
- 三個 CLI 會依流程覆蓋 notebook 的 mode，不會修改 `paths.yaml`。
- `configs/roi_final.yaml`：ROI 最終超參數。
- `configs/landmark_final.yaml`：Landmark 最終超參數與 augmentation 參數。
- `configs/all_path.yaml`：路徑盤點與衝突備註，不是執行設定檔。

## 訓練資料格式

`training_base_dir` 下須包含下列三個資料夾；每張 PNG 檔案需有相同檔名的 LabelMe JSON：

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

PNG 與 JSON 的檔名主體必須相同，只能在副檔名不同。

## 正式 Pipeline 執行流程

### 訓練：01 → 02 → 03 → 04

```powershell
python scripts/run_train.py --config configs/paths.yaml --kernel <kernel-name>
```

執行順序：

1. `01_translate_data_type.ipynb`
   - 掃描 LabelMe PNG/JSON。
   - 建立5 fold資料。
   - 輸出 YOLO 與 ViTPose 訓練格式。
2. `02_image_preprocessing.ipynb`
   - 讀取 01 建立的 ViTPose ROI crop。
   - 執行 anisotropic diffusion sharpening 和可選 CLAHE。
   - 將 COCO label 複製到前處理輸出資料夾。
3. `03_ROI_model_training.ipynb`
   - 讀取 `configs/roi_final.yaml`。
   - 訓練5 fold YOLO26n ROI 模型。
4. `04_Landmark_model_training.ipynb`
   - 讀取 `configs/landmark_final.yaml`。
   - 訓練5 fold ViTPose dynamic-sigma、gray-padding 模型。

訓練產物：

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

Ultralytics 的 `runs/` 和 Landmark 的 `result/` 都相對於 `code/` 工作目錄。

### 有標註測試與統計：01 → 05(mode 2) → 06

```powershell
python scripts/run_test.py --config configs/paths.yaml --kernel <kernel name>
```

必須先設定 `testing_base_dir`，並確認 03/04 已產生5-fold權重。測試資料需與訓練資料相同，包含類別資料夾、成對 PNG/LabelMe JSON。

01 產生：

```text
<testing_base_dir>/yolo_test_split_dataset/<category>/images/
<testing_base_dir>/yolo_test_split_dataset/<category>/labels/
<testing_base_dir>/yolo_test_split_dataset/<category>/<category>.yaml
<testing_base_dir>/vitpose_test_split_dataset/pose_testing.json
<testing_base_dir>/vitpose_test_split_dataset/roi_coords_testing.xlsx
<testing_base_dir>/vitpose_test_split_dataset/testing/images/
```

05 mode 2 載入：

```text
runs/detect/yolo26n_detection_Augmentation_ver1/yolo26n_fold{i}/weights/best.pt
result/Keypoint_detection/vitpose/fold{i}/best_vitpose.pth
```

05 測試報告輸出：

```text
<testing_base_dir>/pipeline_output/roi/
<testing_base_dir>/pipeline_output/keypoint/vitpose_Ensemble_Academic_Report_V1.xlsx
```

06 讀取 academic report 的 `Clinical_Details_Raw`，並輸出：

```text
<testing_base_dir>/pipeline_output/statistical_analysis/clinical_statistics.xlsx
<testing_base_dir>/pipeline_output/statistical_analysis/bland_altman_4_groups.png
```

若沒有有效配對 GT 或樣本數不足，06 不會產生完整統計結論。

### 盲測預測：05(mode 3)

```powershell
python scripts/run_predict.py `
  --input "<prediction-image-directory>" `
  --output "<prediction-output-directory>" `
  --config configs/paths.yaml `
  --kernel <kernel-name>
```

- `--input`：包含完整尺寸 PNG/JPG/JPEG 的單一資料夾，不遞迴掃描子資料夾。
- `--output`：預測產物根目錄。省略時使用 `<input 的上一層>/pipeline_output/`。
- 若輸出目錄非空，需加 `--overwrite`；此旗標不會清空既有目錄，只允許同名產物更新。
- Mode 3 是盲測，不讀取 GT、不執行 01、06 或統計分析。
- 執行前需先完成 train 流程，確保 03/04 5 fold權重存在。

盲測產物：

```text
<output>/roi/pose_keypoint_yolo26n.xlsx
<output>/roi/yolo26n_5fold_BLIND_INFERENCE_REPORT.xlsx
<output>/roi/cut/
<output>/roi/ensemble_6grid_plots/
<output>/keypoint/Ensemble_5Fold_Clinical_Blind_Report_V1.xlsx
<output>/keypoint/predict_all/
```

若要手動執行 01 mode 3 重投影預測 ROI 與 GT keypoints，需要額外準備：

```text
<testing_base_dir>/images/
<testing_base_dir>/labels/
<testing_base_dir>/pipeline_output/roi/pose_keypoint_yolo26n.xlsx
```

產物會放在 `<testing_base_dir>/pipeline_output/vitpose_test/`。`run_predict.py` 不執行這一步。

## 檔案用途

### CLI 與共用執行器

| 檔案 | 用途 | 必要輸入 |
|---|---|---|
| `scripts/run_train.py` | 執行 01 → 02 → 03 → 04，mode 1 | `training_base_dir`、設定檔、kernel、CUDA GPU |
| `scripts/run_test.py` | 執行 01 → 05(mode 2) → 06 | `testing_base_dir`、GT LabelMe、03/04 權重 |
| `scripts/run_predict.py` | 執行 05(mode 3) ROI + Landmark 盲測 | `--input`、03/04 權重；`--output` 可選 |
| `scripts/_runner.py` | Papermill 執行器；解析路徑、設定 mode、依序執行、保存 executed Notebook |

### 共用 Python 模組

| 檔案 | 用途 |
|---|---|
| `src/image_preprocessor.py` | Bilateral、anisotropic diffusion、CLAHE 與批次影像處理；02 使用 |
| `src/keypoint_output_function.py` | ViTPose 模型、DARK/TTA、座標解碼；05 使用 |
| `src/keypoint_output_evaluater.py` | ROI/Landmark ensemble、臨床量測、圖表與 Excel 報告；05 使用 |

### Pipeline Notebook

| 檔案 | 用途 |
|---|---|
| `notebooks/pipeline/01_translate_data_type.ipynb` | LabelMe 掃描、5 fold切分、YOLO/ViTPose 格式轉換 |
| `notebooks/pipeline/02_image_preprocessing.ipynb` | ViTPose training crop 前處理 |
| `notebooks/pipeline/03_ROI_model_training.ipynb` | 5 fold YOLO26n ROI 訓練與驗證 |
| `notebooks/pipeline/04_Landmark_model_training.ipynb` | 5 fold ViTPose dynamic-sigma、gray-padding 訓練與彙整 |
| `notebooks/pipeline/05_testing.ipynb` | ROI/Landmark ensemble 推論、測試報告與盲測報告 |
| `notebooks/pipeline/06_Statistical_analysis.ipynb` | 配對統計與 Bland-Altman 圖 |

### 設定與執行產物

| 路徑 | 用途 |
|---|---|
| `configs/paths.yaml` | 資料根目錄與手動 Notebook mode |
| `configs/roi_final.yaml` | 03 ROI 訓練參數 |
| `configs/landmark_final.yaml` | 04 Landmark 訓練與 augmentation 參數 |
| `configs/all_path.yaml` | 路徑盤點，不由正式程式載入 |
| `executed/<flow>/<run-id>/` | Papermill 執行後的 Notebook 複本；不覆寫原始 Notebook |

## experiments 是什麼？

`notebooks/experiments/` 只用於紀錄實驗時的相關程式碼，包括模型 baseline、tuning、augmentation、ablation、alternative loss 和各版本比較。

這些檔案不是正式 pipeline，也不保證直接執行、不保證路徑一致、不保證包含所有缺失依賴。需要執行正式可重現流程時，請從 `notebooks/pipeline/` 與上方三個 scripts 開始。除非另外驗證 experiments 中的特定 Notebook 路徑與依賴，否則不要直接執行。

## 執行限制

完整 300-epoch training、測試和預測需實際資料、權重、CUDA GPU 與正確 kernel，尚未保證本地端到端執行已完成。若 Papermill 失敗，執行流程停止，已執行的 Notebook 複本會保留在 `executed/`。

## 查看 CLI 指令

```powershell
python scripts/run_train.py --help
python scripts/run_test.py --help
python scripts/run_predict.py --help
```
