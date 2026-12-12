# 胎兒顱顏量測 Pipeline

本目錄提供三條可重現流程：訓練（01→02→03→04）、有標註測試與統計（01→05 mode 2→06）、盲測預測（05 mode 3）。CLI 以 Papermill 執行 `notebooks/pipeline/` 的來源 Notebook，執行結果另存到 `executed/`，不覆寫原 Notebook。

- 語言：中文（本文件）｜[English](README_EN.md)

## 1. 執行環境與安裝

- Windows 10/11、Python 3.10 或 3.11。
- 03/04 訓練及 05 推論需 NVIDIA GPU 與 CUDA 版 PyTorch；04 的訓練程式固定使用 CUDA。
- 第一次建立 ViTPose 時，timm 的 `vit_small_patch16_224` 預訓練權重可能需要下載；請確保可連網，或預先快取權重。
- Papermill 預設使用 Notebook 的 `python3` kernelspec。若環境 kernel 名稱不同，命令需加 `--kernel <kernel-name>`。

先依本機作業系統與 CUDA 版本安裝相符的 PyTorch/torchvision，再從 `code/` 目錄安裝其餘套件：

```powershell
python -m pip install -r requirements.txt
python -m ipykernel install --user --name <kernel-name> --display-name "Python (<kernel-name>)"
```

請使用同一個專案 Python 解譯器執行上述安裝與 CLI。例如建立 Conda 環境後：

```powershell
conda activate <environment-name>
python -m pip install -r requirements.txt
python -m ipykernel install --user --name <kernel-name> --display-name "Python (<environment-name>)"
python scripts/run_train.py --config configs/paths.yaml --kernel <kernel-name>
```

`requirements.txt` 將 Albumentations 固定為 1.3.1，因 04 使用該版本的 `alpha_affine`、`value` 和 `cval` 參數。

### 初始權重下載與放置位置

執行訓練前，程式需要兩類初始權重；這些不是訓練後產出的5 fold權重：

| 權重 | 程式使用方式 | 使用者自行準備位置 |
|---|---|---|
| YOLO26n 初始權重 `yolo26n.pt` | `03_ROI_model_training.ipynb` 呼叫 `YOLO("yolo26n.pt")` | 可讓 Ultralytics 自動下載；離線時可放在 `code/yolo26n.pt` 或 Ultralytics 預期的權重快取位置 |
| ViTPose backbone 初始權重 `vit_small_patch16_224` | 04 和推論使用 timm，並以 `pretrained=True` 載入 | 可連網時第一次執行會自動下載；離線時需預先快取 checkpoint。Windows 常見位置為 `%USERPROFILE%\.cache\torch\hub\checkpoints\` |

目前正式 Notebook 沒有提供 timm checkpoint 的手動路徑參數，因此離線環境建議預先讓相同 Python 環境下載一次，或在訓練主機保有網路連線。不要把初始權重與訓練產出的5 fold權重混淆。

- 03 完成後產生：`runs/detect/yolo26n_detection_Augmentation_ver1/yolo26n_fold{1-5}/weights/best.pt`
- 04 完成後產生：`result/Keypoint_detection/vitpose/fold{1-5}/best_vitpose.pth`
- 使用 05 測試或盲測時，以上5 fold權重必須全部存在。

可先測試初始權重是否能取得：

```powershell
python -c "import timm; print(timm.is_model('vit_small_patch16_224'))"
python -c "from ultralytics import YOLO; YOLO('yolo26n.pt')"
```

## 2. 設定資料路徑

執行期路徑只需設定 `configs/paths.yaml`。建議填絕對路徑：

```yaml
mode: 1
training_base_dir: "<training-data-root>"
testing_base_dir: "<testing-data-root>"
```

`training_base_dir` 是原始訓練資料根目錄，包含以下類別資料夾；每張 PNG 需有同名 LabelMe JSON：

```text
<training_base_dir>/
	cannot_used/
		001.png
		001.json
	normal_non_standard/
		002.png
		002.json
	normal_standard/
		003.png
		003.json
```

`testing_base_dir` 在 mode 2 指向相同格式的有標註測試資料。三個 CLI 會以流程需要的 mode 覆蓋 Notebook 執行時的 mode，不會改寫 `paths.yaml`。手動直接執行 Notebook 時，才依 `mode` 欄位選擇模式。

`configs/all_path.yaml` 是路徑盤點文件，不是執行設定，也不會被程式載入。

## 3. 執行腳本

以下命令從 `code/` 目錄執行。`--config`、`--executed-dir` 和 `--kernel` 三個 CLI 都支援。

### 訓練：01 → 02 → 03 → 04

```powershell
python scripts/run_train.py --config configs/paths.yaml --kernel <kernel-name>
```

必要條件：`training_base_dir` 已設定、資料布局符合上節說明，且環境有可用 CUDA GPU。

1. `01_translate_data_type.ipynb`：掃描 LabelMe 資料，產生5 fold YOLO 與 ViTPose 資料。
2. `02_image_preprocessing.ipynb`：前處理 ViTPose ROI crop，輸出影像並複製對應 COCO JSON。
3. `03_ROI_model_training.ipynb`：讀取 `configs/roi_final.yaml`，訓練5 fold YOLO26n。
4. `04_Landmark_model_training.ipynb`：讀取 `configs/landmark_final.yaml`，訓練5 fold ViTPose。

### 有標註測試與統計：01 → 05(mode 2) → 06

```powershell
python scripts/run_test.py --config configs/paths.yaml --kernel <kernel-name>
```

必要條件：`testing_base_dir` 已設定；應先完成 train 流程，讓 03/04 的5 fold權重存在。測試資料每個類別資料夾需包含成對 PNG/LabelMe JSON。

1. `01_translate_data_type.ipynb`：產生 YOLO 測試資料及 ViTPose 測試 crop、COCO JSON 和 ROI 座標 Excel。
2. `05_testing.ipynb` mode 2：評估5 fold ROI，並使用 mode 2 的 ViTPose ROI/COCO 標註執行 landmark evaluation。
3. `06_Statistical_analysis.ipynb`：讀取 05 academic report 的 `Clinical_Details_Raw` 工作表，輸出臨床統計與 Bland–Altman 圖。

`06` 需要 05 產生的 academic report。沒有 GT 或有效配對樣本時，不會產生完整統計結果。

### 盲測預測：05(mode 3)

```powershell
python scripts/run_predict.py `
	--input "<prediction-image-directory>" `
	--output "<prediction-output-directory>" `
	--config configs/paths.yaml `
	--kernel <kernel-name>
```

`--input` 必須是包含完整尺寸影像的單一資料夾，支援 PNG/JPG/JPEG；影像須直接放在該目錄，不會遞迴掃描子資料夾。run_predict 是盲測流程，不讀取 GT、不執行 01/06。需先完成 train 流程並有 03/04 權重。

- `--output` 是 prediction artifacts 根目錄；省略時使用 `<input 的上一層>/pipeline_output/`。
- 輸出目錄非空時預設拒絕執行。加 `--overwrite` 只允許更新同名產物，不會清空目錄。
- `--config` 預設為 `configs/paths.yaml`。若 `testing_base_dir` 為空，mode 3 根目錄會取 `--input` 的上一層。

查看 CLI 參數：

```powershell
python scripts/run_train.py --help
python scripts/run_test.py --help
python scripts/run_predict.py --help
```

## 4. 資料、權重與輸出路徑

### 訓練資料

01 在 `<training_base_dir>/` 下產生：

```text
dataset_category_list.xlsx
split_dataset/fold{i}/images/{train,val}/
split_dataset/fold{i}/labels/{train,val}/
keypoint_dataset/fold{i}/...
yolo_split_dataset/fold{i}.yaml
yolo_split_dataset/fold{i}/images/{train,val}/
yolo_split_dataset/fold{i}/labels/{train,val}/
vitpose_train_split_dataset/fold{i}/pose_{train,val}.json
vitpose_train_split_dataset/fold{i}/{train,val}/images/
```

02 產生 04 使用的前處理資料：

```text
vitpose_preprocessed_split_dataset/fold{i}/pose_{train,val}.json
vitpose_preprocessed_split_dataset/fold{i}/{train,val}/images/
```

### 訓練權重

03 的5 fold ROI 權重：

```text
runs/detect/yolo26n_detection_Augmentation_ver1/
	yolo26n_fold1/weights/best.pt
	...
	yolo26n_fold5/weights/best.pt
```

04 的5 fold landmark 權重、歷程和總表：

```text
result/Keypoint_detection/vitpose/fold{i}/best_vitpose.pth
result/Keypoint_detection/vitpose/fold{i}/train_history.csv
result/Keypoint_detection/vitpose/fold{i}/train_history.xlsx
result/Keypoint_detection/vitpose/vitpose_train_result.csv
result/Keypoint_detection/vitpose/vitpose_train_result.xlsx
```

Ultralytics `runs/` 和 ViTPose `result/` 都相對於 Papermill 的 `code/` 工作目錄。

### 有標註測試

01 在 `<testing_base_dir>/` 下產生：

```text
yolo_test_split_dataset/<category>/images/
yolo_test_split_dataset/<category>/labels/
yolo_test_split_dataset/<category>/<category>.yaml
vitpose_test_split_dataset/pose_testing.json
vitpose_test_split_dataset/roi_coords_testing.xlsx
vitpose_test_split_dataset/testing/images/
```

05/06 預設輸出：

```text
<testing_base_dir>/pipeline_output/roi/<category>/
<testing_base_dir>/pipeline_output/keypoint/vitpose_Ensemble_Academic_Report_V1.xlsx
<testing_base_dir>/pipeline_output/statistical_analysis/clinical_statistics.xlsx
<testing_base_dir>/pipeline_output/statistical_analysis/bland_altman_4_groups.png
```

06 從 `Clinical_Details_Raw` 讀取 `FMF_GT`、`FMF_Pred_dark`、`FMA_GT`、`FMA_Pred_dark`、`IFA_GT`、`IFA_Pred_dark`、`PL_Dist_GT`、`PL_Dist_Pred_dark` 欄位。

### 盲測預測

05 在 `--output` 根目錄下產生：

```text
roi/pose_keypoint_yolo26n.xlsx
roi/yolo26n_5fold_BLIND_INFERENCE_REPORT.xlsx
roi/cut/
roi/ensemble_6grid_plots/
keypoint/Ensemble_5Fold_Clinical_Blind_Report_V1.xlsx
keypoint/predict_all/
```

若要手動以預測 ROI 重投影 GT keypoints，01 mode 3 另外需要 `images/`、`labels/` 及 ROI Excel；COCO JSON/crop 輸出在 `pipeline_output/vitpose_test/`。`run_predict.py` 本身不執行這個 GT 轉換流程。

## 5. 程式檔案用途

### CLI 與共用執行器

| 檔案 | 工作內容 | 必要輸入 |
|---|---|---|
| `scripts/run_train.py` | 執行 01 → 02 → 03 → 04，mode 1 | `training_base_dir`、ROI/landmark 設定、Python kernel、CUDA GPU |
| `scripts/run_test.py` | 執行 01 → 05(mode 2) → 06 | `testing_base_dir`、GT LabelMe 資料、03/04 5 fold權重 |
| `scripts/run_predict.py` | 執行 05(mode 3) 5 fold ROI + ViTPose 盲測 | `--input`、03/04 5 fold權重；`--output` 可選 |
| `scripts/_runner.py` | 解析 config/Notebook 路徑、傳遞 mode 環境變數、依序呼叫 Papermill，將執行 Notebook 複本另存 |

### 共用 Python 模組

| 檔案 | 工作內容 |
|---|---|
| `src/image_preprocessor.py` | bilateral filter、anisotropic-diffusion sharpening、CLAHE 和批次處理；由 02 使用 |
| `src/keypoint_output_function.py` | ViTPose 模型、DARK/TTA、推論前處理與座標解碼；由 05 使用 |
| `src/keypoint_output_evaluater.py` | 5 fold ensemble 評估、臨床量測、圖表與 Excel 報告；由 05 使用 |

### Pipeline Notebook

| 檔案 | 工作內容 |
|---|---|
| `notebooks/pipeline/01_translate_data_type.ipynb` | LabelMe 資料掃描、5 fold切分、YOLO/ViTPose 格式轉換 |
| `notebooks/pipeline/02_image_preprocessing.ipynb` | ViTPose training crops 前處理 |
| `notebooks/pipeline/03_ROI_model_training.ipynb` | 5 fold YOLO26n ROI 訓練與驗證 |
| `notebooks/pipeline/04_Landmark_model_training.ipynb` | 5 fold ViTPose 動態 sigma/灰階補邊訓練與彙整 |
| `notebooks/pipeline/05_testing.ipynb` | ROI 與 ViTPose 5 fold ensemble、盲測/GT 報告 |
| `notebooks/pipeline/06_Statistical_analysis.ipynb` | Clinical_Details_Raw 配對統計和 Bland–Altman 圖 |

### 設定與執行結果

| 路徑 | 用途 |
|---|---|
| `configs/paths.yaml` | train/test 資料根目錄；CLI 依流程覆蓋 mode，不改寫檔案 |
| `configs/roi_final.yaml` | 03 的 ROI 訓練參數 |
| `configs/landmark_final.yaml` | 04 的 base 與 `best_cfg_path_ver2` 訓練/augmentation 參數 |
| `configs/all_path.yaml` | 路徑盤點和待確認衝突，程式不會載入 |
| `executed/<flow>/<run-id>/` | Papermill 執行 Notebook 的複本和輸出；原 Notebook 不覆寫 |

