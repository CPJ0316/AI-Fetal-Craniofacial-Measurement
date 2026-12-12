# AI-Fetal-Craniofacial-Measurement

本專案整合胎兒顱顏 ROI 偵測、關鍵點量測、模型集成、統計分析，以及可於 Docker 執行的網頁推論工具。

## 語言

- [中文說明](README_ZH.md)
- [English documentation](README.md)

## 公開資料

- 影像資料：https://data.mendeley.com/datasets/n2rbrb9t4f/1
  - 本實驗主要使用影像中的 Standard 類型。
- 標註資料：https://drive.google.com/drive/folders/1AZGaey6pZW4CJ_GXEIVROhg_69YXJXb5?usp=sharing
  - `normal_non_standard`：相對較不標準或非正中矢狀面影像。
  - `normal_standard`：相對較標準或接近正中矢狀面影像。

## 專案目錄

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
│   └── README.md
└── .gitattributes
```

### 各資料夾用途

- `code/configs/`：資料路徑、ROI 最終參數、Landmark 最終參數與路徑盤點。
- `code/notebooks/pipeline/`：正式、可重現的 01–06 資料、訓練、測試與統計流程。
- `code/notebooks/experiments/`：只記錄實驗過程，例如 baseline、tuning、ablation、augmentation 和不同 loss。這些檔案不是正式 pipeline，需從 pipeline 執行。
- `code/scripts/`：Papermill 的訓練、測試與預測 CLI。
- `code/src/`：影像前處理、模型推論與評估共用模組。
- `tool/`：FastAPI + HTML/CSS/JavaScript 的 Docker 網頁推論工具。
- `tool/models/detect/`：五個 YOLO 權重。
- `tool/models/keypoint/`：五個 ViTPose 權重。
- `tool/static/`：網頁介面與前端程式。

## 初始資料放置方式

建議將下載的影像與標註放在專案外部，再修改 `code/configs/paths.yaml`：

```yaml
mode: 1
training_base_dir: "<training-data-root>"
testing_base_dir: "<testing-data-root>"
```

訓練資料根目錄需包含：

```text
<training-data-root>/
├── cannot_used/
├── normal_non_standard/
└── normal_standard/
```

每張 PNG 檔案需有同檔名的 LabelMe JSON，例如：

```text
001.png
001.json
```

不要將原始訓練影像直接放進 `tool/`；`tool/` 的資料夾只負責推論網站與模型權重。

## Python Pipeline 使用方式

以下指令從 `code/` 目錄執行。

### 環境安裝

```powershell
cd code
python -m pip install -r requirements.txt
python -m ipykernel install --user --name <kernel-name> --display-name "Python (<kernel-name>)"
```

03/04 訓練與 05 推論需 CUDA 版 PyTorch、CUDA GPU，以及可用的 Jupyter kernel。

### 訓練：01 → 02 → 03 → 04

```powershell
python scripts/run_train.py --config configs/paths.yaml --kernel <kernel-name>
```

- `01_translate_data_type.ipynb`：LabelMe 掃描、5 fold切分、YOLO/ViTPose 格式轉換。
- `02_image_preprocessing.ipynb`：ViTPose training crop 前處理。
- `03_ROI_model_training.ipynb`：訓練5 fold YOLO26n ROI 模型。
- `04_Landmark_model_training.ipynb`：訓練5 fold ViTPose Landmark 模型。

訓練產物：

```text
<training-data-root>/yolo_split_dataset/fold{i}.yaml
<training-data-root>/vitpose_train_split_dataset/fold{i}/...
<training-data-root>/vitpose_preprocessed_split_dataset/fold{i}/...

runs/detect/yolo26n_detection_Augmentation_ver1/yolo26n_fold{i}/weights/best.pt
result/ROI_detection/yolo26n_Augmentation_ver1.xlsx

result/Keypoint_detection/vitpose/fold{i}/best_vitpose.pth
result/Keypoint_detection/vitpose/fold{i}/train_history.csv
result/Keypoint_detection/vitpose/fold{i}/train_history.xlsx
```

### 有標註測試與統計：01 → 05(mode 2) → 06

```powershell
python scripts/run_test.py --config configs/paths.yaml --kernel <kernel-name>
```

必須先設定 `testing_base_dir`，並確認 03/04 已產生5 fold權重。

- `01`產生 YOLO 測試資料、ViTPose COCO JSON 和 ROI Excel。
- `05` mode 2 執行5 fold ROI/Landmark 測試。
- `06` 讀取 05 的 `Clinical_Details_Raw`，輸出配對統計與 Bland-Altman 圖。

測試產物：

```text
<testing-data-root>/pipeline_output/roi/
<testing-data-root>/pipeline_output/keypoint/vitpose_Ensemble_Academic_Report_V1.xlsx
<testing-data-root>/pipeline_output/statistical_analysis/clinical_statistics.xlsx
<testing-data-root>/pipeline_output/statistical_analysis/bland_altman_4_groups.png
```

### 盲測預測：05(mode 3)

```powershell
python scripts/run_predict.py `
  --input "<prediction-image-directory>" `
  --output "<prediction-output-directory>" `
  --config configs/paths.yaml `
  --kernel <kernel-name>
```

- `--input`：放置完整尺寸 PNG/JPG/JPEG 的資料夾；不遞迴掃描子資料夾。
- `--output`：預測產物根目錄。
- 輸出目錄非空時，必須加 `--overwrite`。
- mode 3 不讀取 GT，不執行 06 統計分析。

盲測產物：

```text
<prediction-output-directory>/roi/pose_keypoint_yolo26n.xlsx
<prediction-output-directory>/keypoint/Ensemble_5Fold_Clinical_Blind_Report_V1.xlsx
<prediction-output-directory>/roi/cut/
<prediction-output-directory>/roi/ensemble_6grid_plots/
```

## 工具使用方式

進入 `tool/`：

```powershell
cd tool
```

### 安裝 Git LFS 並取得模型權重

專案透過 Git LFS 管理十個模型權重：

```text
tool/models/**/*.pt
tool/models/**/*.pth
```

clone/pull 後請執行：

```powershell
git lfs install
git lfs pull
```

確認以下權重存在：

```text
tool/models/detect/yolo_fold1_best.pt  ~ yolo_fold5_best.pt
tool/models/keypoint/vitpose_fold1_best.pth  ~ vitpose_fold5_best.pth
```

### Docker Compose 啟動

```powershell
docker compose up --build -d
docker compose logs -f fetal-profile
```

看到 `Model ensemble loaded successfully` 與 `Application startup complete` 後，開啟：

<http://localhost:7860>

停止並移除：

```powershell
docker compose down
```

### Docker 直接建置

```powershell
docker build -t fetal-profile-web:latest .
docker run --rm -p 127.0.0.1:7860:7860 --name fetal-profile fetal-profile-web:latest
```

停止容器：

```powershell
docker stop fetal-profile
```

## Tool 網頁介面展示預留區

### UI 截圖

```text
[請在此放置介面首頁截圖]
[請在此放置影像上傳畫面截圖]
[請在此放置推論結果畫面截圖]
```

### 使用影片

- Demo 影片連結：[請填入 Google Drive / YouTube / OneDrive 連結]
- 建議影片內容：上傳影像、執行集成推論、檢視關鍵點與量測結果、下載匯出檔。

## experiments 資料夾說明

`code/notebooks/experiments/` 只用於紀錄實驗過程，包括 tuning、baseline、ablation、augmentation、alternative loss 和各版本比較。

這些 Notebook 不保證直接執行、不保證路徑一致，也不保證包含正式 pipeline 所需的所有依賴。正式可重現流程請使用 `code/notebooks/pipeline/` 和 `code/scripts/`。

## 工具與模型授權

請先閱讀：

- `tool/MODEL_LICENSES.txt`
- `tool/README.md`
- `tool/README_ZH.md`

公開發布前，需確認影像資料、標註資料、模型權重、工具程式與衍生產物的授權與再發布條件。

## 執行限制

完整訓練、測試與預測需要實際資料、權重、CUDA GPU、網路下載 pretrained backbone 的能力，以及可用 Jupyter kernel。CPU 推論可執行但較慢；GPU Docker 需要 NVIDIA Container Toolkit。

本工具僅供研究與量測輔助，不是醫療器材，不能取代合格醫療專業人員的判讀。
