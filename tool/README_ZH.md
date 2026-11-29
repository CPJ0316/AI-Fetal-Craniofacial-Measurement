# 胎兒顏面超音波量測工具（Docker 版）

[English](README.md)

本資料夾提供可用 Docker 直接建置與執行的網站：FastAPI 後端 + 純 HTML/CSS/JavaScript 前端，內含推論程式與模型權重，不需要 Gradio。

> 本工具僅供研究與量測輔助，不是醫療器材，不能取代合格醫療專業人員的判讀。

## 使用方式

**需求**：已啟動的 Docker Desktop（使用 Linux containers）、可連網（首次建置與啟動需要）、足夠記憶體載入 10 個模型。

請先進入本資料夾（以下指令為 PowerShell，其他 shell 請自行對應）：

```powershell
cd tool
```

### 方式一：Docker Compose

```powershell
docker compose up --build -d
docker compose logs -f fetal-profile
```

等日誌出現 `Model ensemble loaded successfully` 與 `Application startup complete` 後，開啟 <http://localhost:7860>。

- `Ctrl+C` 只會停止追蹤日誌，容器仍在背景執行。
- 停止並移除容器：`docker compose down`

### 方式二：docker build / run

```powershell
docker build -t fetal-profile-web:latest .
docker run --rm -p 127.0.0.1:7860:7860 --name fetal-profile fetal-profile-web:latest
```

開啟 <http://localhost:7860>。停止容器：`docker stop fetal-profile`

## 檔案說明

```text
tool/
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── .gitignore
├── main.py
├── inference_engine.py
├── requirements.txt
├── MODEL_LICENSES.txt
├── README.md
├── README_ZH.md
├── models/
│   ├── detect/
│   └── keypoint/
└── static/
    ├── index.html
    ├── styles.css
    ├── diagnosis.css
    └── app.js
```

| 檔案 | 說明 |
|---|---|
| `Dockerfile` | 映像檔建置設定：以 `python:3.10-slim` 為基礎、安裝系統函式庫與 `requirements.txt`、複製程式與模型，並以 `uvicorn` 在 7860 埠啟動服務。需搭配本資料夾其他檔案一起建置，不能單獨使用。 |
| `docker-compose.yml` | 啟動設定：服務名稱 `fetal-profile`、映像名稱 `fetal-profile-web:latest`、對外埠 7860。 |
| `.dockerignore` | 建置映像檔時排除的檔案。 |
| `.gitignore` | Git 版本控制排除的檔案。 |
| `main.py` | FastAPI 應用：託管前端頁面、提供推論 API（`/api/predict`）、模型狀態（`/api/status`）與三種匯出（Excel、LabelMe、資訊圖）。 |
| `inference_engine.py` | 推論核心：YOLO 偵測 ROI、ViTPose 關鍵點偵測（5-fold 集成）、角度與距離量測、結果文字與繪圖。 |
| `requirements.txt` | Python 相依套件。 |
| `MODEL_LICENSES.txt` | 再發布前的授權確認提醒（不是授權文件）。 |
| `README.md` / `README_ZH.md` | 英文／中文使用說明。 |
| `models/detect/` | 5 個 YOLO 權重：`yolo_fold1_best.pt` ～ `yolo_fold5_best.pt`。 |
| `models/keypoint/` | 5 個 ViTPose 權重：`vitpose_fold1_best.pth` ～ `vitpose_fold5_best.pth`。 |
| `static/index.html` | 網頁介面結構。 |
| `static/styles.css` | 網頁版面與樣式。 |
| `static/diagnosis.css` | 結果摘要的警告／正常顏色與正常範圍標籤樣式。 |
| `static/app.js` | 前端邏輯：選擇與拖放影像、呼叫 API、顯示結果、下載匯出檔。 |

若更換模型權重，請維持上述檔名，否則需同步修改 `main.py` 中的路徑。

## 注意事項

- 每次建立新容器時，啟動階段需要連網下載 ViT backbone 的預訓練權重；離線環境可能無法完成模型載入。請以日誌出現 `Model ensemble loaded successfully` 為準，網頁上的「Models ready」只代表權重檔案存在。
- 此服務沒有登入、TLS 或正式的上傳防護，請勿直接暴露在公開網路。`docker run` 範例只綁定本機；Compose 設定會將 7860 埠發布到 Docker 主機的所有網路介面。
- 網頁上「Processed locally」等說明，僅適用於在自己的電腦上執行；若部署在其他主機，影像會被傳送到該主機處理。
- 網頁限制：單張影像 25 MB、一次最多 100 張、單次上傳總量 250 MB。
- 一般 CPU 容器推論較慢；若要使用 GPU，需有 NVIDIA Container Toolkit 並以 `--gpus all` 執行。
