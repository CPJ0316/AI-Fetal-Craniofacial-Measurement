# Fetal Ultrasound Facial Measurement Tool (Docker)

[中文說明](README_ZH.md)

This folder is a ready-to-build Docker package for a web app: a FastAPI backend and a plain HTML/CSS/JavaScript frontend, with the inference code and model weights included. Gradio is not required.

> This tool is intended for research and measurement support only. It is not a medical device and does not replace review by qualified clinical professionals.

## Usage

**Requirements:** Docker Desktop running with Linux containers, an internet connection (needed for the first build and startup), and enough memory to load the 10 models.

Enter this folder first (commands below are PowerShell; adapt them for other shells):

```powershell
cd tool
```

### Option 1: Docker Compose

```powershell
docker compose up --build -d
docker compose logs -f fetal-profile
```

Wait for `Model ensemble loaded successfully` and `Application startup complete` in the logs, then open <http://localhost:7860>.

- `Ctrl+C` only stops following the logs; the container keeps running in the background.
- To stop and remove the container: `docker compose down`

### Option 2: docker build / run

```powershell
docker build -t fetal-profile-web:latest .
docker run --rm -p 127.0.0.1:7860:7860 --name fetal-profile fetal-profile-web:latest
```

Open <http://localhost:7860>. To stop the container: `docker stop fetal-profile`

## File overview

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

| File | Description |
|---|---|
| `Dockerfile` | Image build recipe: starts from `python:3.10-slim`, installs system libraries and `requirements.txt`, copies the code and models, and serves the app with `uvicorn` on port 7860. It must be built together with the other files in this folder and is not usable on its own. |
| `docker-compose.yml` | Run configuration: service name `fetal-profile`, image name `fetal-profile-web:latest`, published port 7860. |
| `.dockerignore` | Files excluded from the Docker build context. |
| `.gitignore` | Files excluded from Git version control. |
| `main.py` | FastAPI app: serves the frontend, the inference API (`/api/predict`), model status (`/api/status`), and three exports (Excel, LabelMe, info images). |
| `inference_engine.py` | Inference core: YOLO ROI detection, ViTPose keypoint detection (5-fold ensemble), angle and distance measurements, result text, and drawing. |
| `requirements.txt` | Python dependencies. |
| `MODEL_LICENSES.txt` | Reminder to verify redistribution terms before publishing (not a license). |
| `README.md` / `README_ZH.md` | English / Chinese usage guides. |
| `models/detect/` | 5 YOLO weights: `yolo_fold1_best.pt` to `yolo_fold5_best.pt`. |
| `models/keypoint/` | 5 ViTPose weights: `vitpose_fold1_best.pth` to `vitpose_fold5_best.pth`. |
| `static/index.html` | Web interface structure. |
| `static/styles.css` | Layout and styling. |
| `static/diagnosis.css` | Warning/normal colors and normal-range labels for the result summary. |
| `static/app.js` | Frontend logic: selecting and dropping images, calling the API, showing results, and downloading exports. |

If you replace the model weights, keep the filenames above or update the paths in `main.py`.

## Notes

- Each time a new container is created, startup needs internet access to download the pretrained ViT backbone weights; model loading may fail offline. Rely on the log line `Model ensemble loaded successfully`. The "Models ready" indicator in the page only means the weight files exist.
- The service has no login, TLS, or production-grade upload protection, so do not expose it directly to the internet. The `docker run` example binds to localhost only, while the Compose file publishes port 7860 on all network interfaces of the Docker host.
- Text in the interface such as "Processed locally" applies only when you run the app on your own computer. If deployed on another host, images are sent to that host for processing.
- Web limits: 25 MB per image, up to 100 images per request, 250 MB total per request.
- CPU-only containers are slow for inference. To use a GPU, you need the NVIDIA Container Toolkit and must run the container with `--gpus all`.
