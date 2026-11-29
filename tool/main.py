"""Local web interface for the fetal ultrasound measurement tool."""

import base64
import io
import json
import threading
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
MODEL_DIR = BASE_DIR / "models"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}
MAX_IMAGE_BYTES = 25 * 1024 * 1024
MAX_TOTAL_BYTES = 250 * 1024 * 1024
MAX_IMAGE_COUNT = 100

YOLO_MODEL_PATHS = [MODEL_DIR / "detect" / f"yolo_fold{i}_best.pt" for i in range(1, 6)]
VITPOSE_MODEL_PATHS = [MODEL_DIR / "keypoint" / f"vitpose_fold{i}_best.pth" for i in range(1, 6)]

app = FastAPI(title="Fetal Ultrasound Measurement Tool", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

_engine: Any = None
_inference_lock = threading.Lock()


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
def status() -> dict[str, Any]:
    missing = [str(path.relative_to(BASE_DIR)) for path in YOLO_MODEL_PATHS + VITPOSE_MODEL_PATHS if not path.is_file()]
    return {
        "ready": not missing,
        "missing_models": missing,
        "engine_loaded": _engine is not None,
    }


def _load_engine():
    global _engine
    if _engine is not None:
        return _engine

    missing = [path for path in YOLO_MODEL_PATHS + VITPOSE_MODEL_PATHS if not path.is_file()]
    if missing:
        raise HTTPException(
            status_code=503,
            detail="Model weights are incomplete. Place the required files in web/models as described in README.md.",
        )

    try:
        from inference_engine import FetalMeasurementEngine

        _engine = FetalMeasurementEngine(
            yolo_model_paths=[str(path) for path in YOLO_MODEL_PATHS],
            vitpose_model_paths=[str(path) for path in VITPOSE_MODEL_PATHS],
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Failed to load models: {exc}") from exc
    return _engine


def _decode_upload(filename: str, content: bytes) -> np.ndarray:
    if Path(filename).suffix.lower() not in IMAGE_EXTENSIONS:
        raise HTTPException(status_code=415, detail=f"Unsupported image format: {filename}")
    if not content:
        raise HTTPException(status_code=400, detail=f"The file is empty: {filename}")
    image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail=f"Could not read image: {filename}")
    return image


def _json_number(value: Any):
    number = float(value)
    return number if np.isfinite(number) else None


def _predict_files(contents: list[tuple[str, bytes]]) -> list[dict[str, Any]]:
    global _engine
    with _inference_lock:
        engine = _load_engine()
        results = []
        from inference_engine import (
            COLOR_PRED,
            draw_keypoint_circles,
            draw_keypoints_and_geometry,
            draw_measurements_on_image,
            draw_roi,
        )

        for index, (filename, content) in enumerate(contents):
            image = _decode_upload(filename, content)
            result = engine.predict(image)
            annotated = image.copy()
            if result.get("roi_box") is not None:
                draw_roi(annotated, result["roi_box"])
            if result.get("kpt_vis") is not None and result["kpt_vis"].sum() > 0:
                draw_keypoints_and_geometry(
                    annotated, result["kpt_coords"], result["kpt_vis"], color=COLOR_PRED
                )
                draw_keypoint_circles(
                    annotated, result["kpt_coords"], result["kpt_vis"], color=COLOR_PRED, radius=3
                )
            draw_measurements_on_image(
                annotated,
                result.get("clinical", {}),
                result.get("kpt_coords"),
                result.get("kpt_vis"),
                img_name=filename,
            )
            success, encoded = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if not success:
                raise HTTPException(status_code=500, detail=f"Could not generate preview image: {filename}")

            clinical = result.get("clinical", {})
            coords = result.get("kpt_coords")
            visibility = result.get("kpt_vis")
            results.append(
                {
                    "id": index,
                    "filename": Path(filename).name,
                    "det_success": bool(result.get("det_success")),
                    "roi_box": [float(value) for value in result["roi_box"]]
                    if result.get("roi_box") is not None
                    else None,
                    "keypoints": coords.tolist() if coords is not None else [],
                    "visibility": visibility.tolist() if visibility is not None else [],
                    "clinical": {key: _json_number(value) for key, value in clinical.items()},
                    "diagnosis": result.get("diagnosis", ""),
                    "annotated_image": base64.b64encode(encoded.tobytes()).decode("ascii"),
                }
            )
    return results


@app.post("/api/predict")
async def predict(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    if not files:
        raise HTTPException(status_code=400, detail="Select at least one image.")
    if len(files) > MAX_IMAGE_COUNT:
        raise HTTPException(status_code=413, detail=f"You can process up to {MAX_IMAGE_COUNT} images at a time.")

    contents = []
    total_bytes = 0
    for upload in files:
        content = await upload.read()
        if len(content) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail=f"The per-image limit is 25 MB: {upload.filename}")
        total_bytes += len(content)
        if total_bytes > MAX_TOTAL_BYTES:
            raise HTTPException(status_code=413, detail="The total upload limit is 250 MB per request.")
        contents.append((upload.filename or "image", content))

    results = await run_in_threadpool(_predict_files, contents)
    return {"results": results}


def _export_inputs(files: list[UploadFile], results_json: str):
    try:
        results = json.loads(results_json)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Invalid results payload.") from exc
    if not isinstance(results, list) or len(results) != len(files):
        raise HTTPException(status_code=400, detail="The number of uploaded images does not match the number of results.")
    return results


def _excel_bytes(results: list[dict[str, Any]]) -> bytes:
    from inference_engine import CLI_NAMES, KPT_NAMES

    rows = []
    for index, result in enumerate(results, start=1):
        row = {
            "Index": index,
            "Image_Name": result.get("filename", ""),
            "ROI_x1": np.nan,
            "ROI_y1": np.nan,
            "ROI_x2": np.nan,
            "ROI_y2": np.nan,
            "Det_Success": result.get("det_success", False),
        }
        roi = result.get("roi_box")
        if roi:
            row.update(dict(zip(("ROI_x1", "ROI_y1", "ROI_x2", "ROI_y2"), roi)))
        for point_index, name in enumerate(KPT_NAMES):
            point_visible = result.get("visibility", [])
            points = result.get("keypoints", [])
            visible = point_index < len(point_visible) and point_visible[point_index] > 0
            row[f"{name}_x"] = points[point_index][0] if visible else np.nan
            row[f"{name}_y"] = points[point_index][1] if visible else np.nan
        for name in CLI_NAMES:
            row[name] = result.get("clinical", {}).get(name)
        row["Diagnosis"] = result.get("diagnosis", "")
        rows.append(row)

    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        pd.DataFrame(rows).to_excel(writer, sheet_name="Prediction_Results", index=False)
    return output.getvalue()


def _zip_response(output: io.BytesIO, filename: str) -> StreamingResponse:
    output.seek(0)
    return StreamingResponse(
        output,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/api/export/excel")
async def export_excel(
    files: list[UploadFile] = File(...), results_json: str = Form(...)
) -> StreamingResponse:
    results = _export_inputs(files, results_json)
    content = await run_in_threadpool(_excel_bytes, results)
    return StreamingResponse(
        io.BytesIO(content),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": 'attachment; filename="prediction_results.xlsx"'},
    )


@app.post("/api/export/labelme")
async def export_labelme(
    files: list[UploadFile] = File(...), results_json: str = Form(...)
) -> StreamingResponse:
    results = _export_inputs(files, results_json)
    # Read uploads before moving the CPU-bound archive work to a worker thread.
    contents = [(upload.filename or "image", await upload.read()) for upload in files]

    def make_archive() -> io.BytesIO:
        from inference_engine import build_labelme_json

        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
            for index, ((filename, content), result) in enumerate(zip(contents, results), start=1):
                image = _decode_upload(filename, content)
                image_name = f"{index:03d}_{Path(filename).name}"
                json_name = f"{index:03d}_{Path(filename).stem}.json"
                annotation = build_labelme_json(
                    img_path=image_name,
                    img_shape=image.shape,
                    roi_box=result.get("roi_box"),
                    kpt_coords=np.asarray(result.get("keypoints", []), dtype=np.float32),
                    vis_mask=np.asarray(result.get("visibility", []), dtype=np.float32),
                    clinical=result.get("clinical", {}),
                    img_base64=base64.b64encode(content).decode("ascii"),
                )
                bundle.writestr(image_name, content)
                bundle.writestr(json_name, json.dumps(annotation, ensure_ascii=False, indent=2))
        return archive

    return _zip_response(await run_in_threadpool(make_archive), "labelme_annotations.zip")


@app.post("/api/export/info-images")
async def export_info_images(
    files: list[UploadFile] = File(...), results_json: str = Form(...)
) -> StreamingResponse:
    results = _export_inputs(files, results_json)
    contents = [(upload.filename or "image", await upload.read()) for upload in files]

    def make_archive() -> io.BytesIO:
        from inference_engine import (
            COLOR_PRED,
            build_info_image,
            draw_keypoint_circles,
            draw_keypoints_and_geometry,
            draw_measurements_on_image,
            draw_roi,
        )

        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
            for index, ((filename, content), result) in enumerate(zip(contents, results), start=1):
                image = _decode_upload(filename, content)
                coords = np.asarray(result.get("keypoints", []), dtype=np.float32)
                visibility = np.asarray(result.get("visibility", []), dtype=np.float32)
                clinical = {
                    key: np.nan if value is None else float(value)
                    for key, value in result.get("clinical", {}).items()
                }
                annotated = image.copy()
                if result.get("roi_box") is not None:
                    draw_roi(annotated, result["roi_box"])
                if visibility.size and visibility.sum() > 0:
                    draw_keypoints_and_geometry(annotated, coords, visibility, color=COLOR_PRED)
                    draw_keypoint_circles(annotated, coords, visibility, color=COLOR_PRED, radius=3)
                draw_measurements_on_image(annotated, clinical, coords, visibility, img_name=filename)
                info_image = build_info_image(
                    image, annotated, clinical, result.get("diagnosis", ""), img_name=filename
                )
                success, encoded = cv2.imencode(".png", info_image)
                if success:
                    output_name = f"{index:03d}_{Path(filename).stem}_info.png"
                    bundle.writestr(output_name, encoded.tobytes())
        return archive

    return _zip_response(await run_in_threadpool(make_archive), "info_images.zip")


@app.on_event("startup")
def preload_models() -> None:
    """Load the ensemble once at container startup instead of on the first request."""
    try:
        _load_engine()
        print("Model ensemble loaded successfully.", flush=True)
    except HTTPException as exc:
        print(f"Model ensemble was not loaded at startup: {exc.detail}", flush=True)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)