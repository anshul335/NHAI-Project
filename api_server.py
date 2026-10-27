
from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, Union, Literal
import json
from pathlib import Path

from engines import YOLOv5Engine, YOLOv8Engine, YOLOv11Engine, YOLONASEngine, YOLO26Engine


app = FastAPI(
    title="NHAI No-Code CV Fire & Smoke Detection API",
    description="Multi-model YOLO training API with DVC versioning",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_PROJECT_DIR = "runs/no_code_projects"

ENGINES = {
    "yolov5": YOLOv5Engine(base_project_dir=BASE_PROJECT_DIR),
    "yolov8": YOLOv8Engine(base_project_dir=BASE_PROJECT_DIR),
    "yolov11": YOLOv11Engine(base_project_dir=BASE_PROJECT_DIR),
    "yolo26": YOLO26Engine(base_project_dir=BASE_PROJECT_DIR),
    "yolo_nas": YOLONASEngine(base_project_dir=BASE_PROJECT_DIR),
}

ModelFamily = Literal["yolov5", "yolov8", "yolov11", "yolo26", "yolo_nas"]


def get_engine(model_family: str):
    engine = ENGINES.get(model_family)
    if engine is None:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model family '{model_family}'. "
                   f"Valid options: {list(ENGINES.keys())}",
        )
    return engine


class TrainRequest(BaseModel):
    model_family: ModelFamily = Field(
        "yolov11",
        description="Which YOLO family to use: yolov5, yolov8, yolov11, yolo_nas",
    )
    experiment_name: str = Field(..., examples=["highway_fire_v1"])
    model_variant: str = Field("yolo11n.pt", examples=["yolov8s.pt", "yolo11s.pt", "yolov5s.pt"])
    data_yaml: str = Field(..., examples=["datasets/fire_smoke_initial/data.yaml"])
    epochs: int = Field(50, ge=1, le=1000)
    imgsz: int = Field(640, examples=[640])
    batch_size: int = Field(16, examples=[16])
    learning_rate: float = Field(0.01, examples=[0.01])
    optimizer: str = Field("auto", examples=["AdamW", "SGD", "auto"])
    patience: int = Field(15, examples=[15])
    device: Optional[Union[int, str]] = Field(
        None,
        description="GPU index or 'cpu'. None = auto-detect.",
        examples=[0, "cpu"],
    )
    dvc_track: bool = Field(True, description="Auto-track with DVC after training")


class ResumeRequest(BaseModel):
    model_family: ModelFamily = Field(
        "yolov11",
        description="Which YOLO family was used in the original training",
    )
    experiment_name: str = Field(..., examples=["highway_fire_v1"])


class IncrementalRequest(BaseModel):
    model_family: ModelFamily = Field("yolov11")
    new_experiment_name: str = Field(..., examples=["highway_fire_v2_incremental"])
    previous_best_weights: str = Field(
        ..., examples=["runs/no_code_projects/highway_fire_v1/weights/best.pt"]
    )
    new_data_yaml: str = Field(..., examples=["datasets/fire_smoke_batch2/data.yaml"])
    epochs: int = Field(30, ge=1, le=500)
    imgsz: int = Field(640, examples=[640])
    batch_size: int = Field(16, examples=[16])
    learning_rate: float = Field(0.001, examples=[0.001])
    freeze_layers: int = Field(10, ge=0, le=22)
    optimizer: str = Field("AdamW", examples=["AdamW", "SGD"])
    device: Optional[Union[int, str]] = Field(None, examples=[0, "cpu"])
    dvc_track: bool = Field(True)


class DVCTrackDatasetRequest(BaseModel):
    dataset_path: str = Field(..., examples=["datasets/fire_smoke_initial"])


class DVCTrackExperimentRequest(BaseModel):
    experiment_name: str = Field(..., examples=["highway_fire_v1"])
    model_family: ModelFamily = Field("yolov11")


class EvaluateRequest(BaseModel):
    model_family: ModelFamily = Field(
        "yolov11",
        description="Which YOLO family the model belongs to",
    )
    experiment_name: Optional[str] = Field(
        None,
        description="Experiment name to evaluate (uses best.pt from that run)",
        examples=["highway_fire_v1"],
    )
    weights_path: Optional[str] = Field(
        None,
        description="Explicit path to model weights (overrides experiment_name)",
        examples=["runs/no_code_projects/highway_fire_v1/weights/best.pt"],
    )
    data_yaml: str = Field(
        ...,
        description="Path to dataset YAML for validation/test split",
        examples=["datasets/fire_smoke_initial/data.yaml"],
    )
    eval_name: Optional[str] = Field(
        None,
        description="Custom name for this evaluation run (defaults to experiment_name)",
        examples=["highway_fire_v1_eval"],
    )
    imgsz: int = Field(640, examples=[640])
    batch_size: int = Field(16, examples=[16])
    conf_threshold: float = Field(
        0.25,
        ge=0.01, le=1.0,
        description="Confidence threshold for detections",
    )
    iou_threshold: float = Field(
        0.45,
        ge=0.01, le=1.0,
        description="IoU threshold for NMS",
    )
    device: Optional[Union[int, str]] = Field(None, examples=[0, "cpu"])


# ─── Health & Info Endpoints ─────────────────────────────────────────

@app.get("/")
def root():
    """API health check."""
    return {
        "status": "healthy",
        "api": "NHAI No-Code CV Fire & Smoke Detection",
        "version": "2.0.0",
        "supported_models": list(ENGINES.keys()),
    }


@app.get("/api/v1/models")
def list_supported_models():
    """List all supported model families and their valid variants."""
    return {
        family: {
            "family": engine.FAMILY,
            "valid_variants": engine.VALID_VARIANTS,
        }
        for family, engine in ENGINES.items()
    }


# ─── Training Endpoints ──────────────────────────────────────────────

@app.post("/api/v1/train")
def start_training(request: TrainRequest, background_tasks: BackgroundTasks):
    """Start a fresh training job using the selected model family."""
    engine = get_engine(request.model_family)

    # Validate model variant
    if not engine.validate_variant(request.model_variant):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid variant '{request.model_variant}' for {request.model_family}. "
                   f"Valid: {engine.VALID_VARIANTS}",
        )

    config = request.model_dump()
    background_tasks.add_task(engine.train_new_model, config)

    return {
        "message": f"Training started with {request.model_family} in the background.",
        "experiment_name": request.experiment_name,
        "model_family": request.model_family,
        "model_variant": request.model_variant,
        "device": engine.auto_detect_device(request.device),
        "status_endpoint": f"/api/v1/status/{request.experiment_name}",
    }


@app.post("/api/v1/resume")
def resume_training(request: ResumeRequest, background_tasks: BackgroundTasks):
    """Resume a crashed/interrupted training job from last.pt."""
    engine = get_engine(request.model_family)

    last_ckpt = Path(f"{BASE_PROJECT_DIR}/{request.experiment_name}/weights/last.pt")
    if not last_ckpt.exists():
        raise HTTPException(
            status_code=404,
            detail=f"No checkpoint at {last_ckpt}. Cannot resume.",
        )

    background_tasks.add_task(engine.resume_interrupted_training, request.experiment_name)

    return {
        "message": "Resuming training from last saved epoch.",
        "experiment_name": request.experiment_name,
        "model_family": request.model_family,
        "status_endpoint": f"/api/v1/status/{request.experiment_name}",
    }


@app.post("/api/v1/incremental-train")
def incremental_training(request: IncrementalRequest, background_tasks: BackgroundTasks):
    """Fine-tune a previously trained model ONLY on new data."""
    engine = get_engine(request.model_family)

    weights_path = Path(request.previous_best_weights)
    if not weights_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Previous weights not found at {weights_path}.",
        )

    config = request.model_dump()
    background_tasks.add_task(engine.incremental_train_new_data, config)

    return {
        "message": f"Incremental fine-tuning started with {request.model_family}.",
        "experiment_name": request.new_experiment_name,
        "model_family": request.model_family,
        "status_endpoint": f"/api/v1/status/{request.new_experiment_name}",
    }


# ─── Status & Monitoring Endpoints ───────────────────────────────────

@app.get("/api/v1/status/{experiment_name}")
def get_training_status(experiment_name: str):
    """Poll live epoch progress, mAP metrics, and checkpoint paths."""
    status_file = Path(f"{BASE_PROJECT_DIR}/{experiment_name}/status.json")
    if not status_file.exists():
        raise HTTPException(status_code=404, detail="Experiment not found.")

    with open(status_file, "r") as f:
        return json.load(f)


@app.get("/api/v1/experiments")
def list_experiments():
    """List ALL experiments across all model families with their status."""
    # Use any engine to list (they all share the same base_project_dir)
    engine = list(ENGINES.values())[0]
    return {"experiments": engine.list_experiments()}


# ─── Evaluation Endpoints ────────────────────────────────────────────

@app.post("/api/v1/evaluate")
def evaluate_model(request: EvaluateRequest, background_tasks: BackgroundTasks):
    """
    Run full model evaluation with detailed metrics:
    - Confusion matrix (raw + normalized)
    - Per-class precision, recall, F1-score, AP@50, AP@50-95
    - Aggregate mAP@50, mAP@50-95, mean precision, mean recall, mean F1
    - Inference speed benchmarks (preprocess, inference, postprocess ms, FPS)
    - Generated plots: confusion_matrix, PR_curve, P_curve, R_curve, F1_curve

    Results are saved to `evaluation_report.json` inside the experiment directory.
    """
    engine = get_engine(request.model_family)

    if not request.experiment_name and not request.weights_path:
        raise HTTPException(
            status_code=400,
            detail="Provide either 'experiment_name' or 'weights_path' to evaluate.",
        )

    config = request.model_dump()
    background_tasks.add_task(engine.evaluate_model, config)

    eval_name = request.eval_name or request.experiment_name or "eval"
    return {
        "message": f"Evaluation started with {request.model_family} in the background.",
        "eval_name": eval_name,
        "model_family": request.model_family,
        "device": engine.auto_detect_device(request.device),
        "status_endpoint": f"/api/v1/status/{eval_name}",
        "report_endpoint": f"/api/v1/evaluate/{eval_name}",
    }


@app.get("/api/v1/evaluate/{experiment_name}")
def get_evaluation_report(experiment_name: str):
    """
    Retrieve a previously computed evaluation report.
    Returns the full JSON report with confusion matrix, per-class metrics,
    aggregate metrics, speed benchmarks, and plot file paths.
    """
    report_path = Path(f"{BASE_PROJECT_DIR}/{experiment_name}/evaluation_report.json")
    if not report_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"No evaluation report found for '{experiment_name}'. "
                   f"Run POST /api/v1/evaluate first.",
        )

    with open(report_path, "r") as f:
        return json.load(f)


# ─── DVC Versioning Endpoints ────────────────────────────────────────

@app.post("/api/v1/dvc/track-dataset")
def dvc_track_dataset(request: DVCTrackDatasetRequest):
    """Track a dataset directory with DVC."""
    engine = list(ENGINES.values())[0]  # DVC ops are model-agnostic
    result = engine.dvc_track_dataset(request.dataset_path)
    if not result.get("success"):
        raise HTTPException(status_code=500, detail=result.get("error", "DVC tracking failed"))
    return {"message": "Dataset tracked with DVC.", "details": result}


@app.post("/api/v1/dvc/track-experiment")
def dvc_track_experiment(request: DVCTrackExperimentRequest):
    """Track an experiment's weights & metrics with DVC."""
    engine = get_engine(request.model_family)
    results = engine.dvc_track_experiment(request.experiment_name)
    return {"message": "Experiment tracked with DVC.", "details": results}


@app.get("/api/v1/dvc/status")
def dvc_status():
    """Check DVC status (any tracked files that changed)."""
    import subprocess
    try:
        result = subprocess.run(
            ["dvc", "status"],
            capture_output=True, text=True, timeout=30,
        )
        return {
            "dvc_installed": True,
            "status": result.stdout.strip() or "Everything is up to date.",
            "errors": result.stderr.strip() if result.returncode != 0 else None,
        }
    except FileNotFoundError:
        return {
            "dvc_installed": False,
            "error": "DVC is not installed. Run: pip install dvc",
        }
    except subprocess.TimeoutExpired:
        return {"error": "DVC status command timed out"}