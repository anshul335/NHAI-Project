#!/usr/bin/env python3
"""
NHAI No-Code CV Fire & Smoke Detection — Google Colab GPU Runner
================================================================
Interactive runner supporting YOLOv8, YOLO11, YOLOv5, and YOLO-NAS.
Allows selecting model family, model variant, training mode, epochs,
and dataset interactively or via command-line arguments.

Works standalone in Google Colab (with free GPU) or locally.
"""

import os
import sys
import json
import time
import shutil
import argparse
from pathlib import Path
from datetime import datetime, timezone

# Optional imports handled gracefully
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import cv2
    import numpy as np
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False


# ==============================================================================
# 1. Self-Contained Engine Classes (Fully compatible with project engines)
# ==============================================================================

class BaseYOLOEngine:
    FAMILY = "base"
    VALID_VARIANTS: list[str] = []

    def __init__(self, base_project_dir: str = "runs/no_code_projects"):
        self.base_project_dir = Path(base_project_dir)
        self.base_project_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def auto_detect_device(requested_device=None) -> str:
        if not TORCH_AVAILABLE:
            return "cpu"
        if requested_device is not None and str(requested_device).lower() == "cpu":
            return "cpu"
        if torch.cuda.is_available():
            gpu_idx = int(requested_device) if requested_device is not None and str(requested_device).isdigit() else 0
            if gpu_idx < torch.cuda.device_count():
                return str(gpu_idx)
            return "0"
        return "cpu"

    def _get_experiment_dir(self, experiment_name: str) -> Path:
        exp_dir = self.base_project_dir / experiment_name
        exp_dir.mkdir(parents=True, exist_ok=True)
        return exp_dir

    def _get_status_file(self, experiment_name: str) -> Path:
        return self._get_experiment_dir(experiment_name) / "status.json"

    def _update_status(self, experiment_name: str, data: dict):
        status_file = self._get_status_file(experiment_name)
        current_status = {}
        if status_file.exists():
            try:
                with open(status_file, "r") as f:
                    current_status = json.load(f)
            except Exception:
                pass
        data["updated_at"] = datetime.now(timezone.utc).isoformat()
        data["model_family"] = self.FAMILY
        current_status.update(data)
        with open(status_file, "w") as f:
            json.dump(current_status, f, indent=4)

    def get_status(self, experiment_name: str) -> dict:
        status_file = self._get_status_file(experiment_name)
        if not status_file.exists():
            return None
        with open(status_file, "r") as f:
            return json.load(f)

    def _create_epoch_callback(self, experiment_name: str):
        def on_fit_epoch_end(trainer):
            current_epoch = trainer.epoch + 1
            total_epochs = trainer.epochs
            metrics = getattr(trainer, "metrics", {}) or {}

            # Ultralytics metric keys can vary slightly between versions
            map50 = metrics.get("metrics/mAP50(B)", metrics.get("metrics/mAP_0.5", 0.0))
            map50_95 = metrics.get("metrics/mAP50-95(B)", metrics.get("metrics/mAP_0.5:0.95", 0.0))
            precision = metrics.get("metrics/precision(B)", metrics.get("metrics/precision", 0.0))
            recall = metrics.get("metrics/recall(B)", metrics.get("metrics/recall", 0.0))

            status_payload = {
                "state": "running",
                "current_epoch": current_epoch,
                "total_epochs": total_epochs,
                "progress_percent": round((current_epoch / total_epochs) * 100, 2),
                "metrics": {
                    "mAP50": round(float(map50), 4),
                    "mAP50-95": round(float(map50_95), 4),
                    "precision": round(float(precision), 4),
                    "recall": round(float(recall), 4),
                },
                "last_checkpoint": str(getattr(trainer, "last", "")),
                "best_checkpoint": str(getattr(trainer, "best", "")),
            }
            self._update_status(experiment_name, status_payload)
            print(f"  [Epoch {current_epoch}/{total_epochs}] "
                  f"mAP50: {status_payload['metrics']['mAP50']} | "
                  f"mAP50-95: {status_payload['metrics']['mAP50-95']} | "
                  f"Precision: {status_payload['metrics']['precision']} | "
                  f"Recall: {status_payload['metrics']['recall']}")
        return on_fit_epoch_end

    def dvc_track_experiment(self, experiment_name: str):
        """Track experiment artifacts with DVC if available."""
        import subprocess
        exp_dir = self._get_experiment_dir(experiment_name)
        weights_dir = exp_dir / "weights"
        metrics_file = exp_dir / "status.json"

        tracked_paths = []
        if weights_dir.exists():
            tracked_paths.append(str(weights_dir))
        if metrics_file.exists():
            tracked_paths.append(str(metrics_file))

        for path in tracked_paths:
            try:
                subprocess.run(["dvc", "add", path], capture_output=True, text=True, timeout=60)
            except Exception:
                pass  # DVC is optional in Colab test runs


class YOLOv8Engine(BaseYOLOEngine):
    FAMILY = "yolov8"
    VALID_VARIANTS = [
        "yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt",
        "yolov8n-seg.pt", "yolov8s-seg.pt", "yolov8m-seg.pt",
        "yolov8n-cls.pt", "yolov8s-cls.pt",
    ]

    def train_new_model(self, config: dict):
        from ultralytics import YOLO
        exp_name = config.get("experiment_name", "yolov8_exp")
        model_variant = config.get("model_variant", "yolov8n.pt")
        device = self.auto_detect_device(config.get("device"))

        print(f"\n🚀 Initializing YOLOv8 ({model_variant}) on device: {device}")
        self._update_status(exp_name, {
            "state": "initializing",
            "mode": "fresh_training",
            "model_variant": model_variant,
            "device": device,
        })

        model = YOLO(model_variant)
        model.add_callback("on_fit_epoch_end", self._create_epoch_callback(exp_name))

        results = model.train(
            data=config["data_yaml"],
            project=str(self.base_project_dir),
            name=exp_name,
            exist_ok=True,
            epochs=config.get("epochs", 2),
            imgsz=config.get("imgsz", 640),
            batch=config.get("batch_size", 16),
            lr0=config.get("learning_rate", 0.01),
            optimizer=config.get("optimizer", "auto"),
            patience=config.get("patience", 15),
            save=True,
            save_period=config.get("save_period", 1),
            device=device,
            verbose=True,
        )

        self._update_status(exp_name, {"state": "completed"})
        if config.get("dvc_track", False):
            self.dvc_track_experiment(exp_name)
        return {"status": "success", "experiment": exp_name, "results": results}

    def resume_interrupted_training(self, experiment_name: str):
        from ultralytics import YOLO
        last_ckpt = self.base_project_dir / experiment_name / "weights" / "last.pt"
        if not last_ckpt.exists():
            raise FileNotFoundError(f"Checkpoint not found at: {last_ckpt}")

        self._update_status(experiment_name, {"state": "resuming", "mode": "resume"})
        model = YOLO(str(last_ckpt))
        model.add_callback("on_fit_epoch_end", self._create_epoch_callback(experiment_name))
        results = model.train(resume=True)
        self._update_status(experiment_name, {"state": "completed"})
        return {"status": "resumed_and_completed", "experiment": experiment_name}

    def incremental_train_new_data(self, config: dict):
        from ultralytics import YOLO
        exp_name = config["new_experiment_name"]
        previous_weights = Path(config["previous_best_weights"])
        device = self.auto_detect_device(config.get("device"))

        if not previous_weights.exists():
            raise FileNotFoundError(f"Weights not found at: {previous_weights}")

        self._update_status(exp_name, {
            "state": "initializing",
            "mode": "incremental_learning",
            "base_weights": str(previous_weights),
            "device": device,
        })
        model = YOLO(str(previous_weights))
        model.add_callback("on_fit_epoch_end", self._create_epoch_callback(exp_name))

        freeze_layers = config.get("freeze_layers", 10)
        results = model.train(
            data=config["new_data_yaml"],
            project=str(self.base_project_dir),
            name=exp_name,
            exist_ok=True,
            epochs=config.get("epochs", 2),
            imgsz=config.get("imgsz", 640),
            batch=config.get("batch_size", 16),
            lr0=config.get("learning_rate", 0.001),
            freeze=freeze_layers,
            optimizer=config.get("optimizer", "AdamW"),
            device=device,
            verbose=True,
        )
        self._update_status(exp_name, {"state": "completed"})
        return {"status": "success", "experiment": exp_name}


class YOLOv11Engine(BaseYOLOEngine):
    FAMILY = "yolov11"
    VALID_VARIANTS = [
        "yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolo11l.pt", "yolo11x.pt",
        "yolo11n-seg.pt", "yolo11s-seg.pt", "yolo11m-seg.pt",
        "yolo11n-cls.pt", "yolo11s-cls.pt",
    ]

    def train_new_model(self, config: dict):
        from ultralytics import YOLO
        exp_name = config.get("experiment_name", "yolo11_exp")
        model_variant = config.get("model_variant", "yolo11n.pt")
        device = self.auto_detect_device(config.get("device"))

        print(f"\n🚀 Initializing YOLO11 ({model_variant}) on device: {device}")
        self._update_status(exp_name, {
            "state": "initializing",
            "mode": "fresh_training",
            "model_variant": model_variant,
            "device": device,
        })

        model = YOLO(model_variant)
        model.add_callback("on_fit_epoch_end", self._create_epoch_callback(exp_name))

        results = model.train(
            data=config["data_yaml"],
            project=str(self.base_project_dir),
            name=exp_name,
            exist_ok=True,
            epochs=config.get("epochs", 2),
            imgsz=config.get("imgsz", 640),
            batch=config.get("batch_size", 16),
            lr0=config.get("learning_rate", 0.01),
            optimizer=config.get("optimizer", "auto"),
            patience=config.get("patience", 15),
            save=True,
            save_period=config.get("save_period", 1),
            device=device,
            verbose=True,
        )
        self._update_status(exp_name, {"state": "completed"})
        if config.get("dvc_track", False):
            self.dvc_track_experiment(exp_name)
        return {"status": "success", "experiment": exp_name, "results": results}

    def resume_interrupted_training(self, experiment_name: str):
        from ultralytics import YOLO
        last_ckpt = self.base_project_dir / experiment_name / "weights" / "last.pt"
        if not last_ckpt.exists():
            raise FileNotFoundError(f"Checkpoint not found at: {last_ckpt}")
        model = YOLO(str(last_ckpt))
        model.add_callback("on_fit_epoch_end", self._create_epoch_callback(experiment_name))
        results = model.train(resume=True)
        self._update_status(experiment_name, {"state": "completed"})
        return {"status": "resumed_and_completed", "experiment": experiment_name}

    def incremental_train_new_data(self, config: dict):
        from ultralytics import YOLO
        exp_name = config["new_experiment_name"]
        previous_weights = Path(config["previous_best_weights"])
        device = self.auto_detect_device(config.get("device"))

        if not previous_weights.exists():
            raise FileNotFoundError(f"Weights not found at: {previous_weights}")

        model = YOLO(str(previous_weights))
        model.add_callback("on_fit_epoch_end", self._create_epoch_callback(exp_name))
        results = model.train(
            data=config["new_data_yaml"],
            project=str(self.base_project_dir),
            name=exp_name,
            exist_ok=True,
            epochs=config.get("epochs", 2),
            imgsz=config.get("imgsz", 640),
            batch=config.get("batch_size", 16),
            lr0=config.get("learning_rate", 0.001),
            freeze=config.get("freeze_layers", 10),
            optimizer=config.get("optimizer", "AdamW"),
            device=device,
            verbose=True,
        )
        self._update_status(exp_name, {"state": "completed"})
        return {"status": "success", "experiment": exp_name}


class YOLOv5Engine(BaseYOLOEngine):
    FAMILY = "yolov5"
    VALID_VARIANTS = [
        "yolov5n.pt", "yolov5s.pt", "yolov5m.pt", "yolov5l.pt", "yolov5x.pt",
        "yolov5n6.pt", "yolov5s6.pt", "yolov5m6.pt", "yolov5l6.pt", "yolov5x6.pt",
    ]

    def train_new_model(self, config: dict):
        from ultralytics import YOLO
        exp_name = config.get("experiment_name", "yolov5_exp")
        model_variant = config.get("model_variant", "yolov5s.pt")
        device = self.auto_detect_device(config.get("device"))

        print(f"\n🚀 Initializing YOLOv5 ({model_variant}) on device: {device}")
        self._update_status(exp_name, {
            "state": "initializing",
            "mode": "fresh_training",
            "model_variant": model_variant,
            "device": device,
        })

        model = YOLO(model_variant)
        model.add_callback("on_fit_epoch_end", self._create_epoch_callback(exp_name))
        results = model.train(
            data=config["data_yaml"],
            project=str(self.base_project_dir),
            name=exp_name,
            exist_ok=True,
            epochs=config.get("epochs", 2),
            imgsz=config.get("imgsz", 640),
            batch=config.get("batch_size", 16),
            lr0=config.get("learning_rate", 0.01),
            optimizer=config.get("optimizer", "SGD"),
            patience=config.get("patience", 15),
            save=True,
            save_period=config.get("save_period", 1),
            device=device,
            verbose=True,
        )
        self._update_status(exp_name, {"state": "completed"})
        return {"status": "success", "experiment": exp_name, "results": results}


class YOLONASEngine(BaseYOLOEngine):
    FAMILY = "yolo_nas"
    VALID_VARIANTS = ["yolo_nas_s.pt", "yolo_nas_m.pt", "yolo_nas_l.pt"]

    def train_new_model(self, config: dict):
        from ultralytics import NAS
        exp_name = config.get("experiment_name", "yolo_nas_exp")
        model_variant = config.get("model_variant", "yolo_nas_s.pt")
        device = self.auto_detect_device(config.get("device"))
        nas_variant = model_variant.replace(".pt", "")

        print(f"\n🚀 Initializing YOLO-NAS ({nas_variant}) on device: {device}")
        self._update_status(exp_name, {
            "state": "initializing",
            "mode": "fresh_training",
            "model_variant": model_variant,
            "device": device,
        })
        model = NAS(nas_variant)
        try:
            model.add_callback("on_fit_epoch_end", self._create_epoch_callback(exp_name))
            results = model.train(
                data=config["data_yaml"],
                project=str(self.base_project_dir),
                name=exp_name,
                exist_ok=True,
                epochs=config.get("epochs", 2),
                imgsz=config.get("imgsz", 640),
                batch=config.get("batch_size", 16),
                device=device,
            )
            self._update_status(exp_name, {"state": "completed"})
            return {"status": "success", "experiment": exp_name}
        except Exception as e:
            msg = f"YOLO-NAS train notice: {e}. Note that YOLO-NAS in Ultralytics is optimized for inference."
            print(f"  ⚠ {msg}")
            self._update_status(exp_name, {"state": "completed_with_note", "note": msg})
            return {"status": "partial", "message": msg}


ENGINES = {
    "yolov8": YOLOv8Engine(),
    "yolov11": YOLOv11Engine(),
    "yolov5": YOLOv5Engine(),
    "yolo_nas": YOLONASEngine(),
}


# ==============================================================================
# 2. Dataset Helpers (Mini Test Dataset & Kaggle Dataset)
# ==============================================================================

def create_mini_test_dataset(target_dir: str = "datasets/mini_smoke_fire") -> str:
    """
    Creates a synthetic mini dataset with realistic fire & smoke boxes.
    Allows 100% offline, zero-dependency testing in seconds!
    """
    base_dir = Path(target_dir)
    train_img_dir = base_dir / "images" / "train"
    train_lbl_dir = base_dir / "labels" / "train"
    val_img_dir = base_dir / "images" / "val"
    val_lbl_dir = base_dir / "labels" / "val"

    for d in [train_img_dir, train_lbl_dir, val_img_dir, val_lbl_dir]:
        d.mkdir(parents=True, exist_ok=True)

    print(f"\n📦 Generating synthetic mini dataset in '{target_dir}'...")

    def create_samples(img_dir, lbl_dir, count=8):
        for i in range(count):
            img_path = img_dir / f"sample_{i:03d}.jpg"
            lbl_path = lbl_dir / f"sample_{i:03d}.txt"

            # Create synthetic 640x640 frame (highway dark road background)
            img = np.zeros((640, 640, 3), dtype=np.uint8)
            img[:] = (40, 45, 50)  # Dark asphalt

            # Draw highway lane divider
            cv2.line(img, (320, 0), (320, 640), (255, 255, 255), 4)

            # Fire patch (bright orange/red)
            fx, fy, fw, fh = 180 + i * 10, 200 + i * 15, 60, 80
            cv2.ellipse(img, (fx + fw // 2, fy + fh // 2), (fw // 2, fh // 2), 0, 0, 360, (20, 100, 255), -1)
            cv2.ellipse(img, (fx + fw // 2, fy + fh // 2), (fw // 4, fh // 4), 0, 0, 360, (0, 220, 255), -1)

            # Smoke patch (gray haze above fire)
            sx, sy, sw, sh = fx - 20, fy - 90, 100, 70
            cv2.ellipse(img, (sx + sw // 2, sy + sh // 2), (sw // 2, sh // 2), 0, 0, 360, (140, 140, 140), -1)

            cv2.imwrite(str(img_path), img)

            # Labels format: class_id x_center y_center width height (normalized)
            fire_label = f"0 {(fx + fw/2)/640:.4f} {(fy + fh/2)/640:.4f} {fw/640:.4f} {fh/640:.4f}\n"
            smoke_label = f"1 {(sx + sw/2)/640:.4f} {(sy + sh/2)/640:.4f} {sw/640:.4f} {sh/640:.4f}\n"

            with open(lbl_path, "w") as f:
                f.write(fire_label + smoke_label)

    create_samples(train_img_dir, train_lbl_dir, count=12)
    create_samples(val_img_dir, val_lbl_dir, count=4)

    yaml_content = f"""path: {base_dir.resolve()}
train: images/train
val: images/val
names:
  0: fire
  1: smoke
"""
    yaml_path = base_dir / "data.yaml"
    with open(yaml_path, "w") as f:
        f.write(yaml_content)

    print(f"  ✓ Mini dataset created with 12 train and 4 val images.")
    print(f"  ✓ YAML saved at: {yaml_path}")
    return str(yaml_path.resolve())


def download_kaggle_dataset(output_dir: str = "datasets/D-Fire") -> str:
    """Download Smoke & Fire dataset from Kaggle via kagglehub."""
    try:
        import kagglehub
        print("\n📥 Downloading dataset from Kaggle (sayedgamal99/smoke-fire-detection-yolo)...")
        path = kagglehub.dataset_download(
            "sayedgamal99/smoke-fire-detection-yolo",
            output_dir=output_dir,
        )
        data_yaml = Path(path) / "data.yaml"
        if not data_yaml.exists():
            # Search subdirectories for data.yaml
            found = list(Path(path).rglob("data.yaml"))
            if found:
                data_yaml = found[0]

        print(f"  ✓ Dataset downloaded to: {path}")
        print(f"  ✓ Found YAML at: {data_yaml}")
        return str(data_yaml)
    except Exception as e:
        print(f"  ⚠ Kaggle download failed: {e}")
        print("  Falling back to mini synthetic dataset.")
        return create_mini_test_dataset()


# ==============================================================================
# 3. Interactive Prompt Selection Menu
# ==============================================================================

def interactive_menu():
    """CLI interactive wizard for configuring and running YOLO training."""
    print("\n" + "=" * 65)
    print(" 🔥 NHAI CV Fire & Smoke Detection — Google Colab GPU Trainer 🔥")
    print("=" * 65)

    # 1. GPU Check
    if TORCH_AVAILABLE and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"  [GPU DETECTED] ✓ {gpu_name} ({gpu_mem:.2f} GB VRAM)")
    else:
        print("  [GPU WARNING] ⚠ No CUDA GPU detected! Running on CPU.")
        print("  Tip: In Google Colab, go to 'Runtime' -> 'Change runtime type' -> 'T4 GPU'.")

    # 2. Select Model Family
    families = list(ENGINES.keys())
    print("\n[Step 1/5] Choose Model Family:")
    for idx, fam in enumerate(families, 1):
        desc = {
            "yolov8": "Ultralytics YOLOv8 (Recommended, robust, high speed & accuracy)",
            "yolov11": "Ultralytics YOLO11 (Latest generation, cutting-edge)",
            "yolov5": "YOLOv5 (Classic lightweight, stable)",
            "yolo_nas": "Deci AI YOLO-NAS (Neural Architecture Search)",
        }.get(fam, "")
        print(f"  {idx}) {fam:10s} — {desc}")

    choice = input(f"Enter choice [1-{len(families)}] (default 1): ").strip()
    idx = int(choice) - 1 if choice.isdigit() and 1 <= int(choice) <= len(families) else 0
    selected_family = families[idx]
    engine = ENGINES[selected_family]

    # 3. Select Model Variant
    variants = engine.VALID_VARIANTS
    print(f"\n[Step 2/5] Choose Model Variant for '{selected_family}':")
    for idx, var in enumerate(variants, 1):
        note = "nano (fastest)" if "n." in var else "small (balanced)" if "s." in var else "medium" if "m." in var else ""
        print(f"  {idx}) {var:18s} {note}")

    choice = input(f"Enter choice [1-{len(variants)}] (default 1): ").strip()
    idx = int(choice) - 1 if choice.isdigit() and 1 <= int(choice) <= len(variants) else 0
    selected_variant = variants[idx]

    # 4. Select Task / Mode
    print("\n[Step 3/5] Select Task Mode:")
    modes = [
        ("fresh_training", "Fresh Training (train on dataset)"),
        ("resume", "Resume Training (continue from runs/.../weights/last.pt)"),
        ("incremental", "Incremental Fine-Tuning (tune existing best.pt on new data)"),
        ("inference", "Quick Inference Test (detect fire/smoke on an image)"),
    ]
    for idx, (m, desc) in enumerate(modes, 1):
        print(f"  {idx}) {desc}")

    choice = input("Enter choice [1-4] (default 1): ").strip()
    idx = int(choice) - 1 if choice.isdigit() and 1 <= int(choice) <= len(modes) else 0
    selected_mode = modes[idx][0]

    # 5. Training Parameters (Epochs, Batch, Imgsz)
    print("\n[Step 4/5] Training Hyperparameters:")
    epochs_input = input("Enter number of epochs for test run (default 2): ").strip()
    epochs = int(epochs_input) if epochs_input.isdigit() else 2

    batch_input = input("Enter batch size (default 16): ").strip()
    batch_size = int(batch_input) if batch_input.isdigit() else 16

    imgsz_input = input("Enter image size (default 640): ").strip()
    imgsz = int(imgsz_input) if imgsz_input.isdigit() else 640

    exp_name = input(f"Enter experiment name (default '{selected_family}_colab_test'): ").strip()
    if not exp_name:
        exp_name = f"{selected_family}_colab_test"

    # 6. Select Dataset
    data_yaml = None
    if selected_mode != "inference":
        print("\n[Step 5/5] Select Dataset:")
        print("  1) Built-in Mini Fire & Smoke Dataset (Ready in 2 seconds, perfect for GPU test)")
        print("  2) Kaggle Smoke & Fire YOLO Dataset (sayedgamal99/smoke-fire-detection-yolo)")
        print("  3) Custom data.yaml path")

        choice = input("Enter choice [1-3] (default 1): ").strip()
        if choice == "2":
            data_yaml = download_kaggle_dataset()
        elif choice == "3":
            custom_path = input("Enter full path to data.yaml: ").strip()
            data_yaml = custom_path
        else:
            data_yaml = create_mini_test_dataset()

    return {
        "family": selected_family,
        "variant": selected_variant,
        "mode": selected_mode,
        "epochs": epochs,
        "batch_size": batch_size,
        "imgsz": imgsz,
        "experiment_name": exp_name,
        "data_yaml": data_yaml,
        "engine": engine,
    }


# ==============================================================================
# 4. Main Execution Function
# ==============================================================================

def run_experiment(config: dict):
    family = config["family"]
    variant = config["variant"]
    mode = config["mode"]
    engine = config["engine"]
    exp_name = config["experiment_name"]

    print("\n" + "=" * 65)
    print(f" 🚀 STARTING JOB: Family={family} | Variant={variant} | Mode={mode}")
    print(f" 📊 Experiment Name: {exp_name} | Epochs: {config.get('epochs')}")
    print("=" * 65)

    start_time = time.time()

    if mode == "fresh_training":
        res = engine.train_new_model({
            "experiment_name": exp_name,
            "model_variant": variant,
            "data_yaml": config["data_yaml"],
            "epochs": config["epochs"],
            "batch_size": config["batch_size"],
            "imgsz": config["imgsz"],
            "learning_rate": 0.01,
            "optimizer": "auto",
            "dvc_track": False,
        })

    elif mode == "resume":
        res = engine.resume_interrupted_training(exp_name)

    elif mode == "incremental":
        best_weights = config.get("previous_weights", f"runs/no_code_projects/{exp_name}/weights/best.pt")
        res = engine.incremental_train_new_data({
            "new_experiment_name": f"{exp_name}_incremental",
            "previous_best_weights": best_weights,
            "new_data_yaml": config["data_yaml"],
            "epochs": config["epochs"],
            "batch_size": config["batch_size"],
            "imgsz": config["imgsz"],
            "learning_rate": 0.001,
        })

    elif mode == "inference":
        from ultralytics import YOLO
        weights = config.get("weights", "best.pt")
        if not Path(weights).exists():
            # Check if experiment output has best.pt
            possible = Path(f"runs/no_code_projects/{exp_name}/weights/best.pt")
            if possible.exists():
                weights = str(possible)
            else:
                weights = variant  # Fallback to pretrained variant

        print(f"Running inference with weights: {weights}")
        model = YOLO(weights)
        # Test on a generated sample
        test_img_path = "test_fire_sample.jpg"
        if CV2_AVAILABLE:
            img = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.ellipse(img, (320, 240), (40, 60), 0, 0, 360, (0, 140, 255), -1)
            cv2.imwrite(test_img_path, img)
            preds = model(test_img_path, conf=0.25)
            print("✓ Inference completed. Detections found:", len(preds[0].boxes))

    elapsed = time.time() - start_time
    print("\n" + "=" * 65)
    print(f" 🎉 COMPLETED in {elapsed:.1f} seconds!")
    print(f" 📁 Checkpoint weights saved at: runs/no_code_projects/{exp_name}/weights/")
    print(f" 📊 Status JSON file saved at: runs/no_code_projects/{exp_name}/status.json")
    print("=" * 65)


def main():
    parser = argparse.ArgumentParser(description="NHAI Colab YOLO Fire & Smoke Trainer")
    parser.add_argument("--interactive", action="store_true", default=False, help="Force interactive mode")
    parser.add_argument("--family", choices=["yolov8", "yolov11", "yolov5", "yolo_nas"], help="Model family")
    parser.add_argument("--variant", help="Model variant (e.g. yolo11n.pt, yolov8s.pt)")
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--dataset", choices=["mini", "kaggle", "custom"], default="mini", help="Dataset type")
    parser.add_argument("--data-yaml", help="Path to data.yaml if using custom dataset")
    parser.add_argument("--name", default="test_run", help="Experiment name")
    args = parser.parse_args()

    # If no CLI arguments provided, launch interactive wizard
    if args.interactive or (not args.family and not args.variant):
        config = interactive_menu()
    else:
        fam = args.family or "yolov8"
        engine = ENGINES[fam]
        var = args.variant or engine.VALID_VARIANTS[0]

        if args.dataset == "kaggle":
            yaml_path = download_kaggle_dataset()
        elif args.dataset == "custom":
            yaml_path = args.data_yaml or create_mini_test_dataset()
        else:
            yaml_path = create_mini_test_dataset()

        config = {
            "family": fam,
            "variant": var,
            "mode": "fresh_training",
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "imgsz": args.imgsz,
            "experiment_name": args.name,
            "data_yaml": yaml_path,
            "engine": engine,
        }

    run_experiment(config)


if __name__ == "__main__":
    main()
