"""
YOLOv11 (YOLO11) Engine — Training, resume, and incremental learning.
Uses ultralytics YOLO API (same as v8 but with yolo11 model variants).
"""

from pathlib import Path
from ultralytics import YOLO
from engines.base_engine import BaseYOLOEngine


class YOLOv11Engine(BaseYOLOEngine):
    """Engine for YOLO11 (v11) models — ultralytics latest generation."""

    FAMILY = "yolov11"

    VALID_VARIANTS = [
        "yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolo11l.pt", "yolo11x.pt",
        # Segmentation
        "yolo11n-seg.pt", "yolo11s-seg.pt", "yolo11m-seg.pt",
        # Classification
        "yolo11n-cls.pt", "yolo11s-cls.pt",
    ]

    def train_new_model(self, config: dict):
        """Start fresh YOLO11 training."""
        exp_name = config.get("experiment_name", "yolo11_exp")
        model_variant = config.get("model_variant", "yolo11n.pt")
        device = self.auto_detect_device(config.get("device"))

        try:
            self._update_status(exp_name, {
                "state": "initializing",
                "mode": "fresh_training",
                "model_variant": model_variant,
                "device": device,
            })

            model = YOLO(model_variant)
            model.add_callback("on_fit_epoch_end", self._create_epoch_callback(exp_name))

            model.train(
                data=config["data_yaml"],
                project=str(self.base_project_dir),
                name=exp_name,
                exist_ok=True,
                epochs=config.get("epochs", 50),
                imgsz=config.get("imgsz", 640),
                batch=config.get("batch_size", 16),
                lr0=config.get("learning_rate", 0.01),
                optimizer=config.get("optimizer", "auto"),
                patience=config.get("patience", 15),
                save=True,
                save_period=config.get("save_period", 5),
                device=device,
            )

            self._update_status(exp_name, {"state": "completed"})

            # Auto-evaluate after training to generate full metrics report
            try:
                eval_config = {
                    "experiment_name": exp_name,
                    "data_yaml": config["data_yaml"],
                    "imgsz": config.get("imgsz", 640),
                    "batch_size": config.get("batch_size", 16),
                    "device": config.get("device"),
                    "eval_name": exp_name,
                }
                self.evaluate_model(eval_config)
            except Exception:
                pass  # Evaluation failure should not break training success

            if config.get("dvc_track", True):
                self.dvc_track_experiment(exp_name)

            return {"status": "success", "experiment": exp_name}

        except Exception as e:
            self._update_status(exp_name, {"state": "failed", "error": str(e)})
            raise

    def resume_interrupted_training(self, experiment_name: str):
        """Resume YOLO11 training from last.pt checkpoint."""
        last_ckpt = self.base_project_dir / experiment_name / "weights" / "last.pt"

        if not last_ckpt.exists():
            raise FileNotFoundError(
                f"Cannot resume: Checkpoint '{last_ckpt}' not found."
            )

        try:
            self._update_status(experiment_name, {"state": "resuming", "mode": "resume"})

            model = YOLO(str(last_ckpt))
            model.add_callback("on_fit_epoch_end", self._create_epoch_callback(experiment_name))
            model.train(resume=True)

            self._update_status(experiment_name, {"state": "completed"})
            self.dvc_track_experiment(experiment_name)
            return {"status": "resumed_and_completed", "experiment": experiment_name}

        except Exception as e:
            self._update_status(experiment_name, {"state": "failed", "error": str(e)})
            raise

    def incremental_train_new_data(self, config: dict):
        """Fine-tune a previously trained YOLO11 model on new data."""
        exp_name = config["new_experiment_name"]
        previous_weights = Path(config["previous_best_weights"])
        device = self.auto_detect_device(config.get("device"))

        if not previous_weights.exists():
            raise FileNotFoundError(f"Previous weights not found at: {previous_weights}")

        try:
            self._update_status(exp_name, {
                "state": "initializing",
                "mode": "incremental_learning",
                "base_weights": str(previous_weights),
                "device": device,
            })

            model = YOLO(str(previous_weights))
            model.add_callback("on_fit_epoch_end", self._create_epoch_callback(exp_name))

            model.train(
                data=config["new_data_yaml"],
                project=str(self.base_project_dir),
                name=exp_name,
                exist_ok=True,
                epochs=config.get("epochs", 30),
                imgsz=config.get("imgsz", 640),
                batch=config.get("batch_size", 16),
                lr0=config.get("learning_rate", 0.001),
                freeze=config.get("freeze_layers", 10),
                optimizer=config.get("optimizer", "AdamW"),
                patience=config.get("patience", 10),
                save=True,
                device=device,
            )

            self._update_status(exp_name, {"state": "completed"})
            self.dvc_track_experiment(exp_name)
            return {"status": "incremental_completed", "experiment": exp_name}

        except Exception as e:
            self._update_status(exp_name, {"state": "failed", "error": str(e)})
            raise
