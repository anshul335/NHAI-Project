"""
YOLOv5 Engine — Training, resume, and incremental learning for YOLOv5 models.
Uses ultralytics YOLO API (v5 models are supported via ultralytics >= 8.x).
"""

from pathlib import Path
from ultralytics import YOLO
from engines.base_engine import BaseYOLOEngine


class YOLOv5Engine(BaseYOLOEngine):
    """Engine for YOLOv5 models via the ultralytics library."""

    FAMILY = "yolov5"

    VALID_VARIANTS = [
        "yolov5n.pt", "yolov5s.pt", "yolov5m.pt", "yolov5l.pt", "yolov5x.pt",
        "yolov5n6.pt", "yolov5s6.pt", "yolov5m6.pt", "yolov5l6.pt", "yolov5x6.pt",
    ]

    def train_new_model(self, config: dict):
        """Start fresh YOLOv5 training."""
        exp_name = config.get("experiment_name", "yolov5_exp")
        model_variant = config.get("model_variant", "yolov5s.pt")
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
                optimizer=config.get("optimizer", "SGD"),  # v5 default is SGD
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
        """Resume YOLOv5 training from last.pt checkpoint."""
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
        """Fine-tune a previously trained YOLOv5 model on new data."""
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
                optimizer=config.get("optimizer", "SGD"),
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
