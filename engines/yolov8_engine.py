from pathlib import Path
from ultralytics import YOLO
from engines.base_engine import BaseYOLOEngine

'''
n (nano): 3M parameters, very fast, lower accuracy — good for edge devices
s (small): 11M parameters
m (medium): 25M parameters — good balance
l (large): 43M parameters
x (extra): 68M parameters, slow, highest accuracy — needs powerful GPU
'''

class YOLOv8Engine(BaseYOLOEngine):
    FAMILY = "yolov8"

    VALID_VARIANTS = [
        "yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt",
        # Segmentation
        "yolov8n-seg.pt", "yolov8s-seg.pt", "yolov8m-seg.pt",
        # Classification
        "yolov8n-cls.pt", "yolov8s-cls.pt",
    ]

    def train_new_model(self, config: dict):
        exp_name = config.get("experiment_name", "yolov8_exp")
        model_variant = config.get("model_variant", "yolov8n.pt")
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

            # Auto-track with DVC after training
            if config.get("dvc_track", True):
                self.dvc_track_experiment(exp_name)

            return {"status": "success", "experiment": exp_name}

        except Exception as e:
            self._update_status(exp_name, {"state": "failed", "error": str(e)})
            raise

    def resume_interrupted_training(self, experiment_name: str):
        last_ckpt = self.base_project_dir / experiment_name / "weights" / "last.pt"

        if not last_ckpt.exists():
            raise FileNotFoundError(
                f"Cannot resume: Checkpoint '{last_ckpt}' not found. "
                "Ensure at least 1 epoch finished before the crash."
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
