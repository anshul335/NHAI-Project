"""
YOLO-NAS Engine — Training, resume, and incremental learning for YOLO-NAS models.
Uses ultralytics YOLO API (YOLO-NAS is supported via ultralytics >= 8.x).

NOTE: YOLO-NAS has some limitations in ultralytics:
  - No native resume from checkpoint (workaround: load weights and retrain)
  - Fewer customization options than v8/v11
  - Requires `super-gradients` package: pip install super-gradients
"""

import importlib.util
from pathlib import Path
from ultralytics import NAS
from engines.base_engine import BaseYOLOEngine


class YOLONASEngine(BaseYOLOEngine):
    """Engine for YOLO-NAS models via the ultralytics library."""

    FAMILY = "yolo_nas"

    VALID_VARIANTS = [
        "yolo_nas_s.pt", "yolo_nas_m.pt", "yolo_nas_l.pt",
    ]

    def _create_epoch_callback(self, experiment_name: str):
        """YOLO-NAS uses a different trainer structure; adapt callback accordingly."""
        def on_fit_epoch_end(trainer):
            current_epoch = trainer.epoch + 1
            total_epochs = trainer.epochs
            metrics = trainer.metrics or {}

            self._update_status(experiment_name, {
                "state": "running",
                "current_epoch": current_epoch,
                "total_epochs": total_epochs,
                "progress_percent": round((current_epoch / total_epochs) * 100, 2),
                "metrics": {
                    "mAP50": round(float(metrics.get("metrics/mAP50(B)", 0.0)), 4),
                    "mAP50-95": round(float(metrics.get("metrics/mAP50-95(B)", 0.0)), 4),
                    "precision": round(float(metrics.get("metrics/precision(B)", 0.0)), 4),
                    "recall": round(float(metrics.get("metrics/recall(B)", 0.0)), 4),
                },
                "last_checkpoint": str(getattr(trainer, "last", None)),
                "best_checkpoint": str(getattr(trainer, "best", None)),
            })
        return on_fit_epoch_end

    def train_new_model(self, config: dict):
        """Start fresh YOLO-NAS training."""
        exp_name = config.get("experiment_name", "yolo_nas_exp")
        model_variant = config.get("model_variant", "yolo_nas_s.pt")
        device = self.auto_detect_device(config.get("device"))

        # YOLO-NAS variant names for ultralytics use the format "yolo_nas_s" (no .pt)
        nas_variant = model_variant.replace(".pt", "")

        try:
            self._update_status(exp_name, {
                "state": "initializing",
                "mode": "fresh_training",
                "model_variant": model_variant,
                "device": device,
            })

            # NAS weights are pickled super-gradients models, so loading them
            # fails before training starts when the package is absent.
            if importlib.util.find_spec("super_gradients") is None:
                message = (
                    "YOLO-NAS requires the 'super-gradients' package, which is not installed. "
                    "Run `pip install super-gradients`, or use YOLOv8/YOLO11 for training."
                )
                self._update_status(exp_name, {"state": "unsupported", "error": message})
                return {"status": "unsupported", "error": message}

            try:
                model = NAS(nas_variant)
                model.add_callback("on_fit_epoch_end", self._create_epoch_callback(exp_name))
                model.train(
                    data=config["data_yaml"],
                    project=str(self.base_project_dir),
                    name=exp_name,
                    exist_ok=True,
                    epochs=config.get("epochs", 50),
                    imgsz=config.get("imgsz", 640),
                    batch=config.get("batch_size", 16),
                    device=device,
                )
            except (AttributeError, ImportError, NotImplementedError) as e:
                # ultralytics has no trainer for NAS: Model._smart_load raises
                # NotImplementedError, older versions raise AttributeError.
                message = (
                    "YOLO-NAS training is not supported by this ultralytics backend "
                    f"({type(e).__name__}: {e}). Use the super-gradients library for "
                    "YOLO-NAS training, or use YOLOv8/YOLO11 for training with this API."
                )
                self._update_status(exp_name, {"state": "unsupported", "error": message})
                return {"status": "unsupported", "error": message}

            self._update_status(exp_name, {"state": "completed"})

            if config.get("dvc_track", True):
                self.dvc_track_experiment(exp_name)

            return {"status": "success", "experiment": exp_name}

        except Exception as e:
            self._update_status(exp_name, {"state": "failed", "error": str(e)})
            raise

    def resume_interrupted_training(self, experiment_name: str):
        """
        Resume YOLO-NAS training.
        NOTE: YOLO-NAS does not natively support resume in ultralytics.
        This loads the last checkpoint and starts a new training run.
        """
        last_ckpt = self.base_project_dir / experiment_name / "weights" / "last.pt"

        if not last_ckpt.exists():
            raise FileNotFoundError(
                f"Cannot resume: Checkpoint '{last_ckpt}' not found."
            )

        self._update_status(experiment_name, {
            "state": "unsupported",
            "mode": "resume",
            "error": (
                "YOLO-NAS does not support native resume in ultralytics. "
                "Use incremental training with the last checkpoint as base weights."
            ),
        })
        return {
            "status": "unsupported",
            "error": "YOLO-NAS resume not supported. Use incremental training instead.",
        }

    def incremental_train_new_data(self, config: dict):
        """Fine-tune a previously trained YOLO-NAS model on new data."""
        exp_name = config["new_experiment_name"]
        previous_weights = Path(config["previous_best_weights"])
        device = self.auto_detect_device(config.get("device"))

        if not previous_weights.exists():
            raise FileNotFoundError(f"Previous weights not found at: {previous_weights}")

        self._update_status(exp_name, {
            "state": "unsupported",
            "mode": "incremental_learning",
            "error": (
                "YOLO-NAS incremental training is not supported via ultralytics. "
                "Use super-gradients library for fine-tuning YOLO-NAS, "
                "or use YOLOv8/v11 for fine-tuning with this API."
            ),
        })
        return {
            "status": "unsupported",
            "error": "YOLO-NAS fine-tuning requires super-gradients library.",
        }

    def evaluate_model(self, config: dict) -> dict:
        """
        Run evaluation on a YOLO-NAS model.
        Falls back to NAS(...).val() which may have limited metric support.
        """
        import json as _json

        weights_path = config.get("weights_path")
        experiment_name = config.get("experiment_name")

        if weights_path:
            model_path = Path(weights_path)
        elif experiment_name:
            model_path = self.base_project_dir / experiment_name / "weights" / "best.pt"
        else:
            raise ValueError(
                "Provide either 'weights_path' or 'experiment_name' to evaluate."
            )

        if not model_path.exists():
            raise FileNotFoundError(f"Model weights not found at: {model_path}")

        device = self.auto_detect_device(config.get("device"))
        data_yaml = config.get("data_yaml")
        if not data_yaml:
            raise ValueError("'data_yaml' is required for evaluation.")

        eval_name = config.get("eval_name", experiment_name or "eval")
        eval_dir = self._get_experiment_dir(eval_name)

        self._update_status(eval_name, {
            "state": "evaluating",
            "mode": "evaluation",
            "weights": str(model_path),
            "device": device,
        })

        try:
            # Try loading as NAS first, fall back to YOLO
            try:
                model = NAS(str(model_path))
            except Exception:
                from ultralytics import YOLO
                model = YOLO(str(model_path))

            results = model.val(
                data=data_yaml,
                imgsz=config.get("imgsz", 640),
                batch=config.get("batch_size", 16),
                conf=config.get("conf_threshold", 0.25),
                iou=config.get("iou_threshold", 0.45),
                device=device,
                project=str(self.base_project_dir),
                name=f"{eval_name}_eval",
                exist_ok=True,
                plots=True,
                verbose=True,
            )

            report = self._build_evaluation_report(results, config, eval_dir)

            report_path = eval_dir / "evaluation_report.json"
            with open(report_path, "w") as f:
                _json.dump(report, f, indent=4, default=str)

            self._update_status(eval_name, {
                "state": "evaluated",
                "mode": "evaluation",
                "evaluation_summary": report.get("summary", {}),
                "report_path": str(report_path),
            })

            return report

        except Exception as e:
            self._update_status(eval_name, {
                "state": "evaluation_failed",
                "error": str(e),
            })
            raise
