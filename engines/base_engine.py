import os
import json
import subprocess
import shutil
import numpy as np
from pathlib import Path
from datetime import datetime, timezone


class BaseYOLOEngine:
    FAMILY = "base"

    VALID_VARIANTS: list[str] = []

    def __init__(self, base_project_dir: str = "runs/no_code_projects"):
        self.base_project_dir = Path(base_project_dir).resolve()
        self.base_project_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def auto_detect_device(requested_device=None) -> str:
        import torch

        if requested_device is not None and str(requested_device).lower() == "cpu":
            return "cpu"

        if torch.cuda.is_available():
            gpu_idx = int(requested_device) if requested_device is not None else 0
            if gpu_idx < torch.cuda.device_count():
                return str(gpu_idx) # GPU is available and index is in range
            return "0" # GPU is available but index is out of range
        return "cpu" # No GPU available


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
            with open(status_file, "r") as f:
                try:
                    current_status = json.load(f)
                except json.JSONDecodeError:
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
                "last_checkpoint": str(trainer.last) if trainer.last else None,
                "best_checkpoint": str(trainer.best) if trainer.best else None,
            })
        return on_fit_epoch_end

    # ─── Model Evaluation (Confusion Matrix & All Metrics) ────────────

    def evaluate_model(self, config: dict) -> dict:
        """
        Run full model validation/evaluation and return detailed metrics:
          - Confusion matrix (raw + normalized per-class)
          - Per-class precision, recall, F1-score, AP@50, AP@50-95
          - Aggregate mAP@50, mAP@50-95, mean precision, mean recall, mean F1
          - Inference speed benchmarks (preprocess, inference, postprocess ms)
          - Evaluation configuration used
          - Paths to generated plots (confusion_matrix.png, etc.)
        """
        from ultralytics import YOLO

        weights_path = config.get("weights_path")
        experiment_name = config.get("experiment_name")

        # Resolve weights: explicit path, or best.pt from an experiment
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
            model = YOLO(str(model_path))

            # Run validation — YOLO returns a Results object with all metrics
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
                plots=True,  # Generate confusion matrix plots, PR curves, etc.
                save_json=True,  # Save COCO-format results
                verbose=True,
            )

            # Build the comprehensive evaluation report
            report = self._build_evaluation_report(results, config, eval_dir)

            # Save the full report as JSON
            report_path = eval_dir / "evaluation_report.json"
            with open(report_path, "w") as f:
                json.dump(report, f, indent=4, default=str)

            # Collect paths to generated plots
            eval_output_dir = self.base_project_dir / f"{eval_name}_eval"
            plot_files = {}
            if eval_output_dir.exists():
                for plot_name in [
                    "confusion_matrix.png",
                    "confusion_matrix_normalized.png",
                    "PR_curve.png",
                    "P_curve.png",
                    "R_curve.png",
                    "F1_curve.png",
                ]:
                    plot_path = eval_output_dir / plot_name
                    if plot_path.exists():
                        # Copy to the experiment directory for easy access
                        dest = eval_dir / plot_name
                        shutil.copy2(str(plot_path), str(dest))
                        plot_files[plot_name.replace(".png", "")] = str(dest)

            report["plot_files"] = plot_files

            # Re-save with plot paths included
            with open(report_path, "w") as f:
                json.dump(report, f, indent=4, default=str)

            self._update_status(eval_name, {
                "state": "evaluated",
                "mode": "evaluation",
                "evaluation_summary": report.get("summary", {}),
                "report_path": str(report_path),
                "plot_files": plot_files,
            })

            return report

        except Exception as e:
            self._update_status(eval_name, {
                "state": "evaluation_failed",
                "error": str(e),
            })
            raise

    def _build_evaluation_report(self, results, config: dict, eval_dir: Path) -> dict:
        """
        Extract all metrics from YOLO validation results into a structured dict.

        Covers:
          - confusion_matrix: raw counts, normalized, per-class breakdown
          - per_class_metrics: precision, recall, F1, AP50, AP50-95 for each class
          - aggregate_metrics: mAP50, mAP50-95, mean P/R/F1
          - speed: preprocess, inference, postprocess (ms per image)
        """
        report = {
            "model_family": self.FAMILY,
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
            "config": {
                "data_yaml": config.get("data_yaml"),
                "imgsz": config.get("imgsz", 640),
                "batch_size": config.get("batch_size", 16),
                "conf_threshold": config.get("conf_threshold", 0.25),
                "iou_threshold": config.get("iou_threshold", 0.45),
                "weights_path": config.get("weights_path", ""),
                "experiment_name": config.get("experiment_name", ""),
            },
        }

        # ── Class Names ──────────────────────────────────────────────
        class_names = {}
        if hasattr(results, "names"):
            class_names = results.names  # {0: 'fire', 1: 'smoke', ...}
        num_classes = len(class_names) if class_names else 0
        report["class_names"] = class_names
        report["num_classes"] = num_classes

        # ── Confusion Matrix ─────────────────────────────────────────
        confusion_data = {}
        try:
            cm = results.confusion_matrix  # ultralytics ConfusionMatrix object
            if hasattr(cm, "matrix"):
                raw_matrix = cm.matrix  # numpy array (nc+1 x nc+1) including background
                confusion_data["raw_matrix"] = raw_matrix.tolist()

                # Dimensions: (num_classes+1) x (num_classes+1)
                # Last row/col = background / false negatives / false positives
                nc = num_classes

                # Normalized confusion matrix (per true class, i.e. row-normalized)
                row_sums = raw_matrix.sum(axis=1, keepdims=True)
                row_sums[row_sums == 0] = 1  # avoid division by zero
                normalized_matrix = (raw_matrix / row_sums).tolist()
                confusion_data["normalized_matrix"] = normalized_matrix

                # Per-class TP / FP / FN from the confusion matrix
                per_class_cm = {}
                for i in range(nc):
                    cls_name = class_names.get(i, f"class_{i}")
                    tp = int(raw_matrix[i][i])
                    fp = int(raw_matrix[:, i].sum() - tp)  # col sum - diagonal
                    fn = int(raw_matrix[i, :].sum() - tp)  # row sum - diagonal
                    tn = int(raw_matrix.sum() - tp - fp - fn)
                    per_class_cm[cls_name] = {
                        "true_positives": tp,
                        "false_positives": fp,
                        "false_negatives": fn,
                        "true_negatives": tn,
                    }
                confusion_data["per_class_counts"] = per_class_cm

                # Labels for rows/cols
                labels = [class_names.get(i, f"class_{i}") for i in range(nc)]
                labels.append("background")
                confusion_data["labels"] = labels

        except Exception as e:
            confusion_data["error"] = f"Could not extract confusion matrix: {e}"

        report["confusion_matrix"] = confusion_data

        # ── Per-class Detailed Metrics ───────────────────────────────
        per_class_metrics = {}
        try:
            box = results.box  # ultralytics Metric object for detection boxes

            # Extract arrays: ap, ap50, p, r per class
            ap50_per_class = box.ap50 if hasattr(box, "ap50") else []
            ap_per_class = box.ap if hasattr(box, "ap") else []  # AP@50-95
            p_per_class = box.p if hasattr(box, "p") else []
            r_per_class = box.r if hasattr(box, "r") else []

            for i in range(num_classes):
                cls_name = class_names.get(i, f"class_{i}")
                p = float(p_per_class[i]) if i < len(p_per_class) else 0.0
                r = float(r_per_class[i]) if i < len(r_per_class) else 0.0
                ap50 = float(ap50_per_class[i]) if i < len(ap50_per_class) else 0.0
                ap = float(ap_per_class[i]) if i < len(ap_per_class) else 0.0

                # F1 = 2 * (P * R) / (P + R)
                f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0

                per_class_metrics[cls_name] = {
                    "precision": round(p, 4),
                    "recall": round(r, 4),
                    "f1_score": round(f1, 4),
                    "ap_50": round(ap50, 4),
                    "ap_50_95": round(ap, 4),
                    "support": int(confusion_data.get("per_class_counts", {})
                                   .get(cls_name, {})
                                   .get("true_positives", 0)
                                   + confusion_data.get("per_class_counts", {})
                                   .get(cls_name, {})
                                   .get("false_negatives", 0)),
                }

        except Exception as e:
            per_class_metrics["error"] = f"Could not extract per-class metrics: {e}"

        report["per_class_metrics"] = per_class_metrics

        # ── Aggregate / Summary Metrics ──────────────────────────────
        summary = {}
        try:
            box = results.box

            map50 = float(box.map50) if hasattr(box, "map50") else 0.0
            map50_95 = float(box.map) if hasattr(box, "map") else 0.0
            mean_p = float(box.mp) if hasattr(box, "mp") else 0.0
            mean_r = float(box.mr) if hasattr(box, "mr") else 0.0
            mean_f1 = (2 * mean_p * mean_r / (mean_p + mean_r)) if (mean_p + mean_r) > 0 else 0.0

            # All AP values across IoU thresholds (0.50:0.05:0.95)
            maps_per_iou = []
            if hasattr(box, "maps"):
                maps_per_iou = [round(float(v), 4) for v in box.maps]

            summary = {
                "mAP_50": round(map50, 4),
                "mAP_50_95": round(map50_95, 4),
                "mean_precision": round(mean_p, 4),
                "mean_recall": round(mean_r, 4),
                "mean_f1": round(mean_f1, 4),
                "num_classes": num_classes,
                "total_images": int(getattr(results, "seen", 0)),
                "maps_per_class": maps_per_iou,
            }

        except Exception as e:
            summary["error"] = f"Could not extract summary metrics: {e}"

        report["summary"] = summary

        # ── Speed Benchmarks ─────────────────────────────────────────
        speed = {}
        try:
            if hasattr(results, "speed"):
                raw_speed = results.speed  # dict with ms per image
                speed = {
                    "preprocess_ms": round(float(raw_speed.get("preprocess", 0)), 2),
                    "inference_ms": round(float(raw_speed.get("inference", 0)), 2),
                    "postprocess_ms": round(float(raw_speed.get("postprocess", 0)), 2),
                    "total_ms": round(
                        float(raw_speed.get("preprocess", 0))
                        + float(raw_speed.get("inference", 0))
                        + float(raw_speed.get("postprocess", 0)),
                        2,
                    ),
                }
                if speed["total_ms"] > 0:
                    speed["fps"] = round(1000.0 / speed["total_ms"], 1)
        except Exception as e:
            speed["error"] = f"Could not extract speed data: {e}"

        report["speed_benchmarks"] = speed

        # ── Classification Report Style Summary ──────────────────────
        # Build a sklearn-style text classification report
        try:
            lines = []
            lines.append(f"{'Class':<20} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'AP@50':>10} {'AP@50-95':>10} {'Support':>10}")
            lines.append("-" * 82)

            for cls_name, m in per_class_metrics.items():
                if cls_name == "error":
                    continue
                lines.append(
                    f"{cls_name:<20} {m['precision']:>10.4f} {m['recall']:>10.4f} "
                    f"{m['f1_score']:>10.4f} {m['ap_50']:>10.4f} {m['ap_50_95']:>10.4f} "
                    f"{m.get('support', 0):>10d}"
                )

            lines.append("-" * 82)
            lines.append(
                f"{'AVERAGE':<20} {summary.get('mean_precision', 0):>10.4f} "
                f"{summary.get('mean_recall', 0):>10.4f} {summary.get('mean_f1', 0):>10.4f} "
                f"{summary.get('mAP_50', 0):>10.4f} {summary.get('mAP_50_95', 0):>10.4f} "
                f"{'':>10}"
            )
            report["classification_report_text"] = "\n".join(lines)

        except Exception:
            report["classification_report_text"] = "Could not generate text report."

        return report


    # ─── DVC Integration ──────────────────────────────────────────────

    def dvc_track_experiment(self, experiment_name: str):
        """Track an experiment's outputs (weights, metrics, data) with DVC."""
        exp_dir = self._get_experiment_dir(experiment_name)
        weights_dir = exp_dir / "weights"
        metrics_file = exp_dir / "status.json"

        tracked_paths = []

        # Track weights directory if it exists
        if weights_dir.exists():
            tracked_paths.append(str(weights_dir))

        # Track metrics file
        if metrics_file.exists():
            tracked_paths.append(str(metrics_file))

        results = []
        for path in tracked_paths:
            try:
                result = subprocess.run(
                    ["dvc", "add", path],
                    capture_output=True, text=True, timeout=120
                )
                results.append({
                    "path": path,
                    "success": result.returncode == 0,
                    "stdout": result.stdout.strip(),
                    "stderr": result.stderr.strip(),
                })
            except FileNotFoundError:
                results.append({
                    "path": path,
                    "success": False,
                    "error": "DVC is not installed. Run: pip install dvc"
                })
            except subprocess.TimeoutExpired:
                results.append({
                    "path": path,
                    "success": False,
                    "error": "DVC command timed out"
                })

        # Auto-commit to git
        try:
            subprocess.run(
                ["git", "add", "-A"],
                capture_output=True, text=True, timeout=30
            )
            subprocess.run(
                ["git", "commit", "-m",
                 f"DVC: track experiment '{experiment_name}' ({self.FAMILY})"],
                capture_output=True, text=True, timeout=30
            )
        except Exception:
            pass  # git commit is best-effort

        return results

    def dvc_track_dataset(self, dataset_path: str):
        """Track a dataset directory with DVC."""
        path = Path(dataset_path)
        if not path.exists():
            return {"success": False, "error": f"Dataset path '{dataset_path}' does not exist."}

        try:
            result = subprocess.run(
                ["dvc", "add", str(path)],
                capture_output=True, text=True, timeout=300
            )
            # Auto git-add the .dvc file and .gitignore
            subprocess.run(
                ["git", "add", f"{path}.dvc", str(path.parent / ".gitignore")],
                capture_output=True, text=True, timeout=30
            )
            subprocess.run(
                ["git", "commit", "-m", f"DVC: track dataset '{path.name}'"],
                capture_output=True, text=True, timeout=30
            )
            return {
                "success": result.returncode == 0,
                "stdout": result.stdout.strip(),
                "stderr": result.stderr.strip(),
            }
        except FileNotFoundError:
            return {"success": False, "error": "DVC is not installed. Run: pip install dvc"}
        except subprocess.TimeoutExpired:
            return {"success": False, "error": "DVC command timed out"}

    # ─── Abstract Training Methods (must be implemented by subclasses) ─

    def train_new_model(self, config: dict):
        raise NotImplementedError("Subclass must implement train_new_model()")

    def resume_interrupted_training(self, experiment_name: str):
        raise NotImplementedError("Subclass must implement resume_interrupted_training()")

    def incremental_train_new_data(self, config: dict):
        raise NotImplementedError("Subclass must implement incremental_train_new_data()")

    def validate_variant(self, variant: str) -> bool:
        """Check if the requested model variant is valid for this family."""
        if not self.VALID_VARIANTS:
            return True  # No restrictions
        return variant in self.VALID_VARIANTS

    # ─── List All Experiments ─────────────────────────────────────────

    def list_experiments(self) -> list[dict]:
        """List all experiments with their status."""
        experiments = []
        if not self.base_project_dir.exists():
            return experiments

        for exp_dir in sorted(self.base_project_dir.iterdir()):
            if exp_dir.is_dir():
                status_file = exp_dir / "status.json"
                status = {}
                if status_file.exists():
                    with open(status_file, "r") as f:
                        try:
                            status = json.load(f)
                        except json.JSONDecodeError:
                            status = {"state": "unknown"}

                experiments.append({
                    "experiment_name": exp_dir.name,
                    "state": status.get("state", "unknown"),
                    "model_family": status.get("model_family", "unknown"),
                    "mode": status.get("mode", "unknown"),
                    "progress_percent": status.get("progress_percent", 0),
                    "metrics": status.get("metrics", {}),
                })
        return experiments
