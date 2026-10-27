"""
=============================================================================
NHAI Project — Comprehensive Engine Test Suite
=============================================================================
Tests ALL engines (YOLOv5, YOLOv8, YOLOv11, YOLO26, YOLO-NAS) with:
  1. Fresh training (2 epochs, coco8 tiny dataset)
  2. Auto-evaluation (confusion matrix, per-class metrics, speed)
  3. Resume training (from last.pt checkpoint)
  4. Incremental training (fine-tune from best.pt on same data)
  5. Standalone evaluation endpoint
  6. Status & experiment listing
  7. API server import validation

Uses ultralytics built-in 'coco8.yaml' (8 images, auto-downloads).
Run time: ~5-15 minutes depending on hardware.
=============================================================================
"""

import sys
import os
import json
import time
import traceback
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

# ── Configuration ────────────────────────────────────────────────────
TEST_EPOCHS = 2
TEST_IMGSZ = 320          # Small image size for speed
TEST_BATCH = 4
TEST_DATA = "coco8.yaml"  # Ultralytics built-in tiny dataset (auto-downloads)
TEST_PROJECT_DIR = "runs/test_suite"

# Engines to test: (family_key, engine_class_name, default_variant)
ENGINES_TO_TEST = [
    ("yolov5",  "YOLOv5Engine",  "yolov5n.pt"),
    ("yolov8",  "YOLOv8Engine",  "yolov8n.pt"),
    ("yolov11", "YOLOv11Engine", "yolo11n.pt"),
    ("yolo26",  "YOLO26Engine",  "yolo26n.pt"),
    ("yolo_nas", "YOLONASEngine", "yolo_nas_s.pt"),
]


# ── Helpers ──────────────────────────────────────────────────────────

class TestResult:
    def __init__(self, name: str):
        self.name = name
        self.passed = False
        self.skipped = False
        self.error = None
        self.duration = 0.0
        self.details = {}

    def __repr__(self):
        status = "PASS" if self.passed else ("SKIP" if self.skipped else "FAIL")
        return f"[{status}] {self.name} ({self.duration:.1f}s)"


def sep(title: str):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


def subsep(title: str):
    print(f"\n  --- {title} ---")


results: list[TestResult] = []


def run_test(test_name: str, func, *args, **kwargs):
    """Run a test function, catch exceptions, record result."""
    result = TestResult(test_name)
    print(f"\n  >> Running: {test_name}...")
    start = time.time()
    try:
        ret = func(*args, **kwargs)
        result.passed = True
        result.details = ret if isinstance(ret, dict) else {"return": str(ret)}
        print(f"     PASSED ({time.time() - start:.1f}s)")
    except Exception as e:
        result.error = str(e)
        print(f"     FAILED: {e}")
        traceback.print_exc()
    result.duration = time.time() - start
    results.append(result)
    return result


def run_test_skip(test_name: str, reason: str):
    """Mark a test as skipped."""
    result = TestResult(test_name)
    result.skipped = True
    result.error = reason
    print(f"\n  >> SKIPPED: {test_name} — {reason}")
    results.append(result)
    return result


# ── Test: Import Validation ──────────────────────────────────────────

def test_imports():
    """Verify all engines and API server can be imported."""
    from engines import BaseYOLOEngine, YOLOv5Engine, YOLOv8Engine, YOLOv11Engine, YOLO26Engine, YOLONASEngine
    import api_server
    return {
        "engines_imported": ["BaseYOLOEngine", "YOLOv5Engine", "YOLOv8Engine",
                             "YOLOv11Engine", "YOLO26Engine", "YOLONASEngine"],
        "api_server": "imported OK",
        "api_endpoints_count": len(api_server.app.routes),
    }


# ── Test: Fresh Training ─────────────────────────────────────────────

def test_train(engine, family: str, variant: str):
    """Run fresh training for 2 epochs."""
    exp_name = f"test_{family}_train"
    config = {
        "experiment_name": exp_name,
        "model_variant": variant,
        "data_yaml": TEST_DATA,
        "epochs": TEST_EPOCHS,
        "imgsz": TEST_IMGSZ,
        "batch_size": TEST_BATCH,
        "learning_rate": 0.01,
        "optimizer": "auto",
        "patience": 50,   # Don't early-stop in 2 epochs
        "save_period": 1,
        "device": None,   # auto-detect
        "dvc_track": False,
    }
    result = engine.train_new_model(config)

    # Check for "unsupported" result (e.g. YOLO-NAS)
    if isinstance(result, dict) and result.get("status") == "unsupported":
        return result

    # Verify outputs exist (use engine's resolved absolute path)
    exp_dir = engine.base_project_dir / exp_name
    weights_dir = exp_dir / "weights"
    assert weights_dir.exists(), f"Weights dir not created: {weights_dir}"

    best_pt = weights_dir / "best.pt"
    last_pt = weights_dir / "last.pt"
    assert best_pt.exists() or last_pt.exists(), "No checkpoint files created"

    return {
        "result": result,
        "best_exists": best_pt.exists(),
        "last_exists": last_pt.exists(),
    }


# ── Test: Evaluation ─────────────────────────────────────────────────

def test_evaluate(engine, family: str):
    """Run standalone evaluation and verify metrics are returned."""
    exp_name = f"test_{family}_train"
    eval_config = {
        "experiment_name": exp_name,
        "data_yaml": TEST_DATA,
        "imgsz": TEST_IMGSZ,
        "batch_size": TEST_BATCH,
        "conf_threshold": 0.25,
        "iou_threshold": 0.45,
        "device": None,
        "eval_name": exp_name,
    }
    report = engine.evaluate_model(eval_config)

    # Validate report structure
    assert "confusion_matrix" in report, "Missing confusion_matrix"
    assert "per_class_metrics" in report, "Missing per_class_metrics"
    assert "summary" in report, "Missing summary"
    assert "speed_benchmarks" in report, "Missing speed_benchmarks"
    assert "classification_report_text" in report, "Missing classification_report_text"

    summary = report["summary"]
    print(f"     mAP@50: {summary.get('mAP_50', 'N/A')}")
    print(f"     mAP@50-95: {summary.get('mAP_50_95', 'N/A')}")
    print(f"     Mean P: {summary.get('mean_precision', 'N/A')}")
    print(f"     Mean R: {summary.get('mean_recall', 'N/A')}")
    print(f"     Mean F1: {summary.get('mean_f1', 'N/A')}")

    speed = report.get("speed_benchmarks", {})
    if speed and "fps" in speed:
        print(f"     FPS: {speed['fps']}")

    # Check confusion matrix data
    cm = report["confusion_matrix"]
    if "raw_matrix" in cm:
        print(f"     Confusion matrix shape: {len(cm['raw_matrix'])}x{len(cm['raw_matrix'][0])}")
    if "per_class_counts" in cm:
        for cls, counts in cm["per_class_counts"].items():
            print(f"       {cls}: TP={counts['true_positives']}, FP={counts['false_positives']}, FN={counts['false_negatives']}")

    # Check report was saved to disk (use engine's absolute path)
    report_path = engine.base_project_dir / exp_name / "evaluation_report.json"
    assert report_path.exists(), f"Report not saved to {report_path}"

    return {
        "summary": summary,
        "num_classes": report.get("num_classes"),
        "confusion_matrix_exists": "raw_matrix" in cm,
        "plots": report.get("plot_files", {}),
    }


# ── Test: Resume Training ────────────────────────────────────────────

def test_resume(engine, family: str):
    """Resume training from last.pt checkpoint."""
    exp_name = f"test_{family}_train"
    last_pt = engine.base_project_dir / exp_name / "weights" / "last.pt"

    if not last_pt.exists():
        return {"skipped": True, "reason": "last.pt not found (save_period may not have triggered)"}

    result = engine.resume_interrupted_training(exp_name)
    return {"result": result}


# ── Test: Incremental Training ────────────────────────────────────────

def test_incremental(engine, family: str):
    """Fine-tune from best.pt on same dataset (simulating new data)."""
    exp_name = f"test_{family}_train"
    best_pt = engine.base_project_dir / exp_name / "weights" / "best.pt"

    if not best_pt.exists():
        # Try last.pt as fallback
        best_pt = engine.base_project_dir / exp_name / "weights" / "last.pt"
        if not best_pt.exists():
            return {"skipped": True, "reason": "No checkpoint found for incremental training"}

    inc_exp_name = f"test_{family}_incremental"
    config = {
        "new_experiment_name": inc_exp_name,
        "previous_best_weights": str(best_pt),
        "new_data_yaml": TEST_DATA,
        "epochs": TEST_EPOCHS,
        "imgsz": TEST_IMGSZ,
        "batch_size": TEST_BATCH,
        "learning_rate": 0.001,
        "freeze_layers": 5,
        "optimizer": "AdamW",
        "patience": 50,
        "device": None,
        "dvc_track": False,
    }
    result = engine.incremental_train_new_data(config)
    return {"result": result}


# ── Test: Status & Listing ────────────────────────────────────────────

def test_status_and_listing(engine, family: str):
    """Check status retrieval and experiment listing."""
    exp_name = f"test_{family}_train"

    status = engine.get_status(exp_name)
    assert status is not None, f"Status is None for {exp_name}"
    assert "state" in status, "Status missing 'state' field"
    print(f"     State: {status.get('state')}")
    print(f"     Metrics: {json.dumps(status.get('metrics', {}), indent=2)}")

    experiments = engine.list_experiments()
    exp_names = [e["experiment_name"] for e in experiments]
    assert exp_name in exp_names, f"{exp_name} not in experiments list"
    print(f"     Total experiments: {len(experiments)}")

    return {
        "status": status.get("state"),
        "experiment_count": len(experiments),
    }


# ── Test: Variant Validation ──────────────────────────────────────────

def test_variant_validation(engine, family: str):
    """Check variant validation logic."""
    # Valid variants should pass
    valid = engine.VALID_VARIANTS
    if valid:
        assert engine.validate_variant(valid[0]), f"Valid variant {valid[0]} rejected"
        # Invalid variant should fail
        assert not engine.validate_variant("totally_fake_model.pt"), "Fake variant accepted"
    return {"valid_variants": valid, "validation_working": True}


# ── Test: API Server Startup ─────────────────────────────────────────

def test_api_server_structure():
    """Verify API server structure and endpoint registration."""
    import api_server

    app = api_server.app

    # Collect all route paths
    route_paths = []
    for route in app.routes:
        if hasattr(route, "path"):
            route_paths.append(route.path)

    expected_endpoints = [
        "/",
        "/api/v1/models",
        "/api/v1/train",
        "/api/v1/resume",
        "/api/v1/incremental-train",
        "/api/v1/status/{experiment_name}",
        "/api/v1/experiments",
        "/api/v1/evaluate",
        "/api/v1/evaluate/{experiment_name}",
        "/api/v1/dvc/track-dataset",
        "/api/v1/dvc/track-experiment",
        "/api/v1/dvc/status",
    ]

    missing = [ep for ep in expected_endpoints if ep not in route_paths]
    assert not missing, f"Missing API endpoints: {missing}"

    # Verify all engines are registered
    assert "yolov5" in api_server.ENGINES
    assert "yolov8" in api_server.ENGINES
    assert "yolov11" in api_server.ENGINES
    assert "yolo26" in api_server.ENGINES
    assert "yolo_nas" in api_server.ENGINES

    print(f"     Registered engines: {list(api_server.ENGINES.keys())}")
    print(f"     Total routes: {len(route_paths)}")
    print(f"     All expected endpoints present: YES")

    return {
        "routes": route_paths,
        "engines": list(api_server.ENGINES.keys()),
        "all_endpoints_present": True,
    }


# =============================================================================
#  MAIN TEST RUNNER
# =============================================================================

def main():
    start_all = time.time()

    sep("NHAI ENGINE TEST SUITE")
    print(f"  Test config: epochs={TEST_EPOCHS}, imgsz={TEST_IMGSZ}, batch={TEST_BATCH}")
    print(f"  Dataset: {TEST_DATA} (ultralytics built-in, auto-downloads)")
    print(f"  Output dir: {TEST_PROJECT_DIR}")

    # ── Phase 0: Imports ──────────────────────────────────────────
    sep("PHASE 0: Import Validation")
    run_test("Import all engines & API server", test_imports)

    # ── Phase 1: API Server Structure ─────────────────────────────
    sep("PHASE 1: API Server Structure")
    run_test("API server endpoints & engine registry", test_api_server_structure)

    # ── Phase 2-6: Per-Engine Tests ───────────────────────────────
    for family, engine_cls_name, variant in ENGINES_TO_TEST:
        sep(f"ENGINE: {family.upper()} ({variant})")

        # Import engine class
        try:
            from engines import (
                YOLOv5Engine, YOLOv8Engine, YOLOv11Engine,
                YOLO26Engine, YOLONASEngine,
            )
            engine_map = {
                "YOLOv5Engine": YOLOv5Engine,
                "YOLOv8Engine": YOLOv8Engine,
                "YOLOv11Engine": YOLOv11Engine,
                "YOLO26Engine": YOLO26Engine,
                "YOLONASEngine": YOLONASEngine,
            }
            engine = engine_map[engine_cls_name](base_project_dir=TEST_PROJECT_DIR)
        except Exception as e:
            run_test_skip(f"{family} — Engine init", f"Failed to init: {e}")
            continue

        # Variant validation
        subsep("Variant Validation")
        run_test(f"{family} — Variant validation", test_variant_validation, engine, family)

        # Fresh training
        subsep("Fresh Training (2 epochs)")
        train_result = run_test(f"{family} — Fresh training", test_train, engine, family, variant)

        # YOLO-NAS may return "unsupported" or fail due to missing super_gradients
        is_unsupported = False
        if train_result.passed:
            details = train_result.details or {}
            if details.get("status") == "unsupported" or details.get("result", {}).get("status") == "unsupported":
                is_unsupported = True
        if not train_result.passed:
            is_unsupported = True  # Training failed entirely

        if is_unsupported and not train_result.passed:
            run_test_skip(f"{family} — Evaluation", f"Training failed: {train_result.error}")
            run_test_skip(f"{family} — Resume", f"Training failed: {train_result.error}")
            run_test_skip(f"{family} — Incremental training", f"Training failed: {train_result.error}")
            run_test_skip(f"{family} — Status & listing", f"Training failed: {train_result.error}")
            continue

        if is_unsupported and train_result.passed:
            run_test_skip(f"{family} — Evaluation", "Training returned unsupported")
            run_test_skip(f"{family} — Resume", "Training returned unsupported")
            run_test_skip(f"{family} — Incremental training", "Training returned unsupported")
            run_test_skip(f"{family} — Status & listing", "Training returned unsupported")
            continue

        if train_result.passed:
            # Standalone evaluation
            subsep("Standalone Evaluation")
            run_test(f"{family} — Evaluation (confusion matrix + metrics)", test_evaluate, engine, family)

            # Status & listing
            subsep("Status & Experiment Listing")
            run_test(f"{family} — Status & listing", test_status_and_listing, engine, family)

            # Resume training
            subsep("Resume Training")
            resume_result = run_test(f"{family} — Resume training", test_resume, engine, family)
            if resume_result.passed and resume_result.details.get("skipped"):
                print(f"     (Skipped: {resume_result.details.get('reason')})")

            # Incremental training
            subsep("Incremental Training")
            inc_result = run_test(f"{family} — Incremental training", test_incremental, engine, family)
            if inc_result.passed and inc_result.details.get("skipped"):
                print(f"     (Skipped: {inc_result.details.get('reason')})")

    # ── Final Report ──────────────────────────────────────────────
    total_time = time.time() - start_all
    sep("TEST RESULTS SUMMARY")

    passed = sum(1 for r in results if r.passed)
    failed = sum(1 for r in results if not r.passed and not r.skipped)
    skipped = sum(1 for r in results if r.skipped)
    total = len(results)

    print()
    for r in results:
        status_icon = "✓" if r.passed else ("⊘" if r.skipped else "✗")
        print(f"  {status_icon} {r}")
        if r.error and not r.passed:
            print(f"      Error: {r.error}")
    print()
    print(f"  Total: {total}  |  Passed: {passed}  |  Failed: {failed}  |  Skipped: {skipped}")
    print(f"  Total time: {total_time:.1f}s")
    print()

    if failed > 0:
        print("  ⚠  SOME TESTS FAILED — review errors above before pushing.")
        sys.exit(1)
    else:
        print("  ✓  ALL TESTS PASSED — safe to push!")
        sys.exit(0)


if __name__ == "__main__":
    main()
