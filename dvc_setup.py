"""
DVC Setup & Dataset Pipeline for Fire Detection.
─────────────────────────────────────────────────
Proper Python script (converted from Colab notebook).
Initializes DVC, downloads dataset, and tracks it.

Usage:
    python dvc_setup.py --init           # Initialize DVC in the project
    python dvc_setup.py --download       # Download dataset from Kaggle
    python dvc_setup.py --track          # Track dataset with DVC
    python dvc_setup.py --all            # Do all of the above
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path


def run_cmd(cmd: list[str], cwd: str = None, check: bool = True):
    """Run a shell command and print output."""
    print(f"  → {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd)
    if result.stdout.strip():
        print(result.stdout.strip())
    if result.stderr.strip():
        print(result.stderr.strip(), file=sys.stderr)
    if check and result.returncode != 0:
        print(f"  ⚠ Command failed with exit code {result.returncode}")
    return result


def init_dvc(project_dir: str):
    """Initialize git + DVC in the project directory."""
    print("\n═══ Initializing DVC ═══")

    # Check if git is initialized
    git_dir = Path(project_dir) / ".git"
    if not git_dir.exists():
        print("  Initializing git repository...")
        run_cmd(["git", "init"], cwd=project_dir)
    else:
        print("  Git already initialized ✓")

    # Check if DVC is initialized
    dvc_dir = Path(project_dir) / ".dvc"
    if not dvc_dir.exists():
        print("  Initializing DVC...")
        run_cmd(["dvc", "init"], cwd=project_dir)
        run_cmd(["git", "add", ".dvc", ".dvcignore"], cwd=project_dir)
        run_cmd(["git", "commit", "-m", "Initialize DVC project"], cwd=project_dir)
    else:
        print("  DVC already initialized ✓")

    run_cmd(["dvc", "version"], cwd=project_dir, check=False)


def download_dataset(project_dir: str, output_dir: str = "datasets/D-Fire"):
    """Download fire/smoke detection dataset from Kaggle."""
    print("\n═══ Downloading Dataset ═══")

    dataset_path = Path(project_dir) / output_dir
    dataset_path.mkdir(parents=True, exist_ok=True)

    # Check for Kaggle credentials
    kaggle_token = os.environ.get("KAGGLE_API_TOKEN") or os.environ.get("KAGGLE_KEY")
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"

    if not kaggle_token and not kaggle_json.exists():
        print("  ⚠ Kaggle credentials not found!")
        print("  Set KAGGLE_API_TOKEN env var, or place kaggle.json in ~/.kaggle/")
        print("  Skipping download.")
        return None

    try:
        import kagglehub
        path = kagglehub.dataset_download(
            "sayedgamal99/smoke-fire-detection-yolo",
            output_dir=str(dataset_path),
        )
        print(f"  Dataset downloaded to: {path}")
        return str(dataset_path)
    except ImportError:
        print("  kagglehub not installed. Trying kaggle CLI...")
        result = run_cmd([
            "kaggle", "datasets", "download",
            "-d", "sayedgamal99/smoke-fire-detection-yolo",
            "-p", str(dataset_path),
            "--unzip",
        ], cwd=project_dir, check=False)
        if result.returncode == 0:
            return str(dataset_path)
        print("  ⚠ Download failed. Install kagglehub: pip install kagglehub")
        return None


def track_dataset(project_dir: str, dataset_path: str = "datasets/D-Fire"):
    """Track dataset with DVC."""
    print("\n═══ Tracking Dataset with DVC ═══")

    full_path = Path(project_dir) / dataset_path
    if not full_path.exists():
        print(f"  ⚠ Dataset not found at {full_path}")
        print("  Run with --download first.")
        return

    run_cmd(["dvc", "add", dataset_path], cwd=project_dir)

    # Git-add the DVC tracking files
    dvc_file = f"{dataset_path}.dvc"
    gitignore = str(Path(dataset_path).parent / ".gitignore")

    if Path(project_dir, dvc_file).exists():
        run_cmd(["git", "add", dvc_file, gitignore], cwd=project_dir)
        run_cmd(["git", "commit", "-m", f"DVC: track {dataset_path}"], cwd=project_dir)
        print("  Dataset tracked with DVC ✓")
    else:
        print("  ⚠ DVC tracking file not created")

    # Show status
    run_cmd(["dvc", "status"], cwd=project_dir, check=False)
    run_cmd(["git", "status", "--short"], cwd=project_dir, check=False)


def create_dvc_pipeline(project_dir: str):
    """Create a dvc.yaml pipeline file for reproducible training."""
    print("\n═══ Creating DVC Pipeline ═══")

    pipeline_content = """\
# DVC Pipeline for Fire & Smoke Detection
# Run with: dvc repro

stages:
  train:
    cmd: >
      python -c "
      from engines import YOLOv11Engine;
      engine = YOLOv11Engine();
      engine.train_new_model({
        'experiment_name': 'fire_smoke_v1',
        'model_variant': 'yolo11n.pt',
        'data_yaml': 'datasets/D-Fire/data.yaml',
        'epochs': 50,
        'imgsz': 640,
        'batch_size': 16,
      })"
    deps:
      - engines/
      - datasets/D-Fire/data.yaml
    outs:
      - runs/no_code_projects/fire_smoke_v1/weights/:
          persist: true
    metrics:
      - runs/no_code_projects/fire_smoke_v1/status.json:
          cache: false
"""

    pipeline_path = Path(project_dir) / "dvc.yaml"
    if pipeline_path.exists():
        print("  dvc.yaml already exists. Skipping.")
    else:
        pipeline_path.write_text(pipeline_content)
        print("  Created dvc.yaml ✓")
        run_cmd(["git", "add", "dvc.yaml"], cwd=project_dir)
        run_cmd(["git", "commit", "-m", "Add DVC training pipeline"], cwd=project_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DVC Setup for Fire Detection")
    parser.add_argument("--init", action="store_true", help="Initialize DVC")
    parser.add_argument("--download", action="store_true", help="Download dataset")
    parser.add_argument("--track", action="store_true", help="Track dataset with DVC")
    parser.add_argument("--pipeline", action="store_true", help="Create DVC pipeline")
    parser.add_argument("--all", action="store_true", help="Do everything")
    parser.add_argument("--project-dir", default=".", help="Project root directory")
    parser.add_argument("--dataset-dir", default="datasets/D-Fire", help="Dataset output dir")

    args = parser.parse_args()

    project = os.path.abspath(args.project_dir)

    if args.all or args.init:
        init_dvc(project)

    if args.all or args.download:
        download_dataset(project, args.dataset_dir)

    if args.all or args.track:
        track_dataset(project, args.dataset_dir)

    if args.all or args.pipeline:
        create_dvc_pipeline(project)

    if not any([args.init, args.download, args.track, args.pipeline, args.all]):
        parser.print_help()
        print("\n  Example: python dvc_setup.py --all")
