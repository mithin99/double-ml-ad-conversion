from pathlib import Path
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parent


def run_python_script(script_path: str) -> None:
    full_path = PROJECT_ROOT / script_path
    print(f"Running script: {full_path}")
    subprocess.run([sys.executable, str(full_path)], check=True)


def run_notebook(notebook_path: str) -> None:
    full_path = PROJECT_ROOT / notebook_path
    print(f"Running notebook: {full_path}")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "jupyter",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            "--inplace",
            str(full_path),
        ],
        check=True,
    )


def main() -> None:
    run_python_script("src/preprocess.py")
    run_notebook("notebooks/01_data_processing.ipynb")
    run_notebook("notebooks/02_baseline_models.ipynb")
    run_notebook("notebooks/03_doubleml_estimation.ipynb")
    print("Pipeline completed successfully.")


if __name__ == "__main__":
    main()