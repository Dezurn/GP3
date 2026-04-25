from pathlib import Path
import subprocess


BASE_DIR = Path("/Users/dezurn/Desktop/СМАДиМО/ГП3")
DATA_DIR = BASE_DIR / "датасеты"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
SCRIPTS_DIR = BASE_DIR / "scripts"


def run_schema_extraction():
    ARTIFACTS_DIR.mkdir(exist_ok=True)

    output_file = ARTIFACTS_DIR / "schema.json"

    result = subprocess.run(
        [
            "python3",
            str(SCRIPTS_DIR / "schema_extractor.py"),
            "--data-dir",
            str(DATA_DIR),
            "--output",
            str(output_file),
        ],
        capture_output=True,
        text=True,
    )

    return {
        "stdout": result.stdout,
        "stderr": result.stderr,
        "schema_path": str(output_file),
    }