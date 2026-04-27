import subprocess

from config import ARTIFACTS_DIR, DATA_DIR, SCRIPTS_DIR, ensure_directories


def run_schema_extraction():
    ensure_directories()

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
