from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "datasets"
GENERATED_CODE_DIR = BASE_DIR / "generated_code"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
LOGS_DIR = BASE_DIR / "logs"
MEMORY_DIR = BASE_DIR / "memory"
SCRIPTS_DIR = BASE_DIR / "scripts"

SCHEMA_OUTPUT_PATH = ARTIFACTS_DIR / "schema.json"


def ensure_directories():
    for path in [
        DATA_DIR,
        GENERATED_CODE_DIR,
        ARTIFACTS_DIR,
        LOGS_DIR,
        MEMORY_DIR,
        SCRIPTS_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)