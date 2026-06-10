from pathlib import Path


MODEL_NAME = "mistral"

BASE_DIR = Path(__file__).resolve().parent.parent

RUBRIC_PATH = str(BASE_DIR / "data" / "rubric")
SUBMISSION_PATH = str(BASE_DIR / "data" / "submissions")
OUTPUT_PATH = str(BASE_DIR / "outputs")

CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200
TOP_K = 2
VECTOR_DB_DIR = str(BASE_DIR / "chroma_db")
