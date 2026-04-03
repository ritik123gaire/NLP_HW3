"""Paths and shared constants for the hate speech classification pipeline."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

TRAIN_CSV = DATA_DIR / "train_comments.csv"
VAL_CSV = DATA_DIR / "val_comments.csv"
TEST_CSV = DATA_DIR / "test_comments.csv"
STATS_JSON = DATA_DIR / "split_stats.json"

# Binary label: 1 = hate / positive, 0 = not hate
LABEL_COL = "label"
TEXT_COL = "text"
ID_COL = "comment_id"

# Models (base checkpoints, not task-specific)
MODEL_DISTILBERT = "distilbert-base-uncased"
MODEL_ROBERTA = "roberta-base"

RANDOM_STATE = 42
