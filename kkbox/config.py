"""Project paths and dataset constants."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
CACHE = ROOT / "data/cache"
WORK = ROOT / "data/work"
BASELINE = ROOT / "models/baseline"
STAGE1 = ROOT / "models/stage1"
STAGE2 = ROOT / "models/stage2"
RESULTS = ROOT / "results"

TRAIN_ROWS = 7_377_418
TEST_ROWS = 2_556_790
# Five equal, consecutive training blocks: EDGES[k] is the first row of block k (from 0).
EDGES = [TRAIN_ROWS * i // 5 for i in range(6)]

# Partition numbers used throughout the package.
DEVELOPMENT = 3  # fourth block, used to fit the corrections
VALIDATION = 4  # fifth block, used for evaluation
TEST = 5  # competition test set
