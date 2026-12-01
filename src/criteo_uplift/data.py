"""Download the Criteo uplift data and split it into a training sample and a held-out test set."""

from __future__ import annotations

import urllib.request
from pathlib import Path

URL = "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz"
EXPECTED_BYTES = 311_422_618

DATA = Path("data")
RAW = DATA / "raw" / "criteo-research-uplift-v2.1.csv.gz"
FULL = DATA / "criteo.parquet"
TRAIN = DATA / "train_sample.parquet"
TEST = DATA / "test.parquet"

FEATURES = [f"f{i}" for i in range(12)]
OUTCOMES = ["visit", "conversion"]
# `exposure` (did the user actually see an ad) is only known after treatment, so it is
# never used as a feature: it would leak the outcome of the experiment into the model.
POST_TREATMENT = ["exposure"]

SEED = 20261201
TEST_SHARE = 0.30
TRAIN_ROWS = 3_000_000


def download(path: Path = RAW) -> Path:
    if path.exists() and path.stat().st_size == EXPECTED_BYTES:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(URL, tmp)
    if tmp.stat().st_size != EXPECTED_BYTES:
        raise RuntimeError(f"download is {tmp.stat().st_size} bytes, expected {EXPECTED_BYTES}")
    tmp.rename(path)
    return path
