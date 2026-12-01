"""Download the Criteo uplift data and split it into a training sample and a held-out test set."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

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


def load_raw(path: Path = RAW) -> pa.Table:
    """Read the gzipped CSV with DuckDB, in file order, with compact column types."""
    types = {f: "FLOAT" for f in FEATURES} | {c: "UTINYINT" for c in ["treatment", *OUTCOMES, *POST_TREATMENT]}
    con = duckdb.connect()
    con.execute("SET preserve_insertion_order = true")
    # `types` maps by column name; `columns` would map by position and could silently swap visit and conversion.
    table = con.read_csv(str(path), header=True, dtype=types).to_arrow_table()
    check_against_card(table)
    return table


def check_against_card(table: pa.Table) -> None:
    """Fail loudly if the loaded data does not match the figures on the dataset card."""
    card = {"visit": 0.046992, "conversion": 0.00292, "treatment": 0.85}
    if table.num_rows != 13_979_592:
        raise ValueError(f"expected 13,979,592 rows, got {table.num_rows:,}")
    for col, expected in card.items():
        observed = table[col].to_numpy().mean()
        if abs(observed - expected) > 0.01 * max(expected, 0.1):
            raise ValueError(f"{col} mean is {observed:.6f}, the card says {expected}")


def stratified_mask(strata: np.ndarray, share: float, rng: np.random.Generator) -> np.ndarray:
    """Pick `share` of the rows inside every stratum, so each stratum keeps its proportion."""
    mask = np.zeros(len(strata), dtype=bool)
    for value in np.unique(strata):
        idx = np.flatnonzero(strata == value)
        mask[rng.choice(idx, size=round(len(idx) * share), replace=False)] = True
    return mask


def split(table: pa.Table, seed: int = SEED) -> tuple[pa.Table, pa.Table]:
    """Hold out 30% for testing, then draw the training sample from the other 70%.

    Strata are treatment x visit x conversion, so the rare converters (0.3% of users) are
    split in exact proportion instead of by luck.
    """
    rng = np.random.default_rng(seed)
    t = table["treatment"].to_numpy()
    v = table["visit"].to_numpy()
    c = table["conversion"].to_numpy()
    strata = t.astype(np.int16) * 4 + v * 2 + c
    is_test = stratified_mask(strata, TEST_SHARE, rng)

    pool = np.flatnonzero(~is_test)
    share = min(1.0, TRAIN_ROWS / len(pool))
    in_train = np.zeros(len(t), dtype=bool)
    in_train[pool[stratified_mask(strata[pool], share, rng)]] = True
    return table.filter(pa.array(in_train)), table.filter(pa.array(is_test))


def prepare() -> None:
    table = load_raw()
    pq.write_table(table, FULL, compression="zstd")
    train, test = split(table)
    pq.write_table(train, TRAIN, compression="zstd")
    pq.write_table(test, TEST, compression="zstd")


def arrays(path: Path, outcome: str):
    """Features, treatment and one outcome as NumPy arrays."""
    table = pq.read_table(path, columns=[*FEATURES, "treatment", outcome])
    X = np.column_stack([table[f].to_numpy() for f in FEATURES])
    return X, table["treatment"].to_numpy().astype(np.int8), table[outcome].to_numpy().astype(np.int8)
