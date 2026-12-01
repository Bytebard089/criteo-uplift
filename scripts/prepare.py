"""Step 1: download the data (311 MB) and write the full table, training sample and test set as Parquet."""

import duckdb

from criteo_uplift import data

if __name__ == "__main__":
    data.download()
    data.prepare()
    con = duckdb.connect()
    for path in (data.FULL, data.TRAIN, data.TEST):
        n, treated, visits, conversions = con.execute(
            f"SELECT count(*), avg(treatment), avg(visit), avg(conversion) FROM '{path}'"
        ).fetchone()
        print(f"{path}: {n:,} rows, treated {treated:.4f}, visit {visits:.5f}, conversion {conversions:.5f}")
