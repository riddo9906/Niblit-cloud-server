from __future__ import annotations

from pathlib import Path
from typing import Any
import duckdb
import pyarrow as pa


class DuckDBParquetLake:
    def __init__(self, parquet_root: Path | str = Path(r"D:\NiblitAIOS\data\parquet")) -> None:
        self.parquet_root = Path(parquet_root)
        self.parquet_root.mkdir(parents=True, exist_ok=True)
        self._con = duckdb.connect(database=":memory:")

    def ingest_parquet_partitioned(
        self,
        source_file: Path | str,
        dataset_name: str,
        partition_cols: list[str] | None = None,
    ) -> Path:
        src = Path(source_file)
        out_dir = self.parquet_root / dataset_name
        out_dir.mkdir(parents=True, exist_ok=True)
        rel = self._con.read_parquet(str(src))
        if partition_cols:
            rel.write_parquet(
                str(out_dir),
                partition_by=list(partition_cols),
                overwrite_or_ignore=True,
            )
        else:
            rel.write_parquet(str(out_dir / "data.parquet"), overwrite=True)
        return out_dir

    def ingest_csv_partitioned(
        self,
        source_csv: Path | str,
        dataset_name: str,
        partition_cols: list[str] | None = None,
    ) -> Path:
        src = Path(source_csv)
        out_dir = self.parquet_root / dataset_name
        out_dir.mkdir(parents=True, exist_ok=True)
        rel = self._con.read_csv(str(src))
        if partition_cols:
            rel.write_parquet(
                str(out_dir),
                partition_by=list(partition_cols),
                overwrite_or_ignore=True,
            )
        else:
            rel.write_parquet(str(out_dir / "data.parquet"), overwrite=True)
        return out_dir

    def query_arrow(self, sql: str, params: list[Any] | None = None, **arrow_views: pa.Table) -> pa.Table:
        for name, tbl in arrow_views.items():
            self._con.register(name, tbl)
        try:
            cur = self._con.execute(sql, params) if params is not None else self._con.execute(sql)
            return cur.arrow()
        finally:
            for name in arrow_views:
                self._con.unregister(name)

    def scan_dataset_arrow(self, dataset_name: str, sql_filter: str = "1=1") -> pa.Table:
        pattern = str((self.parquet_root / dataset_name / "**" / "*.parquet")).replace("\\", "/")
        sql = f"SELECT * FROM read_parquet('{pattern}', hive_partitioning=true) WHERE {sql_filter}"
        return self._con.execute(sql).arrow()

    def close(self) -> None:
        self._con.close()
