from __future__ import annotations

from pathlib import Path
from typing import Any
import pyarrow as pa
import pyarrow.feather as feather
import pyarrow.parquet as pq


def rows_to_table(rows: list[dict[str, Any]]) -> pa.Table:
    return pa.Table.from_pylist(rows) if rows else pa.table({})


def table_to_batches(table: pa.Table, batch_size: int = 1024) -> list[pa.RecordBatch]:
    if table.num_rows == 0:
        return []
    return table.to_batches(max_chunksize=max(1, int(batch_size)))


def write_feather_cache(table: pa.Table, cache_path: Path) -> Path:
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    feather.write_feather(table, cache_path, compression="lz4")
    return cache_path


def read_feather_cache(cache_path: Path) -> pa.Table:
    return feather.read_table(Path(cache_path))


def write_parquet_table(table: pa.Table, parquet_path: Path) -> Path:
    parquet_path = Path(parquet_path)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, parquet_path)
    return parquet_path


def ingest_table_to_pgvector(store: Any, table: pa.Table, *, batch_size: int = 1024) -> int:
    if table.num_rows == 0:
        return 0
    upserted = 0
    for batch in table_to_batches(table, batch_size=batch_size):
        for row in batch.to_pylist():
            doc_id = str(row.get("doc_id") or "")
            if not doc_id:
                continue
            vec = row.get("vector")
            content = str(row.get("content") or "")
            meta = dict(row.get("metadata") or {})
            if content and "content" not in meta:
                meta["content"] = content
            if vec is not None:
                store.upsert(list(vec), meta, doc_id=doc_id)
                upserted += 1
    return upserted
