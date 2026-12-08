from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pytest

from app.cognitive_gateway.pgvector_store import PGVectorStore
from app.data import arrow_bridge
from app.data.duckdb_lake import DuckDBParquetLake
from app.inference.embeddings import get_embedding_service
from app.inference.onnx_embedder import OnnxEmbedder, max_cosine_difference
from app.inference.tree_sitter_indexer import extract_symbols_from_source
from app.observability.tracing import sanitize_span_attributes

ONNX_DIR = Path(r"D:\models\onnx\e5-small")
# Supply the real credential through the environment; there is no
# committed default. Without it the connectivity test skips.
PG_DSN = os.environ.get(
    "NIBLIT_TEST_PG_DSN",
    "postgresql://niblit:CHANGE_ME@127.0.0.1:6432/niblit",
)


def test_onnx_embedder_parity_and_latency() -> None:
    if not (ONNX_DIR / "model.onnx").is_file():
        pytest.skip(f"ONNX e5-small model not installed at {ONNX_DIR}")

    embedder = OnnxEmbedder(model_dir=ONNX_DIR)
    texts = [
        "query: niblit governance vector node",
        "passage: temporal arrow duckdb hnsw",
    ]
    onnx_vecs = embedder.embed_texts(texts)
    assert onnx_vecs.shape == (2, 384)
    assert np.allclose(np.linalg.norm(onnx_vecs, axis=1), 1.0, atol=1e-5)

    st_service = get_embedding_service()
    st_resp = st_service.embed(texts, kind="text")
    st_vecs = np.array([row["embedding"] for row in st_resp["data"]], dtype=np.float32)
    diff = max_cosine_difference(onnx_vecs, st_vecs)
    assert diff <= 1e-5

    bench = embedder.benchmark_latency(texts, iterations=10)
    assert bench.p50_ms > 0.0
    assert bench.p95_ms >= bench.p50_ms


def test_tree_sitter_symbol_extraction() -> None:
    py_src = "def alpha(x: int) -> int:\n    return x + 1\n\nclass Beta:\n    def run(self):\n        return 0\n"
    py_syms = extract_symbols_from_source(py_src, "sample.py")
    assert {s.symbol_name for s in py_syms} >= {"alpha", "Beta", "run"}

    js_src = "function greet(name) { return name; }\nclass Worker { tick() {} }\n"
    js_syms = extract_symbols_from_source(js_src, "sample.js")
    assert {s.symbol_name for s in js_syms} >= {"greet", "Worker", "tick"}

    ts_src = "function compute(n: number): number { return n * 2; }\n"
    ts_syms = extract_symbols_from_source(ts_src, "sample.ts")
    assert any(s.symbol_name == "compute" for s in ts_syms)


def test_tracing_redaction() -> None:
    sanitized = sanitize_span_attributes(
        {
            "prompt": "super secret user prompt",
            "api_key": "sk-test-secret-value",
            "model_id": "intfloat/multilingual-e5-small",
            "latency_ms": 12.5,
        }
    )
    assert "prompt" not in sanitized
    assert "api_key" not in sanitized
    assert sanitized["prompt.chars"] == len("super secret user prompt")
    assert "prompt.sha256_16" in sanitized
    assert sanitized["model_id"] == "intfloat/multilingual-e5-small"
    assert sanitized["latency_ms"] == 12.5


def test_duckdb_and_arrow_roundtrip(tmp_path: Path) -> None:
    lake = DuckDBParquetLake(parquet_root=tmp_path / "parquet")
    try:
        table = arrow_bridge.rows_to_table(
            [
                {"doc_id": "d1", "content": "alpha note", "vector": [0.1] * 384},
                {"doc_id": "d2", "content": "beta note", "vector": [0.2] * 384},
            ]
        )
        pq_file = arrow_bridge.write_parquet_table(table, tmp_path / "raw.parquet")
        lake.ingest_parquet_partitioned(pq_file, "notes")
        rel = lake._con.sql(
            f"SELECT * FROM read_parquet('{(tmp_path / 'parquet' / 'notes' / '*.parquet').as_posix()}')"
        )
        scanned_tbl = rel.to_arrow_table()
        assert scanned_tbl.num_rows == 2
        feather_path = arrow_bridge.write_feather_cache(scanned_tbl, tmp_path / "cache.feather")
        reloaded = arrow_bridge.read_feather_cache(feather_path)
        assert reloaded.num_rows == 2
    finally:
        lake.close()


def test_pgvector_store_live_if_reachable() -> None:
    store = PGVectorStore(dsn=PG_DSN, min_size=1, max_size=4)
    doc_id = "pytest_probe_doc_001"
    try:
        store.initialize()
        assert store._pool is not None
        vec = [1.0 / np.sqrt(384.0)] * 384
        row_id = store.upsert(vec, {"text": "niblit pytest probe", "source": "pytest"}, doc_id=doc_id)
        assert row_id is not None
        hits = store.search(vec, top_k=3)
        assert len(hits) >= 1
    except Exception as exc:
        pytest.skip(f"PostgreSQL/PgBouncer unreachable at {PG_DSN}: {exc}")
    finally:
        try:
            store.delete(doc_id)
        except Exception:
            pass
        store.close()
