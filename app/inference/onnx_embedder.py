from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import time
import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

from app.config import default_onnx_model_dir


def mean_pool_l2_normalize(
    token_embeddings: np.ndarray, attention_mask: np.ndarray
) -> np.ndarray:
    mask = np.expand_dims(attention_mask, axis=-1).astype(np.float32)
    summed = np.sum(token_embeddings * mask, axis=1)
    counts = np.clip(np.sum(mask, axis=1), a_min=1e-9, a_max=None)
    pooled = summed / counts
    norms = np.linalg.norm(pooled, axis=1, keepdims=True)
    return pooled / np.clip(norms, a_min=1e-12, a_max=None)


def max_cosine_difference(vecs_a: np.ndarray, vecs_b: np.ndarray) -> float:
    a = np.asarray(vecs_a, dtype=np.float64)
    b = np.asarray(vecs_b, dtype=np.float64)
    diffs: list[float] = []
    for row_a, row_b in zip(a, b):
        denom = float(np.linalg.norm(row_a) * np.linalg.norm(row_b))
        cos_sim = float(np.dot(row_a, row_b) / denom) if denom > 0.0 else 0.0
        diffs.append(abs(1.0 - cos_sim))
    return max(diffs, default=0.0)


@dataclass(frozen=True)
class EmbedLatencyBenchmark:
    p50_ms: float
    p95_ms: float
    iterations: int


class OnnxEmbedder:
    def __init__(self, model_dir: Path | str | None = None) -> None:
        self.model_dir = Path(model_dir or default_onnx_model_dir())
        onnx_file = self.model_dir / "model.onnx"
        if not onnx_file.exists():
            raise FileNotFoundError(f"ONNX model not found at {onnx_file}")
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        self.session = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
        self._input_names = {inp.name for inp in self.session.get_inputs()}

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="np",
        )
        feed: dict[str, np.ndarray] = {}
        for name in self._input_names:
            if name in encoded:
                feed[name] = encoded[name].astype(np.int64)
            elif name == "token_type_ids":
                feed[name] = np.zeros_like(encoded["input_ids"], dtype=np.int64)
        outputs = self.session.run(None, feed)
        return mean_pool_l2_normalize(outputs[0], encoded["attention_mask"])

    def benchmark_latency(self, texts: list[str], iterations: int = 30) -> EmbedLatencyBenchmark:
        self.embed_texts(texts[:1])
        timings_ms: list[float] = []
        for _ in range(iterations):
            t0 = time.perf_counter()
            self.embed_texts(texts)
            timings_ms.append((time.perf_counter() - t0) * 1000.0)
        arr = np.array(timings_ms, dtype=np.float64)
        return EmbedLatencyBenchmark(
            p50_ms=float(np.percentile(arr, 50)),
            p95_ms=float(np.percentile(arr, 95)),
            iterations=iterations,
        )


def resolve_embedding_backend() -> str:
    val = os.getenv("NIBLIT_EMBEDDING_BACKEND", "onnx").strip().lower()
    return val if val in {"onnx", "st"} else "onnx"
