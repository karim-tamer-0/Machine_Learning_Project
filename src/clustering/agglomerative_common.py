"""Shared path, logging, data-loading and environment helpers for agglomerative scripts."""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

from src.clustering import agglomerative_core as core

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PREPROCESSING_OUTPUT_DIR = (
    PROJECT_ROOT / "outputs" / "Clustering" / "agglomerative" / "preprocessing"
)
MODEL_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "Clustering" / "agglomerative"
MODEL_ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "clustering" / "agglomerative"
SPEC_PATH = PROJECT_ROOT / "reports" / "agglomerative_spec.md"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return [json_safe(v) for v in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if value is pd.NA or value is pd.NaT:
        return None
    return value


def git_value(args: list[str]) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def spec_commit_sha() -> str | None:
    return git_value(
        ["log", "-1", "--format=%H", "--", "reports/agglomerative_spec.md"]
    )


def environment_versions() -> dict[str, str]:
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__,
        "platform": platform.platform(),
    }


def setup_logger(
    log_path: Path,
    logger_name: str = "agglomerative",
    mode: str = "w",
) -> logging.Logger:
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(log_path, mode=mode, encoding="utf-8")
    file_handler.setFormatter(fmt)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(fmt)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    logger.propagate = False
    return logger


def load_preprocessing_metadata(
    preprocessing_dir: Path = PREPROCESSING_OUTPUT_DIR,
) -> dict[str, Any]:
    path = Path(preprocessing_dir) / "preprocessing_metadata.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    final_rows = metadata.get("input", {}).get("final_rows")
    if final_rows != 49_859:
        raise ValueError(f"Unexpected preprocessing final_rows: {final_rows}")
    return metadata


def load_sample_matrix(
    preprocessing_dir: Path,
    metadata: dict[str, Any],
    weighting: str,
    representation: str = "main",
) -> tuple[np.ndarray, np.ndarray]:
    entry = metadata["matrices"][weighting][representation]
    path = Path(preprocessing_dir) / entry["sample_matrix_path"]
    df = pd.read_csv(path)
    feature_columns = list(entry["feature_columns"])
    expected_columns = ["row_id", *feature_columns]
    if list(df.columns) != expected_columns:
        raise ValueError(f"Unexpected columns in {path}")
    if len(df) != core.SAMPLE_SIZE:
        raise ValueError(f"Expected {core.SAMPLE_SIZE} sample rows, got {len(df)}")
    if df["row_id"].isna().any():
        raise ValueError("Sample matrix contains missing row_id")
    row_ids = df["row_id"].to_numpy(dtype=np.int64)
    X = df[feature_columns].to_numpy(dtype=np.float64)
    if not np.isfinite(X).all():
        raise ValueError(f"Non-finite values in sample matrix {path}")
    return row_ids, X


def load_full_matrix(
    preprocessing_dir: Path,
    metadata: dict[str, Any],
    weighting: str,
    representation: str = "main",
    preprocessing_artifact_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load the full-population weighted matrix from preprocessing artifacts."""
    entry = metadata["matrices"][weighting][representation]
    if preprocessing_artifact_dir is None:
        preprocessing_artifact_dir = (
            MODEL_ARTIFACT_DIR / "preprocessing"
        )
    path = Path(preprocessing_artifact_dir) / entry["full_matrix_artifact_path"]
    df = pd.read_csv(path)
    feature_columns = list(entry["feature_columns"])
    expected_columns = ["row_id", *feature_columns]
    if list(df.columns) != expected_columns:
        raise ValueError(f"Unexpected columns in {path}")
    if df["row_id"].isna().any():
        raise ValueError("Full matrix contains missing row_id")
    row_ids = df["row_id"].to_numpy(dtype=np.int64)
    X = df[feature_columns].to_numpy(dtype=np.float64)
    if not np.isfinite(X).all():
        raise ValueError(f"Non-finite values in full matrix {path}")
    return row_ids, X


def standalone_fit(
    X: np.ndarray,
    linkage_method: str,
    metric: str,
    k: int,
    tree_labels: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float | None]:
    """Time a fresh standalone sklearn AgglomerativeClustering fit."""
    model = AgglomerativeClustering(
        n_clusters=int(k), linkage=linkage_method, metric=metric
    )
    start = time.perf_counter()
    model.fit(X)
    elapsed = float(time.perf_counter() - start)
    labels = model.labels_.astype(np.int64)
    ari = (
        float(adjusted_rand_score(tree_labels, labels))
        if tree_labels is not None
        else None
    )
    return labels, elapsed, ari
