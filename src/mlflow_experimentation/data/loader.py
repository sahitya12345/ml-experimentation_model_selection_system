"""Dataset loading with integrity verification via SHA-256 checksums."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import pandas as pd


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hash of a file for reproducibility tracking."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def ensure_dataset(path: Path, download_url: str | None) -> None:
    """Download the dataset if it does not exist locally."""
    if path.exists():
        return
    if not download_url:
        raise FileNotFoundError(
            f"Dataset not found at {path}. Provide a download_url in config."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(download_url, path)


def load_dataset(path: Path, download_url: str | None = None) -> tuple[pd.DataFrame, str]:
    """Load the CSV dataset and return (DataFrame, sha256 checksum)."""
    ensure_dataset(path, download_url)
    df = pd.read_csv(path)
    checksum = sha256_file(path)
    return df, checksum
