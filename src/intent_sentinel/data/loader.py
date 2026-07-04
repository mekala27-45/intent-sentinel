"""Download, verify, and cache the UCI Online Shoppers dataset.

Integrity is enforced with a SHA-256 checksum pinned in ``config.yaml`` — a
stranger who clones the repo gets *exactly* the bytes this model was trained on,
or the pipeline fails loudly.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import requests

from intent_sentinel.config import PROJECT_ROOT, AppConfig, get_config, get_settings
from intent_sentinel.logging_setup import configure_logging, get_logger

log = get_logger(__name__)

_DOWNLOAD_TIMEOUT_S = 120
_CHUNK = 1 << 16


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else PROJECT_ROOT / path


def download_dataset(config: AppConfig | None = None, *, force: bool = False) -> Path:
    """Ensure the raw CSV exists locally and matches the pinned checksum.

    Returns the path to the verified file. Idempotent: a cached file with a
    matching checksum is reused without re-downloading.
    """
    config = config or get_config()
    dest = _resolve(config.data.raw_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and not force:
        actual = _sha256(dest)
        if actual == config.data.sha256:
            log.info("dataset.cache_hit", path=str(dest))
            return dest
        log.warning("dataset.checksum_mismatch_cached", expected=config.data.sha256, actual=actual)

    log.info("dataset.download_start", url=config.data.url)
    resp = requests.get(config.data.url, timeout=_DOWNLOAD_TIMEOUT_S)
    resp.raise_for_status()
    dest.write_bytes(resp.content)

    actual = _sha256(dest)
    if actual != config.data.sha256:
        dest.unlink(missing_ok=True)
        raise ValueError(
            f"Checksum mismatch for {config.data.url}: "
            f"expected {config.data.sha256}, got {actual}"
        )

    log.info("dataset.download_ok", path=str(dest), bytes=len(resp.content))
    return dest


def load_raw(config: AppConfig | None = None) -> pd.DataFrame:
    """Download (if needed) and load the raw dataset as a DataFrame."""
    config = config or get_config()
    path = download_dataset(config)
    df = pd.read_csv(path)
    log.info("dataset.loaded", rows=int(df.shape[0]), cols=int(df.shape[1]))
    return df


def main() -> None:
    """CLI entry point: ``python -m intent_sentinel.data.loader``."""
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    df = load_raw()
    log.info(
        "dataset.summary",
        shape=list(df.shape),
        target_positive_rate=float(df["Revenue"].mean()),
    )


if __name__ == "__main__":
    main()
