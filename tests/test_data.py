from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest

from intent_sentinel.config import get_config
from intent_sentinel.data import loader


class _FakeResponse:
    def __init__(self, content: bytes) -> None:
        self.content = content

    def raise_for_status(self) -> None:  # pragma: no cover - trivial
        return None


def test_checksum_mismatch_deletes_and_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = get_config().model_copy(
        update={
            "data": get_config().data.model_copy(
                update={"raw_path": str(tmp_path / "d.csv"), "sha256": "deadbeef"}
            )
        }
    )
    monkeypatch.setattr(loader.requests, "get", lambda *a, **k: _FakeResponse(b"not-the-data"))

    with pytest.raises(ValueError, match="Checksum mismatch"):
        loader.download_dataset(config, force=True)
    assert not (tmp_path / "d.csv").exists()  # corrupt download removed


def test_download_ok_and_cache_hit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = b"col\n1\n2\n"
    digest = hashlib.sha256(payload).hexdigest()
    dest = tmp_path / "d.csv"
    config = get_config().model_copy(
        update={
            "data": get_config().data.model_copy(update={"raw_path": str(dest), "sha256": digest})
        }
    )

    calls: list[Any] = []

    def _get(*a: Any, **k: Any) -> _FakeResponse:
        calls.append(1)
        return _FakeResponse(payload)

    monkeypatch.setattr(loader.requests, "get", _get)

    p1 = loader.download_dataset(config)
    p2 = loader.download_dataset(config)  # should hit cache, no 2nd request
    assert p1 == p2 == dest
    assert len(calls) == 1
