"""Answering a subtitle request leaves no copy of the transcript behind."""

from __future__ import annotations

import io
import tempfile
from pathlib import Path

import pytest
from fastapi import UploadFile

from asr.engine.base import ASRBase
from asr.schemas.audio_engine import Output

pytestmark = [pytest.mark.unit, pytest.mark.asr]


@pytest.mark.parametrize("output", list(Output))
def test_nothing_is_written(output: Output, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(ASRBase, "_write_output_body", lambda *a, **k: {"t": "x"} if output == Output.JSON else "x")
    upload = UploadFile(file=io.BytesIO(b""), filename="private.wav")

    response = ASRBase.helper_write_output(object.__new__(_Engine), file=upload, result=None, output=output)

    assert list(tmp_path.iterdir()) == []
    assert "x-temp-path" not in response.headers
    assert 'filename="private.' in response.headers["content-disposition"]


class _Engine(ASRBase):
    """Only so an instance exists: the method under test uses no engine state."""


_Engine.__abstractmethods__ = frozenset()
