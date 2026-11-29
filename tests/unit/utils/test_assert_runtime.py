"""The pure helpers behind assert_runtime.py's build-variant checks.

The checks themselves run inside the images at build time (that is the point
of them). What is tested here is the logic that decides pass or fail, each
case PROVEN able to fail: a check that cannot reject the wrong build is an
assumption, not a check.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

from assert_runtime import (  # noqa: E402
    CT2_GPU_MARKER,
    DRIVER_PROVIDED,
    TORCH_BUILDS,
    VARIANTS,
    build_of,
    check_build,
    file_contains,
    main,
    parse_ldd_missing,
    unresolved_libraries,
)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("version", "build"),
    [("2.15.0+cpu", "cpu"), ("2.15.0+cu132", "cu132"), ("2.15.0+rocm7.14", "rocm7.14"), ("2.15.0", "")],
)
def test_build_of(version: str, build: str) -> None:
    assert build_of(version) == build


@pytest.mark.unit
@pytest.mark.parametrize(
    ("version", "want", "ok"),
    [
        ("2.15.0+cpu", "cpu", True),
        ("2.15.0+cu132", "cu", True),
        ("2.11.0+cu130", "cu", True),
        ("2.15.0+rocm7.14", "rocm", True),
        # The class of bug behind the torch 2.13 outage hides here: right version, wrong build.
        ("2.15.0", "cpu", False),
        ("2.15.0+cu132", "cpu", False),
        ("2.15.0+cpu", "cu", False),
        ("2.15.0+cpu", "rocm", False),
        ("2.15.0+rocm7.14", "cu", False),
        # "cpu" must not match by substring of something else.
        ("2.15.0+xpu", "cpu", False),
    ],
)
def test_check_build(version: str, want: str, ok: bool) -> None:
    failures: list[str] = []
    check_build(failures, "torch", version, want)
    assert (failures == []) is ok
    if not ok:
        assert version in failures[0] and f"+{want}" in failures[0]


@pytest.mark.unit
def test_every_gpu_variant_has_its_builds_and_ct2_marker() -> None:
    for variant in ("cuda", "rocm"):
        assert variant in VARIANTS
        assert set(TORCH_BUILDS[variant]) == {"torch", "torchaudio", "torchcodec"}
        assert CT2_GPU_MARKER[variant]
    # PyTorch publishes no ROCm torchcodec: the ROCm image ships the CPU one.
    assert TORCH_BUILDS["rocm"]["torchcodec"] == "cpu"
    assert TORCH_BUILDS["full"] == {"torch": "cpu", "torchaudio": "cpu", "torchcodec": "cpu"}
    # torchaudio 2.11 has no cu132 build and its cu130 one refuses torch cu132.
    assert TORCH_BUILDS["cuda"]["torchaudio"] == "cpu"


@pytest.mark.unit
def test_file_contains_finds_a_marker_split_across_chunks(tmp_path: Path) -> None:
    lib = tmp_path / "libctranslate2.so"
    marker = b"libcublas.so.12"
    # Put the marker straddling the 16-byte chunk boundary.
    lib.write_bytes(b"x" * 10 + marker + b"y" * 40)
    assert file_contains(lib, marker, chunk=16)
    assert not file_contains(lib, b"libamdhip64.so", chunk=16)


@pytest.mark.unit
def test_file_contains_on_an_empty_file(tmp_path: Path) -> None:
    lib = tmp_path / "empty.so"
    lib.write_bytes(b"")
    assert not file_contains(lib, b"libcublas.so.12")


@pytest.mark.unit
def test_unknown_variant_is_refused() -> None:
    with pytest.raises(SystemExit):
        main(["--variant", "metal"])


LDD_OUTPUT = """\
\tlinux-vdso.so.1 (0x00007ffd1a3f2000)
\tlibcublasLt.so.13 => /app/.venv/lib/python3.11/site-packages/nvidia/cu13/lib/libcublasLt.so.13 (0x00007f0)
\tlibcudnn.so.9 => not found
\tlibcuda.so.1 => not found
\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x00007f1)
"""


@pytest.mark.unit
def test_parse_ldd_missing_reports_only_unresolved_sonames() -> None:
    assert parse_ldd_missing(LDD_OUTPUT) == {"libcudnn.so.9", "libcuda.so.1"}


@pytest.mark.unit
def test_only_the_driver_may_be_missing() -> None:
    # The CUDA image gate: libcuda.so.1 comes from the host at run time, but a
    # missing cuDNN is a broken image and must not be excused with it.
    assert parse_ldd_missing(LDD_OUTPUT) - DRIVER_PROVIDED == {"libcudnn.so.9"}
    resolved = LDD_OUTPUT.replace("libcudnn.so.9 => not found", "")
    assert parse_ldd_missing(resolved) - DRIVER_PROVIDED == set()


@pytest.mark.unit
def test_unresolved_libraries_fails_on_a_missing_file(tmp_path: Path) -> None:
    failures: list[str] = []
    assert unresolved_libraries(failures, tmp_path / "nope.so") is None
    assert failures and "does not exist" in failures[0]


def test_agent_variant_is_known_and_forbids_speech_engines() -> None:
    from assert_runtime import AGENT_FORBIDDEN, KOKORO_FORBIDDEN

    assert "agent" in VARIANTS
    assert set(KOKORO_FORBIDDEN) <= set(AGENT_FORBIDDEN)
    assert {"faster_whisper", "ctranslate2", "kokoro_onnx"} <= set(AGENT_FORBIDDEN)


def test_check_agent_reports_a_module_that_does_not_import(monkeypatch: pytest.MonkeyPatch) -> None:
    import assert_runtime

    monkeypatch.setattr(assert_runtime, "AGENT_REQUIRED", ("json", "voice_agent_does_not_exist"))
    failures: list[str] = []
    assert_runtime.check_agent(failures)
    assert len(failures) == 1
    assert "voice_agent_does_not_exist does not import" in failures[0]


def test_check_noise_filter_reports_a_missing_library(tmp_path) -> None:
    import assert_runtime

    failures: list[str] = []
    assert_runtime.check_noise_filter(failures, str(tmp_path / "missing.so"))
    assert len(failures) == 1 and failures[0].startswith("noise filter ")


def test_check_absent_flags_an_installed_forbidden_module() -> None:
    import assert_runtime

    failures: list[str] = []
    assert_runtime.check_absent(failures, ("json", "surely_not_installed_xyz"))
    assert failures == ["json is installed but must not be in this image"]


# Which checks each variant runs, in order. Pinned so that moving the dispatch
# into VARIANT_CHECKS (or adding a variant) cannot silently drop or add one.
EXPECTED_CHECKS = {
    "full": ["interpreter", "asr", "torch:full", "whisper_torch", "xtts:full", "stream", "kokoro:False"],
    "kokoro": ["interpreter", "asr", "kokoro:True", "absent:kokoro"],
    "cuda": ["interpreter", "asr", "torch:cuda", "whisper_torch", "xtts:cuda", "ct2:cuda", "ort:cuda", "kokoro:True"],
    "rocm": ["interpreter", "asr", "torch:rocm", "whisper_torch", "xtts:rocm", "ct2:rocm", "ort:rocm", "kokoro:True"],
    "agent": ["interpreter", "agent", "noise_filter", "absent:agent"],
    "asr-cuda": ["interpreter", "asr", "ct2:cuda", "cuda_libs", "absent:kokoro"],
}


def _record_checks(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    import assert_runtime as ar

    calls: list[str] = []
    forbidden = {ar.KOKORO_FORBIDDEN: "kokoro", ar.AGENT_FORBIDDEN: "agent"}
    monkeypatch.setattr(ar, "check_interpreter", lambda f: calls.append("interpreter"))
    monkeypatch.setattr(ar, "check_asr", lambda f: calls.append("asr"))
    monkeypatch.setattr(ar, "check_torch", lambda f, v="full": calls.append(f"torch:{v}") or True)
    monkeypatch.setattr(ar, "check_whisper_torch", lambda f: calls.append("whisper_torch"))
    monkeypatch.setattr(ar, "check_xtts", lambda f, v="full": calls.append(f"xtts:{v}"))
    monkeypatch.setattr(ar, "check_stream", lambda f: calls.append("stream"))
    monkeypatch.setattr(ar, "check_kokoro", lambda f, *, require_model: calls.append(f"kokoro:{require_model}"))
    monkeypatch.setattr(ar, "check_ctranslate2_gpu", lambda f, v: calls.append(f"ct2:{v}"))
    monkeypatch.setattr(ar, "check_onnxruntime_variant", lambda f, v: calls.append(f"ort:{v}"))
    monkeypatch.setattr(ar, "check_agent", lambda f: calls.append("agent"))
    monkeypatch.setattr(ar, "check_noise_filter", lambda f: calls.append("noise_filter"))
    monkeypatch.setattr(ar, "check_cuda_libraries", lambda f, libs: calls.append("cuda_libs"))
    monkeypatch.setattr(ar, "check_absent", lambda f, mods: calls.append(f"absent:{forbidden[mods]}"))
    return calls


@pytest.mark.unit
def test_every_variant_has_pinned_checks() -> None:
    assert set(VARIANTS) == set(EXPECTED_CHECKS)


@pytest.mark.unit
@pytest.mark.parametrize("variant", sorted(EXPECTED_CHECKS))
def test_variant_runs_exactly_its_checks(variant: str, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _record_checks(monkeypatch)
    assert main(["--variant", variant]) == 0
    assert calls == EXPECTED_CHECKS[variant]


@pytest.mark.unit
def test_check_cuda_libraries_reports_only_the_missing_one() -> None:
    import ctypes.util

    import assert_runtime

    present = ctypes.util.find_library("c") or "libc.so.6"
    failures: list[str] = []
    assert_runtime.check_cuda_libraries(failures, (present, "libsurely_not_here.so.9"))
    assert len(failures) == 1
    assert failures[0].startswith("libsurely_not_here.so.9 does not resolve")


@pytest.mark.unit
def test_asr_cuda_checks_the_libraries_ctranslate2_loads() -> None:
    from assert_runtime import ASR_CUDA_LIBRARIES

    assert {"libcublas.so.12", "libcudnn.so.9"} <= set(ASR_CUDA_LIBRARIES)
