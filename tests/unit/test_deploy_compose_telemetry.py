"""No deployed service sends its model runtime's telemetry anywhere.

Official onnxruntime builds report to their vendor by default, in every process
that loads them (speech recognition, synthesis, voice detection). The variable
must be in the container's environment, before the library initialises.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

DEPLOY = Path(__file__).resolve().parents[2] / "compose" / "deploy"

pytestmark = [pytest.mark.unit]


@pytest.mark.parametrize("path", sorted(DEPLOY.glob("*.yml")), ids=lambda p: p.name)
def test_every_service_switches_runtime_telemetry_off(path: Path) -> None:
    services = yaml.safe_load(path.read_text(encoding="utf-8"))["services"]
    assert services
    for service in services.values():
        assert service["environment"]["ORT_DISABLE_TELEMETRY"] == "1"
