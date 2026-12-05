import subprocess
import sys
from pathlib import Path

import pytest
from ds4py.abi.manifest import Manifest, manifest_path

from satyrn_agent.bindings import BINDINGS
from tests.conftest import LiveSettings

pytestmark = [pytest.mark.build, pytest.mark.live]


def run(*args: str) -> None:
    subprocess.run(args, check=True)


def test_build_check_manifest_and_load_workflow(live_settings: LiveSettings, tmp_path: Path) -> None:
    if live_settings.source is None:
        pytest.skip("SATYRN_TEST_DS4_SRC is required for the ABI build workflow")
    out = tmp_path / "abi"

    run(
        sys.executable,
        "-m",
        "ds4py",
        "build",
        "--src",
        str(live_settings.source),
        "--backend",
        "metal",
        "--out",
        str(out),
    )
    libraries = list(out.glob("libds4.*"))
    assert len(libraries) == 1
    library = libraries[0]
    run(sys.executable, "-m", "ds4py", "check", "--lib", str(library))

    manifest = Manifest.read(manifest_path(library))
    satyrn_names = {binding.name for binding in BINDINGS}
    assert len(satyrn_names) == len(BINDINGS), "every Satyrn binding needs a unique name"
    assert {name for name, record in manifest.bindings.items() if record.source == "satyrn"} == satyrn_names
    for binding in BINDINGS:
        record = manifest.bindings[binding.name]
        assert record.source == "satyrn"
        assert record.ok, f"{binding.name}: {record.message}"
        assert not record.required
    payload_probe = manifest.bindings["ds4_session_supports_payload"]
    assert payload_probe.source == "core"
    assert payload_probe.ok, payload_probe.message
    assert not payload_probe.required

    run(
        sys.executable,
        "-m",
        "tests.e2e.live._roundtrip",
        "--lib",
        str(library),
        "--model",
        str(live_settings.model),
        "--drafter",
        str(live_settings.drafter),
    )
