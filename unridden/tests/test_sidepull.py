"""The new package and the original imports share the same public contract."""

from importlib.metadata import distribution
from pathlib import Path

import sidepull
from unridden.api import app, schema
from unridden.api.compiler import PROMPT_VERSION
from unridden.api.native.bundle import asset_name
from unridden.api.native.fetch import release_tag
from unridden.api.snapshots.schema import CONTEXT_PROMPT_VERSION, SNAPSHOT_PROTOCOL
from unridden.harness.app import create_app as create_gateway


def test_sidepull_exports_the_existing_api() -> None:
    assert sidepull.ApiConfig is app.ApiConfig
    assert sidepull.create_app is app.create_app
    assert sidepull.DecisionRequest is schema.DecisionRequest
    assert sidepull.DecisionResponse is schema.DecisionResponse
    assert sidepull.create_app().title == "Sidepull Decision API"
    assert create_gateway().title == "Sidepull Context Harness"
    example = Path(schema.__file__).parent.parent / "examples" / "hello.json"
    request = sidepull.DecisionRequest.model_validate_json(example.read_bytes())
    assert request.model == sidepull.MODEL_ID == "local-gemma-unridden-v1"


def test_renaming_does_not_invalidate_existing_artifacts() -> None:
    assert sidepull.MUSE_GLIMMER_MODEL_ID == "local-muse-glimmer-unridden-v1"
    assert sidepull.QWEN4_MODEL_ID == "local-qwen4-unridden-v1"
    assert PROMPT_VERSION == "unridden-gemma-choice-v1"
    assert CONTEXT_PROMPT_VERSION == "unridden-gemma-context-v1"
    assert SNAPSHOT_PROTOCOL == "unridden-snapshot-v1"
    assert asset_name("0.6.1", "cpu") == "unridden-worker-0.6.1-linux-x64-cpu.tar.gz"


def test_sidepull_installs_both_cli_names() -> None:
    package = distribution("sidepull")
    scripts = {
        ep.name: ep for ep in package.entry_points if ep.group == "console_scripts"
    }
    for tool in ("api", "semif"):
        assert scripts[f"sidepull-{tool}"].load() is scripts[f"unridden-{tool}"].load()
    assert callable(scripts["sidepull-gateway"].load())
    assert release_tag(None) == f"v{package.version}"
