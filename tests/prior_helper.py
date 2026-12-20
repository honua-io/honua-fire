"""Shared prior-work and policy helpers for tests using tests/standard/register_example."""

from __future__ import annotations

from pathlib import Path

from honua_fire.policy import Policy, default_policy
from honua_fire.priorwork import PriorPart, PriorWork, SearchRecord

REGISTER_EXAMPLE = (Path(__file__).resolve().parent / "standard" / "register_example").resolve()
REGISTER_EXAMPLE_DIGEST = "19be52e978b37c165d7df8664020ddf31687dcd3568a4fc4fffed3b4157f574f"
REGISTER_EXAMPLE_VERSION = 2
EXAMPLE_CLAIM = "fuel-moisture/model-bias/afternoon-wet-bias-example-1977"
EXAMPLE_GAP = "fuel-moisture/gaps/example-2017-not-opened"
EXAMPLE_SOURCE_1977 = "sources/example-1977"
EXAMPLE_SOURCE_2017 = "sources/example-2017"


def example_prior_work() -> PriorWork:
    """Return a valid PriorWork pointing at tests/standard/register_example."""
    return PriorWork(
        register_digest=REGISTER_EXAMPLE_DIGEST,
        register_version=REGISTER_EXAMPLE_VERSION,
        parts=(
            PriorPart(
                part="Candidate improvement over baseline on held-out clusters",
                verdict="not_found",
                entries=(EXAMPLE_CLAIM,),
                note="Nearest published claim in example register.",
            ),
        ),
        search=SearchRecord(
            searched_at="2026-12-18",
            queries=("ten-hour fuel moisture", "afternoon bias"),
            searched_by="test-helper",
        ),
    )


def example_prior_work_dict() -> dict[str, object]:
    """Return example_prior_work() serialized as a plain JSON-compatible mapping."""
    return example_prior_work().model_dump(mode="json")


def example_policy() -> Policy:
    """Return default_policy() with register_dir set to the absolute path of register_example."""
    return default_policy().model_copy(update={"register_dir": str(REGISTER_EXAMPLE)})


def write_example_policy(path: Path) -> Path:
    """Write example_policy() as JSON to path and return path."""
    import json

    path.write_text(json.dumps(example_policy().model_dump(mode="json")), encoding="utf-8")
    return path
