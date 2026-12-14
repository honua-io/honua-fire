"""Minimal M0 CLI entrypoint wiring `honua-fire inventory` (expanded in M2)."""

from __future__ import annotations

import json
from pathlib import Path

import click

from honua_fire.inventory import build_california_inventory, resolve_archive_root, write_inventory


@click.group(name="honua-fire")
@click.version_option(package_name="honua-fire")
def main() -> None:
    """Honua Fire: auditable wildfire modeling evaluation CLI."""


@main.command("inventory")
@click.option(
    "--root",
    "root_dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Path to the local research_v2 archive root (defaults to $FIRE_ARCHIVE).",
)
@click.option(
    "--suite",
    type=click.Choice(["california"], case_sensitive=False),
    default="california",
    show_default=True,
    help="Study suite to inventory offline.",
)
@click.option(
    "--out",
    "out_path",
    type=click.Path(dir_okay=False, path_type=Path),
    default=Path("runs/inventory.json"),
    show_default=True,
    help="Output JSON manifest path.",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Emit compact summary JSON to stdout.",
)
def inventory_cmd(root_dir: Path | None, suite: str, out_path: Path, as_json: bool) -> None:
    """Scan local archive offline, compute digests/ceilings/gaps, and write inventory JSON."""
    resolved_root = resolve_archive_root(root_dir)
    manifest = build_california_inventory(resolved_root, suite=suite.lower())
    written = write_inventory(manifest, out_path)
    summary = {
        "status": "ok",
        "suite": manifest["suite"],
        "out": str(written),
        "study_count": len(manifest["studies"]),
        "total_files_scanned": manifest["summary"]["total_files_scanned"],
        "total_missing_inputs": manifest["summary"]["total_missing_inputs"],
        "evidence_ceilings": manifest["summary"]["evidence_ceilings"],
    }
    if as_json:
        click.echo(json.dumps(summary, sort_keys=True))
    else:
        click.echo(
            f"Wrote {written} ({summary['study_count']} studies, "
            f"{summary['total_files_scanned']} files, "
            f"{summary['total_missing_inputs']} missing inputs)"
        )


if __name__ == "__main__":
    main()
