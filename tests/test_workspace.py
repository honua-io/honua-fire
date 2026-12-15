"""Tests for workspace boundary enforcement (rule R12)."""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Any

import pytest

from honua_fire.workspace import LEDGER_NAME, Workspace, open_workspace


def test_open_workspace_accepts_existing_folder_and_resolves_symlink(tmp_path: Path) -> None:
    """R12: open_workspace opens an existing folder and resolves symlinked roots to targets."""
    real_dir = tmp_path / "real_ws"
    real_dir.mkdir()
    ws = open_workspace(real_dir)
    assert isinstance(ws, Workspace)
    assert ws.root == real_dir.resolve()
    assert ws.ledger_path == real_dir.resolve() / LEDGER_NAME
    assert ws.ledger_path.name == "ledger.jsonl"

    link_dir = tmp_path / "link_ws"
    link_dir.symlink_to(real_dir, target_is_directory=True)
    ws_from_link = open_workspace(link_dir)
    assert ws_from_link.root == real_dir.resolve()
    assert ws_from_link.ledger_path == real_dir.resolve() / "ledger.jsonl"


def test_open_workspace_refuses_missing_file_and_non_path(tmp_path: Path) -> None:
    """R12: open_workspace refuses missing folders, files, broken links, and non-Path inputs."""
    missing = tmp_path / "does_not_exist"
    with pytest.raises(ValueError):
        open_workspace(missing)
    assert not missing.exists()

    regular_file = tmp_path / "plain.txt"
    regular_file.write_text("hi", encoding="utf-8")
    with pytest.raises(ValueError):
        open_workspace(regular_file)

    broken_link = tmp_path / "broken_link"
    broken_link.symlink_to(tmp_path / "missing_target")
    with pytest.raises(ValueError):
        open_workspace(broken_link)

    real_dir = tmp_path / "real"
    real_dir.mkdir()
    bad_inputs: tuple[Any, ...] = (str(real_dir), None, 42, PurePosixPath(str(real_dir)))
    for bad in bad_inputs:
        with pytest.raises(ValueError):
            open_workspace(bad)


def test_resolve_accepts_plain_nested_path_and_internal_symlink_without_creating(
    tmp_path: Path,
) -> None:
    """R12: resolve accepts relative names, nested paths, Path objects, and internal links."""
    ws = open_workspace(tmp_path)

    plain = ws.resolve("report.json")
    assert plain == ws.root / "report.json"
    assert not plain.exists()

    dotdot_in_name = ws.resolve("sub/..hidden")
    assert dotdot_in_name == ws.root / "sub" / "..hidden"
    assert not dotdot_in_name.exists()

    nested = ws.resolve("sub/deep/artifact.json")
    assert nested == ws.root / "sub" / "deep" / "artifact.json"
    assert not nested.exists()
    assert not (ws.root / "sub").exists()

    from_path = ws.resolve(Path("nested/file.txt"))
    assert from_path == ws.root / "nested" / "file.txt"
    assert not from_path.exists()

    inner_dir = ws.root / "inner"
    inner_dir.mkdir()
    inner_link = ws.root / "alias_inner"
    inner_link.symlink_to(inner_dir, target_is_directory=True)
    assert ws.resolve("alias_inner") == inner_dir.resolve()
    assert ws.resolve("alias_inner/new.txt") == inner_dir.resolve() / "new.txt"
    assert not (inner_dir / "new.txt").exists()


@pytest.mark.parametrize(
    "bad_relative",
    [
        "/etc/passwd",
        Path("/etc/passwd"),
        "/",
        "..",
        "../escape.txt",
        "sub/../escape.txt",
        "sub/..",
        Path("../start"),
        Path("a/../b"),
        Path("a/.."),
        "~",
        "~/secret.txt",
        "~root/secret.txt",
        Path("~/secret.txt"),
        ".",
        "./.",
        Path("."),
        Path(""),
        "",
        "   ",
        "\t\n",
        Path("   "),
        "a\\b",
        "\\leading",
        Path("a\\b"),
        "bad\x00name",
        Path("bad\x00name"),
        123,
        None,
        b"file.txt",
        ["file.txt"],
    ],
)
def test_resolve_refuses_invalid_or_escaping_inputs(tmp_path: Path, bad_relative: Any) -> None:
    """R12: resolve refuses absolute, traversal, tilde, root, blank, slash, NUL, and bad types."""
    ws = open_workspace(tmp_path)
    with pytest.raises(ValueError):
        ws.resolve(bad_relative)


def test_resolve_refuses_symlinks_leaving_root_or_naming_root_or_looping(tmp_path: Path) -> None:
    """R12: resolve refuses symlinks escaping root, naming root itself, or forming loops."""
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_file = outside / "secret.txt"
    outside_file.write_text("secret", encoding="utf-8")

    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    ws = open_workspace(ws_dir)

    sibling_prefix = tmp_path / "ws_extra"
    sibling_prefix.mkdir()
    prefix_link = ws.root / "prefix_escape"
    prefix_link.symlink_to(sibling_prefix, target_is_directory=True)
    with pytest.raises(ValueError):
        ws.resolve("prefix_escape/file.txt")

    escape_dir_link = ws.root / "escape_dir"
    escape_dir_link.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError):
        ws.resolve("escape_dir")
    with pytest.raises(ValueError):
        ws.resolve("escape_dir/secret.txt")
    with pytest.raises(ValueError):
        ws.resolve("escape_dir/new_file.txt")

    escape_file_link = ws.root / "escape_file"
    escape_file_link.symlink_to(outside_file)
    with pytest.raises(ValueError):
        ws.resolve("escape_file")

    broken_outside_link = ws.root / "broken_outside"
    broken_outside_link.symlink_to(outside / "nonexistent")
    with pytest.raises(ValueError):
        ws.resolve("broken_outside")

    root_link = ws.root / "self_root"
    root_link.symlink_to(ws.root, target_is_directory=True)
    with pytest.raises(ValueError):
        ws.resolve("self_root")

    loop_a = ws.root / "loop_a"
    loop_b = ws.root / "loop_b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    with pytest.raises(ValueError):
        ws.resolve("loop_a")
