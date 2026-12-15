"""Standard test, owned by the outside checker. Commit unchanged.

Each module exposes exactly the public names listed for it in scope.toml (described in
docs/API.md): no more, no fewer, and everything else starts with an underscore.
"""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCOPE = tomllib.loads((Path(__file__).parent / "scope.toml").read_text(encoding="utf-8"))
ROOT = REPO / SCOPE["package_root"]
API: dict[str, list[str]] = SCOPE["api"]


def _tree(module: str) -> ast.Module:
    tree: ast.Module = ast.parse((ROOT / module).read_text(encoding="utf-8"))
    return tree


def _defined(tree: ast.Module) -> set[str]:
    """Names defined at module level by def, class or assignment (imports are not counted)."""
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


def _declared(tree: ast.Module) -> list[str] | None:
    """The literal value of __all__, or None when it is missing or not a plain list of text."""
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
        ):
            try:
                value = ast.literal_eval(node.value)
            except ValueError:
                return None
            if isinstance(value, list | tuple) and all(isinstance(v, str) for v in value):
                return list(value)
    return None


def test_every_active_module_has_an_interface() -> None:
    missing = [m for m in SCOPE["active"]["modules"] if not m.endswith("/") and m not in API]
    assert not missing, f"active modules with no entry under [api]: {missing}"


def test_modules_exist() -> None:
    absent = [module for module in API if not (ROOT / module).is_file()]
    assert not absent, f"modules listed under [api] but not found: {absent}"


def test_all_lists_exactly_the_interface() -> None:
    problems = []
    for module, names in API.items():
        declared = _declared(_tree(module))
        if declared is None:
            problems.append(f"{module}: __all__ must be a plain list of names")
        elif sorted(declared) != sorted(names):
            extra = sorted(set(declared) - set(names))
            lacking = sorted(set(names) - set(declared))
            problems.append(f"{module}: __all__ has extra {extra} and lacks {lacking}")
    assert not problems, "\n".join(problems)


def test_interface_names_are_defined_and_nothing_else_is_public() -> None:
    problems = []
    for module, names in API.items():
        defined = _defined(_tree(module))
        undefined = sorted(set(names) - defined)
        unlisted = sorted(n for n in defined - set(names) if not n.startswith("_"))
        if undefined:
            problems.append(f"{module}: listed but not defined here: {undefined}")
        if unlisted:
            problems.append(f"{module}: public names outside the interface: {unlisted}")
    assert not problems, "\n".join(problems)
