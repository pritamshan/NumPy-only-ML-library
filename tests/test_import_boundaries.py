"""Enforce the runtime package's NumPy-and-standard-library boundary."""

import ast
from pathlib import Path

FORBIDDEN_IMPORTS = {"scipy", "sklearn", "tensorflow", "torch"}


def test_source_contains_no_forbidden_ml_imports() -> None:
    """Reject forbidden ML libraries anywhere beneath src/bareml."""
    source_root = Path(__file__).parents[1] / "src" / "bareml"
    violations: list[str] = []
    for path in source_root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            forbidden = {
                name.split(".", maxsplit=1)[0] for name in names
            } & FORBIDDEN_IMPORTS
            if forbidden:
                violations.append(f"{path.name}:{node.lineno}: {sorted(forbidden)}")
    assert not violations, "\n".join(violations)
