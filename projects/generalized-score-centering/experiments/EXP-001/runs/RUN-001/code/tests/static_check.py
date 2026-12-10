"""Compile source in memory and verify imports are standard library or local."""
import ast
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
paths = sorted(root.rglob("*.py"))
for path in paths:
    source = path.read_text(encoding="utf-8")
    compile(source, str(path), "exec")
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            modules = [node.module]
        else:
            continue
        for name in modules:
            top = name.split(".")[0]
            if top not in sys.stdlib_module_names and top not in {"implementation", "tests"}:
                raise SystemExit(f"Unexpected import {name} in {path.relative_to(root)}")
    print(f"OK {path.relative_to(root)}")
print(f"{len(paths)} Python sources compiled and imports checked")
