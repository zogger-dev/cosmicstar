"""Architectural boundary, DAG layering, and static symbol checks across the repository.

Run:
    PYTHONPATH=src .venv/bin/python tests/test_architecture_imports.py
"""

from __future__ import annotations

import ast
import builtins
import py_compile
import re
import symtable
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILTIN_NAMES = set(dir(builtins)) | {"__annotations__", "__file__", "__name__"}

# Strict acyclic dependency rules among `cosmicstar.worldmodel.<pkg>` subpackages
ALLOWED_WORLDMODEL_DEPS: dict[str, set[str]] = {
    "core": set(),
    "nn": set(),
    "data": {"core"},
    "l0_physics": {"core", "nn", "data"},
    "l1_tactical": {"core", "nn", "data"},
    "l2_observer": {"core", "nn", "data", "l1_tactical"},
    "inspector": {"core", "nn", "data", "l0_physics", "l1_tactical", "l2_observer"},
}


def test_all_python_compiles_with_zero_undefined_globals() -> None:
    py_files = sorted(
        list((ROOT / "src").rglob("*.py"))
        + list((ROOT / "scripts").rglob("*.py"))
        + list((ROOT / "tests").rglob("*.py"))
    )
    assert py_files, "No Python files discovered"
    for p in py_files:
        py_compile.compile(str(p), doraise=True)
        src = p.read_text()
        st = symtable.symtable(src, str(p), "exec")
        top_defs = {
            s.get_name() for s in st.get_symbols() if s.is_assigned() or s.is_imported()
        }
        missing: set[str] = set()

        def walk(tbl):
            for s in tbl.get_symbols():
                if s.is_global() and not s.is_assigned() and not s.is_imported():
                    nm = s.get_name()
                    if nm not in top_defs and nm not in BUILTIN_NAMES:
                        missing.add(nm)
            for child in tbl.get_children():
                walk(child)

        walk(st)
        assert not missing, f"Undefined globals in {p.relative_to(ROOT)}: {sorted(missing)}"


def test_no_inverted_or_cross_script_imports() -> None:
    script_stems = {p.stem for p in (ROOT / "scripts").rglob("*.py")}
    for p in sorted(
        list((ROOT / "src").rglob("*.py"))
        + list((ROOT / "scripts").rglob("*.py"))
        + list((ROOT / "tests").rglob("*.py"))
    ):
        tree = ast.parse(p.read_text(), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in script_stems and top != "scripts", (
                        f"{p.relative_to(ROOT)} imports script '{alias.name}'"
                    )
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".")[0]
                assert top not in script_stems and top != "scripts", (
                    f"{p.relative_to(ROOT)} imports from script '{node.module}'"
                )


def test_worldmodel_subpackage_dag() -> None:
    wm_root = ROOT / "src" / "cosmicstar" / "worldmodel"
    for pkg, allowed in ALLOWED_WORLDMODEL_DEPS.items():
        pkg_dir = wm_root / pkg
        assert pkg_dir.is_dir(), f"Missing expected subpackage {pkg_dir}"
        for p in sorted(pkg_dir.glob("*.py")):
            tree = ast.parse(p.read_text(), filename=str(p))
            for node in tree.body:
                for sub in ast.walk(node):
                    # Allow lazy CLI builder import inside core/vocab.py:build()
                    if pkg == "core" and p.name == "vocab.py" and isinstance(
                        node, ast.FunctionDef
                    ) and node.name == "build":
                        continue
                    target_pkg = None
                    if isinstance(sub, ast.ImportFrom):
                        if sub.level == 2:
                            if sub.module:
                                target_pkg = sub.module.split(".")[0]
                        elif sub.level == 0 and sub.module and sub.module.startswith(
                            "cosmicstar.worldmodel."
                        ):
                            target_pkg = sub.module.split(".")[2]
                    if target_pkg and target_pkg != pkg and target_pkg in ALLOWED_WORLDMODEL_DEPS:
                        assert target_pkg in allowed, (
                            f"Layer violation: {p.relative_to(ROOT)} imports '{target_pkg}' "
                            f"(allowed for '{pkg}': {sorted(allowed)})"
                        )


def test_inspector_ui_static_assets() -> None:
    ui_dir = ROOT / "src" / "cosmicstar" / "worldmodel" / "inspector" / "ui"
    index_html = (ui_dir / "index.html").read_text()
    for rel in re.findall(r'(?:href|src)="/ui/([^"]+)"', index_html):
        target = ui_dir / rel
        assert target.is_file(), f"Missing static UI file referenced by index.html: {target}"
        assert target.stat().st_size > 0, f"Empty static UI file: {target}"


def test_no_dynamic_attr_antipattern_in_worldmodel() -> None:
    """Enforce explicit class attributes instead of `getattr`/`hasattr`/`setattr` in `worldmodel/`."""
    forbidden = {"getattr", "hasattr", "setattr"}
    for p in sorted((ROOT / "src" / "cosmicstar" / "worldmodel").rglob("*.py")):
        tree = ast.parse(p.read_text(), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in forbidden, (
                    f"{p.relative_to(ROOT)}:L{node.lineno} uses `{node.func.id}(...)`; "
                    "declare explicit attributes or method parameters instead."
                )


def test_no_unused_constants() -> None:
    """Enforce zero transitively unused module-level constants across `src/` and `scripts/`."""
    py_files = sorted(
        p
        for p in (
            list((ROOT / "src").rglob("*.py"))
            + list((ROOT / "scripts").rglob("*.py"))
            + list((ROOT / "tests").rglob("*.py"))
        )
        if p.name != "__init__.py"
    )
    trees = {p: ast.parse(p.read_text(), filename=str(p)) for p in py_files}
    consts: dict[tuple[Path, str], tuple[int, ast.stmt, set[str]]] = {}
    for p, tree in trees.items():
        for node in tree.body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                val = node.value
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                names: list[str] = []
                for t in targets:
                    if isinstance(t, ast.Name):
                        names.append(t.id)
                    elif isinstance(t, ast.Tuple):
                        names.extend(e.id for e in t.elts if isinstance(e, ast.Name))
                rhs = {n.id for n in ast.walk(val) if isinstance(n, ast.Name)} if val else set()
                for nm in names:
                    if nm.isupper() or (nm.startswith("_") and len(nm) > 1 and nm[1:].isupper()):
                        consts[(p, nm)] = (node.lineno, node, rhs)

    live_names: set[str] = set()
    import_aliases: list[tuple[str, str]] = []  # (local_alias, imported_orig)
    for p, tree in trees.items():
        const_nodes = {info[1] for (fp, _), info in consts.items() if fp == p}
        for node in tree.body:
            if node in const_nodes:
                continue
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.asname:
                        import_aliases.append((alias.asname, alias.name))
                continue
            if isinstance(node, ast.Import):
                continue
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                    live_names.add(sub.id)
                elif isinstance(sub, ast.Attribute) and isinstance(sub.ctx, ast.Load):
                    live_names.add(sub.attr)

    changed = True
    while changed:
        changed = False
        for local_alias, orig_name in import_aliases:
            if local_alias in live_names and orig_name not in live_names:
                live_names.add(orig_name)
                changed = True
        for (_, nm), (_, _, rhs) in consts.items():
            if nm in live_names:
                for r in rhs:
                    if r not in live_names:
                        live_names.add(r)
                        changed = True

    dead = [
        f"{p.relative_to(ROOT)}:L{ln} ({nm})"
        for (p, nm), (ln, _, _) in sorted(consts.items())
        if nm not in live_names
    ]
    assert not dead, f"Unused module-level constants detected: {dead}"


if __name__ == "__main__":
    test_all_python_compiles_with_zero_undefined_globals()
    test_no_inverted_or_cross_script_imports()
    test_worldmodel_subpackage_dag()
    test_inspector_ui_static_assets()
    test_no_dynamic_attr_antipattern_in_worldmodel()
    test_no_unused_constants()
    print("All architectural boundary, symtable, unused-constant, and UI asset checks passed!")
