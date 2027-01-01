"""Resolve AST import records into static file dependency datasets.

The resolver operates on CSV-shaped data frames and never imports or executes
the analysed repository.  Resolution is intentionally conservative: an import
is an internal edge only when a unique Python file can be identified in the
same repository and commit snapshot.

Static-analysis limitations: this module cannot observe runtime ``sys.path``
changes, dynamic imports, import hooks, conditional platform imports, or names
re-exported through arbitrary module code.  ``from module import name`` is
treated as a submodule when that submodule exists, otherwise as a symbol from
the module file.  Wildcard imports are recorded but never expanded.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


DEPENDENCY_COLUMNS = [
    "repository", "commit_hash", "source_file", "target_file",
    "imported_module", "import_type", "resolution_method",
]
RESOLUTION_COLUMNS = [
    "repository", "file_path", "commit_hash", "module", "imported_name",
    "alias", "level", "is_relative", "statement", "classification",
    "resolution_status", "resolution_method", "target_file",
    "candidate_files",
]
FEATURE_COLUMNS = [
    "repository", "commit_hash", "file_path", "direct_dependency_count",
    "direct_dependent_count", "internal_import_count",
    "standard_library_import_count", "third_party_import_count",
    "unresolved_import_count",
]


def _text(value: object) -> str:
    """Convert CSV values to text while treating pandas missing values as empty."""

    if value is None or (isinstance(value, float) and pd.isna(value)) or pd.isna(value):
        return ""
    return str(value).strip()


def _snapshot(row: pd.Series) -> tuple[str, str]:
    return _text(row.get("repository")), _text(row.get("commit_hash"))


def _normal_path(value: object) -> str:
    return _text(value).replace("\\", "/").lstrip("./")


def _stdlib_roots() -> set[str]:
    names = getattr(sys, "stdlib_module_names", set())
    return {name.split(".", 1)[0] for name in names}


def _installed_roots() -> set[str]:
    """Return distribution import roots without importing any analysed code."""

    roots: set[str] = set()
    try:
        mapping = importlib.metadata.packages_distributions()
        roots.update(name.split(".", 1)[0] for name in mapping)
    except (ImportError, OSError):
        pass
    roots.update({"numpy", "pandas", "pytest", "requests", "werkzeug", "jinja2", "click", "itsdangerous", "markupsafe", "packaging", "docutils", "celery"})
    return roots


@dataclass(frozen=True)
class ImportResult:
    """Resolution outcome for one original imports.csv row."""

    classification: str
    status: str
    method: str
    target: str = ""
    candidates: tuple[str, ...] = ()


class ModuleIndex:
    """Map Python module names to repository-relative files for one snapshot."""

    def __init__(self, files: Iterable[str]):
        self.by_module: dict[str, set[str]] = defaultdict(set)
        self.by_file: dict[str, tuple[str, ...]] = {}
        normalized_files = sorted({_normal_path(path) for path in files if _normal_path(path)})
        package_dirs = {
            str(Path(path).parent).replace("\\", "/")
            for path in normalized_files
            if Path(path).name == "__init__.py"
        }
        for raw_file in normalized_files:
            aliases = self._module_names(raw_file, package_dirs)
            self.by_file[raw_file] = tuple(aliases)
            for module in aliases:
                self.by_module[module].add(raw_file)

    @staticmethod
    def _module_names(file_path: str, package_dirs: set[str]) -> list[str]:
        path = Path(file_path)
        if path.suffix.lower() != ".py":
            return []
        parts = list(path.with_suffix("").parts)
        if parts and parts[-1] == "__init__":
            parts = parts[:-1]
        aliases: list[str] = []
        if parts:
            if "src" in parts:
                aliases.append(".".join(parts[parts.index("src") + 1:]))
            aliases.append(".".join(parts))
        parent = str(path.parent).replace("\\", "/")
        for package_dir in sorted(package_dirs, key=len, reverse=True):
            if parent == package_dir or parent.startswith(package_dir + "/"):
                package_parts = list(Path(package_dir).parts)
                package_name = package_parts[-1]
                relative = list(path.parent.relative_to(Path(package_dir)).parts)
                if path.name != "__init__.py":
                    relative.append(path.stem)
                aliases.append(".".join([package_name, *relative]))
        return list(dict.fromkeys(alias for alias in aliases if alias))

    def candidates(self, module: str) -> tuple[str, ...]:
        return tuple(sorted(self.by_module.get(module, set())))

    def source_module(self, file_path: str) -> str:
        aliases = self.by_file.get(_normal_path(file_path), ())
        return aliases[0] if aliases else ""

    def source_package(self, file_path: str) -> str:
        """Return the package containing a module, including for __init__.py."""

        normalized = _normal_path(file_path)
        module = self.source_module(normalized)
        if normalized.endswith("/__init__.py"):
            return module
        return module.rsplit(".", 1)[0] if "." in module else ""

    def has_internal_prefix(self, module: str) -> bool:
        root = module.split(".", 1)[0]
        return any(name == root or name.startswith(root + ".") for name in self.by_module)


class DependencyResolver:
    """Resolve imports and produce dependencies, resolution, and feature tables."""

    def __init__(self, ast_features: pd.DataFrame, imports: pd.DataFrame):
        self.ast_features = ast_features.copy()
        self.imports = imports.copy()
        files_by_snapshot: dict[tuple[str, str], set[str]] = defaultdict(set)
        for _, row in self.ast_features.iterrows():
            files_by_snapshot[_snapshot(row)].add(_normal_path(row.get("file_path")))
        self.indexes = {key: ModuleIndex(files) for key, files in files_by_snapshot.items()}
        self.stdlib = _stdlib_roots()
        self.third_party = _installed_roots() - self.stdlib

    def _relative_module(self, source: str, raw_module: str, level: int, snapshot: tuple[str, str]) -> str:
        index = self.indexes.get(snapshot)
        if index is None:
            return ""
        source_module = index.source_module(source)
        package = index.source_package(source)
        package = package.split(".") if package else []
        if level:
            base_length = len(package) - (level - 1)
            if base_length < 0:
                return ""
            base = package[:base_length]
            suffix = raw_module.lstrip(".")
            return ".".join([*base, *([suffix] if suffix else [])]).strip(".")
        return raw_module

    def _classify_external(self, module: str, index: ModuleIndex) -> str:
        root = module.split(".", 1)[0]
        if root in self.stdlib:
            return "standard_library"
        if root in self.third_party:
            return "third_party"
        if index.has_internal_prefix(module):
            return "unresolved"
        return "unresolved"

    def _resolve_row(self, row: pd.Series) -> ImportResult:
        snapshot = _snapshot(row)
        index = self.indexes.get(snapshot, ModuleIndex(()))
        source = _normal_path(row.get("file_path"))
        raw_module = _text(row.get("module"))
        imported_name = _text(row.get("imported_name"))
        try:
            level = int(float(_text(row.get("level")) or 0))
        except ValueError:
            level = 0
        module = self._relative_module(source, raw_module, level, snapshot) if level else raw_module
        is_from = bool(imported_name)
        wildcard = imported_name == "*"

        candidates: tuple[str, ...] = ()
        method = ""
        if is_from and not wildcard:
            candidates = index.candidates(f"{module}.{imported_name}" if module else imported_name)
            method = "from_import_submodule"
            if not candidates:
                candidates = index.candidates(module)
                method = "from_import_symbol"
        elif wildcard or not is_from:
            candidates = index.candidates(module)
            method = "wildcard_module" if wildcard else ("relative_import" if level else "absolute_import")

        unique = tuple(sorted(set(candidates)))
        if len(unique) == 1:
            return ImportResult("internal", "resolved", method, unique[0], unique)
        if len(unique) > 1:
            return ImportResult("ambiguous", "ambiguous", "multiple_module_mappings", "", unique)

        if wildcard:
            return ImportResult("unresolved", "unresolved", "wildcard_not_resolved")
        classification = self._classify_external(module or raw_module.lstrip("."), index)
        if classification in {"standard_library", "third_party"}:
            return ImportResult(classification, "external", "external_module")
        return ImportResult("unresolved", "unresolved", "module_not_found")

    def resolve(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Return dependencies, one result per import row, and file metrics."""

        resolutions: list[dict] = []
        edges: dict[tuple[str, str, str, str], dict] = {}
        for _, row in self.imports.iterrows():
            result = self._resolve_row(row)
            repository, commit = _snapshot(row)
            source = _normal_path(row.get("file_path"))
            resolution = {
                "repository": repository, "file_path": source, "commit_hash": commit,
                "module": _text(row.get("module")), "imported_name": _text(row.get("imported_name")),
                "alias": _text(row.get("alias")), "level": _text(row.get("level")),
                "is_relative": _text(row.get("is_relative")), "statement": _text(row.get("statement")),
                "classification": result.classification, "resolution_status": result.status,
                "resolution_method": result.method, "target_file": result.target,
                "candidate_files": json.dumps(result.candidates, ensure_ascii=False),
            }
            resolutions.append(resolution)
            if result.status == "resolved" and result.target and source != result.target:
                key = (repository, commit, source, result.target)
                edges.setdefault(key, {
                    "repository": repository, "commit_hash": commit, "source_file": source,
                    "target_file": result.target, "imported_module": _text(row.get("module")),
                    "import_type": "from_import" if _text(row.get("imported_name")) else "import",
                    "resolution_method": result.method,
                })
        resolution_frame = pd.DataFrame(resolutions, columns=RESOLUTION_COLUMNS)
        dependency_frame = pd.DataFrame(sorted(edges.values(), key=lambda x: tuple(x[c] for c in DEPENDENCY_COLUMNS)), columns=DEPENDENCY_COLUMNS)
        features = self._features(dependency_frame, resolution_frame)
        return dependency_frame, resolution_frame, features

    def _features(self, dependencies: pd.DataFrame, resolutions: pd.DataFrame) -> pd.DataFrame:
        rows: list[dict] = []
        files = self.ast_features[[c for c in ["repository", "commit_hash", "file_path"] if c in self.ast_features.columns]].copy()
        if files.empty:
            files = pd.DataFrame(columns=["repository", "commit_hash", "file_path"])
        files["file_path"] = files.get("file_path", pd.Series(dtype=str)).map(_normal_path)
        files = files.drop_duplicates().sort_values(["repository", "commit_hash", "file_path"], kind="stable") if not files.empty else files
        for _, file in files.iterrows():
            repo, commit, source = _text(file.get("repository")), _text(file.get("commit_hash")), _normal_path(file.get("file_path"))
            source_res = resolutions[(resolutions.repository == repo) & (resolutions.commit_hash == commit) & (resolutions.file_path == source)]
            outgoing = dependencies[(dependencies.repository == repo) & (dependencies.commit_hash == commit) & (dependencies.source_file == source)]
            incoming = dependencies[(dependencies.repository == repo) & (dependencies.commit_hash == commit) & (dependencies.target_file == source)]
            rows.append({"repository": repo, "commit_hash": commit, "file_path": source,
                "direct_dependency_count": len(outgoing), "direct_dependent_count": len(incoming),
                "internal_import_count": int((source_res.classification == "internal").sum()),
                "standard_library_import_count": int((source_res.classification == "standard_library").sum()),
                "third_party_import_count": int((source_res.classification == "third_party").sum()),
                "unresolved_import_count": int(source_res.classification.isin(["unresolved", "ambiguous"]).sum())})
        return pd.DataFrame(rows, columns=FEATURE_COLUMNS)


def resolve_dependency_datasets(ast_features: pd.DataFrame, imports: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Convenience API for resolving two existing AST output tables."""

    return DependencyResolver(ast_features, imports).resolve()


def run_from_csv(input_directory: str | Path, output_directory: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read AST CSVs and write the three dependency CSV outputs."""

    input_directory = Path(input_directory)
    output_directory = Path(output_directory)
    ast_path, imports_path = input_directory / "ast_features.csv", input_directory / "imports.csv"
    ast = pd.read_csv(ast_path, keep_default_na=False) if ast_path.exists() else pd.DataFrame(columns=["repository", "file_path", "commit_hash"])
    imports = pd.read_csv(imports_path, keep_default_na=False) if imports_path.exists() else pd.DataFrame(columns=RESOLUTION_COLUMNS)
    dependencies, resolutions, features = resolve_dependency_datasets(ast, imports)
    output_directory.mkdir(parents=True, exist_ok=True)
    dependencies.to_csv(output_directory / "dependencies.csv", index=False, encoding="utf-8-sig")
    resolutions.to_csv(output_directory / "import_resolution.csv", index=False, encoding="utf-8-sig")
    features.to_csv(output_directory / "dependency_features.csv", index=False, encoding="utf-8-sig")
    return dependencies, resolutions, features


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Resolve static Python imports into file dependencies.")
    parser.add_argument("--input", default=project_root / "data")
    parser.add_argument("--output", default=project_root / "data")
    args = parser.parse_args()
    dependencies, resolutions, features = run_from_csv(args.input, args.output)
    internal = int((resolutions.classification == "internal").sum())
    resolved = int((resolutions.resolution_status == "resolved").sum())
    print(f"Python files analysed: {len(features)}")
    print(f"Imports processed: {len(resolutions)}")
    print(f"Internal imports: {internal}")
    print(f"Standard library imports: {(resolutions.classification == 'standard_library').sum()}")
    print(f"Third-party imports: {(resolutions.classification == 'third_party').sum()}")
    print(f"Unresolved imports: {(resolutions.classification == 'unresolved').sum()}")
    print(f"Ambiguous imports: {(resolutions.classification == 'ambiguous').sum()}")
    print(f"Unique dependency edges: {len(dependencies)}")
    print(f"Resolved import rate: {resolved / len(resolutions):.4%}" if len(resolutions) else "Resolved import rate: 0.0000%")


if __name__ == "__main__":
    main()
