import pandas as pd

from backend.analysis.dependency_resolver import resolve_dependency_datasets


SNAPSHOT = {"repository": "repo", "commit_hash": "c1"}


def make_tables():
    files = [
        "src/app.py", "src/pkg/__init__.py", "src/pkg/mod.py",
        "src/pkg/sub/__init__.py", "src/pkg/sub/deep.py", "src/empty.py",
    ]
    ast = pd.DataFrame([{**SNAPSHOT, "file_path": path} for path in files])
    records = []

    def add(file_path, module, imported_name="", level=0, alias="", statement=""):
        records.append({**SNAPSHOT, "file_path": file_path, "module": module,
                        "imported_name": imported_name, "alias": alias,
                        "level": level, "is_relative": level > 0,
                        "statement": statement or f"import {module}"})

    add("src/app.py", "pkg.mod", alias="m")
    add("src/app.py", "pkg", "mod")
    add("src/app.py", "pkg", "thing")
    add("src/app.py", "os")
    add("src/app.py", "requests")
    add("src/app.py", "missing_package")
    add("src/app.py", "pkg.mod", alias="duplicate")
    add("src/pkg/mod.py", ".", "sub", level=1)
    add("src/pkg/mod.py", ".", "thing", level=1)
    add("src/pkg/sub/deep.py", "..", "mod", level=2)
    add("src/pkg/sub/deep.py", "pkg.mod", "*", statement="from pkg.mod import *")
    return ast, pd.DataFrame(records)


def test_absolute_relative_alias_and_symbol_resolution():
    ast, imports = make_tables()
    dependencies, resolutions, features = resolve_dependency_datasets(ast, imports)
    app_edges = dependencies[dependencies.source_file == "src/app.py"]
    assert set(app_edges.target_file) == {"src/pkg/__init__.py", "src/pkg/mod.py"}
    assert len(app_edges) == 2  # repeated pkg.mod imports become one edge
    assert resolutions.loc[0, "target_file"] == "src/pkg/mod.py"
    assert resolutions.loc[0, "alias"] == "m"
    assert resolutions.loc[2, "resolution_status"] == "resolved"  # symbol from __init__


def test_relative_imports_support_multiple_levels_and_init_files():
    ast, imports = make_tables()
    _, resolutions, _ = resolve_dependency_datasets(ast, imports)
    deep = resolutions[resolutions.file_path == "src/pkg/sub/deep.py"]
    assert deep.iloc[0].target_file == "src/pkg/mod.py"
    assert deep.iloc[1].target_file == "src/pkg/mod.py"
    assert deep.iloc[1].resolution_method == "wildcard_module"


def test_classification_preserves_external_and_unresolved_imports():
    ast, imports = make_tables()
    _, resolutions, _ = resolve_dependency_datasets(ast, imports)
    by_module = resolutions[resolutions.file_path == "src/app.py"].set_index("module")
    assert by_module.loc["os", "classification"] == "standard_library"
    assert by_module.loc["requests", "classification"] == "third_party"
    assert by_module.loc["missing_package", "classification"] == "unresolved"
    assert len(resolutions) == len(imports)


def test_features_include_zero_import_files_and_correct_direction_counts():
    ast, imports = make_tables()
    dependencies, _, features = resolve_dependency_datasets(ast, imports)
    empty = features[features.file_path == "src/empty.py"].iloc[0]
    assert empty.direct_dependency_count == 0
    assert empty.direct_dependent_count == 0
    assert features.direct_dependency_count.sum() == len(dependencies)
    assert features.direct_dependent_count.sum() == len(dependencies)
    assert dependencies.iloc[0].source_file != dependencies.iloc[0].target_file


def test_snapshot_isolation_and_ambiguous_mapping():
    ast, imports = make_tables()
    ast = pd.concat([ast, pd.DataFrame([{**SNAPSHOT, "file_path": "pkg/mod.py"},
                                        {**SNAPSHOT, "commit_hash": "c2", "file_path": "pkg/mod.py"},
                                        {"repository": "other", "commit_hash": "c1", "file_path": "pkg/mod.py"}])], ignore_index=True)
    imports = pd.concat([imports, pd.DataFrame([{
        **SNAPSHOT, "file_path": "src/app.py", "module": "pkg.mod", "imported_name": "",
        "alias": "", "level": 0, "is_relative": False, "statement": "import pkg.mod",
    }, {
        "repository": "other", "commit_hash": "c1", "file_path": "pkg/mod.py",
        "module": "pkg.mod", "imported_name": "", "alias": "", "level": 0,
        "is_relative": False, "statement": "import pkg.mod",
    }])], ignore_index=True)
    _, resolutions, _ = resolve_dependency_datasets(ast, imports)
    assert resolutions.iloc[-2].resolution_status == "ambiguous"
    assert resolutions.iloc[-1].resolution_status == "resolved" or resolutions.iloc[-1].resolution_status == "unresolved"


def test_empty_tables_have_stable_schemas():
    ast = pd.DataFrame(columns=["repository", "file_path", "commit_hash"])
    imports = pd.DataFrame(columns=["module", "imported_name", "alias", "level", "is_relative", "statement", "repository", "file_path", "commit_hash"])
    dependencies, resolutions, features = resolve_dependency_datasets(ast, imports)
    assert list(dependencies.columns) == ["repository", "commit_hash", "source_file", "target_file", "imported_module", "import_type", "resolution_method"]
    assert list(resolutions.columns)[-2:] == ["target_file", "candidate_files"]
    assert list(features.columns)[-1] == "unresolved_import_count"
