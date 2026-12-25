import json

import pandas as pd
import pytest
from git import Repo

from backend.analysis.ast_parser import (
    analyze_file,
    analyze_repository,
    discover_python_files,
    get_repository_commit_hash,
    save_analysis_outputs,
)


SOURCE = '''
"""Module documentation."""
import os as operating_system
from .utils import helper as renamed_helper

@decorator
class Example:
    """Example class."""
    def method(self, value, *args, **kwargs):
        """A method."""
        return renamed_helper(value)

async def fetch(value):
    return await helper(value)

def outer(value):
    def inner():
        return value
    return inner()
'''


@pytest.fixture
def synthetic_repository(tmp_path):
    repository = tmp_path / "synthetic-repository"
    (repository / "src").mkdir(parents=True)
    (repository / "src" / "module.py").write_text(SOURCE, encoding="utf-8")
    (repository / "src" / "empty.py").write_text("", encoding="utf-8")
    (repository / "src" / "broken.py").write_text("def broken(:\n", encoding="utf-8")
    (repository / "src" / "bad_encoding.py").write_bytes(b"\xff\xfe\xfa")
    (repository / "venv" / "ignored.py").parent.mkdir()
    (repository / "venv" / "ignored.py").write_text("class Ignored: pass", encoding="utf-8")
    (repository / "build" / "ignored.py").parent.mkdir()
    (repository / "build" / "ignored.py").write_text("class Ignored: pass", encoding="utf-8")
    (repository / ".git" / "ignored.py").parent.mkdir()
    (repository / ".git" / "ignored.py").write_text("class Ignored: pass", encoding="utf-8")
    return repository


def test_discovery_excludes_generated_and_dependency_directories(synthetic_repository):
    files = discover_python_files(synthetic_repository)
    paths = {path.relative_to(synthetic_repository).as_posix() for path in files}

    assert paths == {
        "src/module.py",
        "src/empty.py",
        "src/broken.py",
        "src/bad_encoding.py",
    }


def test_file_features_functions_and_nested_qualified_names(synthetic_repository):
    file_path = synthetic_repository / "src" / "module.py"
    file_features, functions, imports = analyze_file(
        file_path, synthetic_repository, commit_hash="abc123"
    )

    assert file_features["repository"] == synthetic_repository.name
    assert file_features["file_path"] == str(file_path.relative_to(synthetic_repository))
    assert file_features["commit_hash"] == "abc123"
    assert file_features["parse_status"] == "ok"
    assert file_features["total_classes"] == 1
    assert file_features["total_functions"] == 4
    assert file_features["total_methods"] == 1
    assert file_features["async_functions"] == 1
    assert file_features["import_statements"] == 2
    assert file_features["decorators"] == 1
    assert file_features["has_docstring"] is True
    assert file_features["total_ast_nodes"] > 0
    assert file_features["max_ast_depth"] > 1

    function_names = {row["qualified_name"] for row in functions}
    assert function_names == {"Example.method", "fetch", "outer", "outer.inner"}
    method = next(row for row in functions if row["qualified_name"] == "Example.method")
    assert method["parent_class"] == "Example"
    assert method["is_method"] is True
    assert json.loads(method["parameters"]) == ["self", "value", "*args", "**kwargs"]
    assert method["return_statements"] == 1
    assert method["function_calls"] == 1
    assert method["has_docstring"] is True

    assert {row["module"] for row in imports} == {"os", ".utils"}
    relative = next(row for row in imports if row["module"] == ".utils")
    assert relative["imported_name"] == "helper"
    assert relative["alias"] == "renamed_helper"
    assert relative["level"] == 1
    assert relative["is_relative"] is True


def test_empty_syntax_error_and_encoding_error_are_nonfatal(synthetic_repository):
    statuses = {}
    for name in ("empty.py", "broken.py", "bad_encoding.py"):
        features, functions, imports = analyze_file(
            synthetic_repository / "src" / name, synthetic_repository
        )
        statuses[name] = features["parse_status"]
        assert features["total_ast_nodes"] == 0
        assert functions == []
        assert imports == []
    assert statuses["empty.py"] == "empty"
    assert statuses["broken.py"] == "syntax_error"
    assert statuses["bad_encoding.py"] == "encoding_error"


def test_repository_analysis_uses_git_commit_and_never_executes_source(tmp_path):
    repository = tmp_path / "git-repository"
    repository.mkdir()
    source_path = repository / "danger.py"
    source_path.write_text("raise RuntimeError('must not execute')\n", encoding="utf-8")
    git = Repo.init(repository)
    with git.config_writer() as config:
        config.set_value("user", "name", "AST Test")
        config.set_value("user", "email", "ast@example.com")
    git.git.add(A=True)
    git.index.commit("add source")

    commit_hash = get_repository_commit_hash(repository)
    results = analyze_repository(repository)

    assert commit_hash == git.head.commit.hexsha
    assert results["ast_features"].iloc[0]["commit_hash"] == commit_hash
    assert results["ast_features"].iloc[0]["parse_status"] == "ok"
    assert results["function_features"].empty


def test_save_analysis_outputs_writes_three_separate_csvs(synthetic_repository, tmp_path):
    results = analyze_repository(synthetic_repository, commit_hash="snapshot")
    save_analysis_outputs(results, tmp_path / "outputs")

    for name in ("ast_features", "function_features", "imports"):
        output = tmp_path / "outputs" / f"{name}.csv"
        assert output.exists()
        assert not pd.read_csv(output).empty or name == "function_features"
