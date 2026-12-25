"""Static Python AST analysis for repository files.

This module parses source text only. It never imports or executes the analysed
repository's Python code.
"""

import argparse
import ast
import json
import os
import subprocess
import tokenize
from pathlib import Path

import pandas as pd


EXCLUDED_DIRECTORIES = {
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".pytest_cache",
    "venv",
    ".venv",
    "env",
    ".env",
    "build",
    "dist",
    "site-packages",
    "node_modules",
    "vendor",
    "generated",
    "gen",
    "third_party",
}


def _json_list(values) -> str:
    """Serialize a list into a stable CSV-friendly representation."""

    return json.dumps(list(values), ensure_ascii=False)


def _relative_path(file_path: Path, repository_path: Path) -> str:
    """Return a repository-relative path using the platform's path style."""

    return str(file_path.relative_to(repository_path))


def discover_python_files(repository_path) -> list[Path]:
    """Recursively find Python files while pruning generated/dependency trees."""

    repository_path = Path(repository_path).expanduser().resolve()
    if not repository_path.is_dir():
        raise NotADirectoryError(f"Repository path is not a directory: {repository_path}")

    python_files = []
    for root, directories, filenames in os.walk(repository_path):
        directories[:] = sorted(
            directory
            for directory in directories
            if directory not in EXCLUDED_DIRECTORIES
        )
        root_path = Path(root)
        python_files.extend(
            root_path / filename
            for filename in filenames
            if filename.endswith(".py")
        )

    return sorted(python_files)


def get_repository_commit_hash(repository_path) -> str:
    """Read the current Git commit without touching or executing source code."""

    try:
        result = subprocess.run(
            ["git", "-C", str(repository_path), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return ""
    return result.stdout.strip()


def _node_depth(node: ast.AST, depth: int = 1) -> int:
    children = list(ast.iter_child_nodes(node))
    if not children:
        return depth
    return max(_node_depth(child, depth + 1) for child in children)


def _node_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _node_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    if isinstance(node, ast.Constant):
        return repr(node.value)
    return ast.unparse(node) if hasattr(ast, "unparse") else type(node).__name__


def _decorator_names(decorators) -> list[str]:
    return [_node_name(decorator) for decorator in decorators]


def _function_parameters(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    arguments = node.args
    parameters = [argument.arg for argument in arguments.posonlyargs]
    parameters.extend(argument.arg for argument in arguments.args)
    if arguments.vararg:
        parameters.append(f"*{arguments.vararg.arg}")
    parameters.extend(argument.arg for argument in arguments.kwonlyargs)
    if arguments.kwarg:
        parameters.append(f"**{arguments.kwarg.arg}")
    return parameters


class _FunctionVisitor(ast.NodeVisitor):
    """Collect function records while retaining class and function context."""

    def __init__(self):
        self.class_stack: list[str] = []
        self.name_stack: list[str] = []
        self.records: list[dict] = []

    def visit_ClassDef(self, node: ast.ClassDef):
        self.class_stack.append(node.name)
        self.name_stack.append(node.name)
        self.generic_visit(node)
        self.name_stack.pop()
        self.class_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef):
        self._record_function(node, is_async=False)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
        self._record_function(node, is_async=True)

    def _record_function(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        is_async: bool,
    ) -> None:
        qualified_parts = [*self.name_stack, node.name]
        calls = sum(isinstance(item, ast.Call) for item in ast.walk(node))
        returns = sum(isinstance(item, ast.Return) for item in ast.walk(node))
        start_line = getattr(node, "lineno", 0)
        end_line = getattr(node, "end_lineno", start_line)
        self.records.append(
            {
                "function_name": node.name,
                "qualified_name": ".".join(qualified_parts),
                "parent_class": self.class_stack[-1] if self.class_stack else "",
                "is_method": bool(
                    self.class_stack
                    and self.name_stack
                    and self.name_stack[-1] == self.class_stack[-1]
                ),
                "parameters": _json_list(_function_parameters(node)),
                "start_line": start_line,
                "end_line": end_line,
                "function_length": max(0, end_line - start_line + 1),
                "return_statements": returns,
                "function_calls": calls,
                "has_docstring": ast.get_docstring(node) is not None,
                "decorators": _json_list(_decorator_names(node.decorator_list)),
                "is_async": is_async,
            }
        )
        self.name_stack.append(node.name)
        self.generic_visit(node)
        self.name_stack.pop()


class _ImportVisitor(ast.NodeVisitor):
    """Collect individual import names without resolving or importing them."""

    def __init__(self):
        self.records: list[dict] = []

    def visit_Import(self, node: ast.Import):
        for alias in node.names:
            self.records.append(
                {
                    "module": alias.name,
                    "imported_name": "",
                    "alias": alias.asname or "",
                    "level": 0,
                    "is_relative": False,
                    "statement": ast.unparse(node),
                }
            )
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom):
        module = node.module or ""
        relative_module = f"{'.' * node.level}{module}"
        for alias in node.names:
            self.records.append(
                {
                    "module": relative_module,
                    "imported_name": alias.name,
                    "alias": alias.asname or "",
                    "level": node.level,
                    "is_relative": node.level > 0,
                    "statement": ast.unparse(node),
                }
            )
        self.generic_visit(node)


def _empty_file_features(
    file_path: str,
    commit_hash: str,
    status: str,
    error: str = "",
    repository: str = "",
) -> dict:
    return {
        "repository": repository,
        "file_path": file_path,
        "commit_hash": commit_hash,
        "parse_status": status,
        "error": error,
        "total_classes": 0,
        "total_functions": 0,
        "total_methods": 0,
        "async_functions": 0,
        "import_statements": 0,
        "imported_modules": "[]",
        "function_calls": 0,
        "decorators": 0,
        "has_docstring": False,
        "total_ast_nodes": 0,
        "max_ast_depth": 0,
    }


def analyze_file(file_path, repository_path, commit_hash: str = "") -> tuple[dict, list[dict], list[dict]]:
    """Parse one Python file and return file, function, and import records."""

    file_path = Path(file_path)
    repository_path = Path(repository_path).resolve()
    relative_path = _relative_path(file_path.resolve(), repository_path)
    base = {
        "repository": repository_path.name,
        "file_path": relative_path,
        "commit_hash": commit_hash,
    }

    try:
        with tokenize.open(file_path) as source_file:
            source = source_file.read()
    except (UnicodeDecodeError, SyntaxError, LookupError) as error:
        return _empty_file_features(
            relative_path, commit_hash, "encoding_error", str(error), repository_path.name
        ), [], []
    except OSError as error:
        return _empty_file_features(
            relative_path, commit_hash, "read_error", str(error), repository_path.name
        ), [], []

    if not source.strip():
        return _empty_file_features(
            relative_path, commit_hash, "empty", repository=repository_path.name
        ), [], []

    try:
        tree = ast.parse(source, filename=str(file_path), type_comments=True)
    except SyntaxError as error:
        return _empty_file_features(
            relative_path, commit_hash, "syntax_error", str(error), repository_path.name
        ), [], []

    functions = _FunctionVisitor()
    functions.visit(tree)
    imports = _ImportVisitor()
    imports.visit(tree)

    class_count = sum(isinstance(node, ast.ClassDef) for node in ast.walk(tree))
    function_nodes = [
        node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    decorator_count = sum(
        len(node.decorator_list)
        for node in ast.walk(tree)
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    )
    imported_modules = []
    for record in imports.records:
        imported_modules.append(
            record["module"]
            if not record["imported_name"]
            else f"{record['module']}:{record['imported_name']}"
        )

    file_features = {
        **base,
        "parse_status": "ok",
        "error": "",
        "total_classes": class_count,
        "total_functions": len(function_nodes),
        "total_methods": 0,
        "async_functions": sum(isinstance(node, ast.AsyncFunctionDef) for node in function_nodes),
        "import_statements": sum(
            isinstance(node, (ast.Import, ast.ImportFrom)) for node in ast.walk(tree)
        ),
        "imported_modules": _json_list(imported_modules),
        "function_calls": sum(isinstance(node, ast.Call) for node in ast.walk(tree)),
        "decorators": decorator_count,
        "has_docstring": ast.get_docstring(tree) is not None,
        "total_ast_nodes": sum(1 for _ in ast.walk(tree)),
        "max_ast_depth": _node_depth(tree),
    }

    file_features["total_methods"] = sum(
        record["is_method"] for record in functions.records
    )
    for record in functions.records:
        record.update(base)
    for record in imports.records:
        record.update(base)
    return file_features, functions.records, imports.records


def analyze_repository(repository_path, commit_hash: str | None = None) -> dict[str, pd.DataFrame]:
    """Analyze all eligible Python files in a repository."""

    repository_path = Path(repository_path).expanduser().resolve()
    if not repository_path.is_dir():
        raise NotADirectoryError(f"Repository path is not a directory: {repository_path}")
    commit_hash = get_repository_commit_hash(repository_path) if commit_hash is None else commit_hash

    file_rows = []
    function_rows = []
    import_rows = []
    for file_path in discover_python_files(repository_path):
        file_features, functions, imports = analyze_file(
            file_path, repository_path, commit_hash
        )
        file_rows.append(file_features)
        function_rows.extend(functions)
        import_rows.extend(imports)

    return {
        "ast_features": pd.DataFrame(file_rows),
        "function_features": pd.DataFrame(function_rows),
        "imports": pd.DataFrame(import_rows),
    }


def save_analysis_outputs(results: dict[str, pd.DataFrame], output_directory) -> None:
    """Save all AST analysis tables as separate CSV files."""

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    for name, frame in results.items():
        frame.to_csv(output_directory / f"{name}.csv", index=False, encoding="utf-8-sig")


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Statically analyze Python files with AST.")
    parser.add_argument("repository", nargs="?", default=project_root / "flask")
    parser.add_argument("--output", default=project_root / "data")
    args = parser.parse_args()
    results = analyze_repository(args.repository)
    save_analysis_outputs(results, args.output)
    print("AST analysis completed.")
    for name, frame in results.items():
        print(f"{name}: {len(frame)} rows")


if __name__ == "__main__":
    main()
