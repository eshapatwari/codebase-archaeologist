"""Construct and export static Python dependency graphs.

The graph follows the Day 9 convention ``source -> target``: successors are
direct dependencies and predecessors are direct dependents.  This module only
uses CSV records produced by static analysis; it never imports or executes the
analysed repository.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
from matplotlib.lines import Line2D


Snapshot = tuple[str, str]
REQUIRED_FILE_COLUMNS = {"repository", "file_path", "commit_hash"}
REQUIRED_EDGE_COLUMNS = {"repository", "commit_hash", "source_file", "target_file"}
FEATURE_COLUMNS = [
    "repository", "commit_hash", "file_path", "in_degree", "out_degree",
    "total_degree", "transitive_dependency_count", "transitive_dependent_count",
    "is_isolated", "weak_component_id", "weak_component_size",
]
SUMMARY_COLUMNS = [
    "repository", "commit_hash", "total_nodes", "total_edges", "graph_density",
    "average_in_degree", "average_out_degree", "maximum_in_degree",
    "maximum_out_degree", "isolated_nodes", "weakly_connected_components",
    "largest_component_size", "largest_component_percentage", "is_dag",
    "self_imports_excluded",
]


def _text(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)) or pd.isna(value):
        return ""
    return str(value).strip()


def _path(value: object) -> str:
    return _text(value).replace("\\", "/")


def _snapshot(row: Mapping[str, object] | pd.Series) -> Snapshot:
    return _text(row.get("repository")), _text(row.get("commit_hash"))


def _safe_name(snapshot: Snapshot) -> str:
    value = "__".join(part or "unknown" for part in snapshot)
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def validate_graph_inputs(
    ast_features: pd.DataFrame,
    dependencies: pd.DataFrame,
    dependency_features: pd.DataFrame | None = None,
    import_resolution: pd.DataFrame | None = None,
) -> None:
    """Validate required columns, keys, and references before graph construction."""

    missing_files = REQUIRED_FILE_COLUMNS - set(ast_features.columns)
    missing_edges = REQUIRED_EDGE_COLUMNS - set(dependencies.columns)
    if missing_files:
        raise ValueError(f"ast_features is missing columns: {sorted(missing_files)}")
    if missing_edges:
        raise ValueError(f"dependencies is missing columns: {sorted(missing_edges)}")
    if dependency_features is not None:
        missing = REQUIRED_FILE_COLUMNS - set(dependency_features.columns)
        if missing:
            raise ValueError(f"dependency_features is missing columns: {sorted(missing)}")
    if import_resolution is not None:
        missing = {"repository", "file_path", "commit_hash"} - set(import_resolution.columns)
        if missing:
            raise ValueError(f"import_resolution is missing columns: {sorted(missing)}")

    nodes = {
        (_text(row.repository), _text(row.commit_hash), _path(row.file_path))
        for row in ast_features.itertuples(index=False)
    }
    for row in dependencies.itertuples(index=False):
        repo, commit = _text(row.repository), _text(row.commit_hash)
        source, target = _path(row.source_file), _path(row.target_file)
        if (repo, commit, source) not in nodes:
            raise ValueError(f"Unknown dependency source: {(repo, commit, source)}")
        if (repo, commit, target) not in nodes:
            raise ValueError(f"Unknown dependency target: {(repo, commit, target)}")


@dataclass
class DependencyGraphCollection:
    """Graphs and excluded self-import records grouped by repository snapshot."""

    graphs: dict[Snapshot, nx.DiGraph]
    self_imports: pd.DataFrame

    def __getitem__(self, snapshot: Snapshot) -> nx.DiGraph:
        return self.graphs[snapshot]

    def items(self):
        return self.graphs.items()


def _add_node(graph: nx.DiGraph, row: pd.Series) -> None:
    repository, commit = _text(row.get("repository")), _text(row.get("commit_hash"))
    file_path = _path(row.get("file_path"))
    graph.add_node(file_path, repository=repository, commit_hash=commit, file_path=file_path)


def construct_dependency_graph(
    ast_features: pd.DataFrame,
    dependencies: pd.DataFrame,
) -> DependencyGraphCollection:
    """Build one directed graph per ``(repository, commit_hash)`` snapshot.

    Duplicate edges are collapsed by :class:`networkx.DiGraph`.  Self-imports
    are omitted from the graph and returned in ``self_imports``.
    """

    validate_graph_inputs(ast_features, dependencies)
    graphs: dict[Snapshot, nx.DiGraph] = {}
    for _, row in ast_features.iterrows():
        snapshot = _snapshot(row)
        graph = graphs.setdefault(snapshot, nx.DiGraph())
        _add_node(graph, row)

    self_rows: list[dict] = []
    ordered_edges = dependencies.copy()
    if not ordered_edges.empty:
        ordered_edges["_source"] = ordered_edges["source_file"].map(_path)
        ordered_edges["_target"] = ordered_edges["target_file"].map(_path)
        ordered_edges = ordered_edges.sort_values(
            ["repository", "commit_hash", "_source", "_target"], kind="stable"
        )
    for _, row in ordered_edges.iterrows():
        snapshot = _snapshot(row)
        source, target = _path(row.get("source_file")), _path(row.get("target_file"))
        if source == target:
            self_rows.append({
                **{column: _text(row.get(column)) for column in dependencies.columns},
                "source_file": source, "target_file": target,
            })
            continue
        graph = graphs[snapshot]
        edge_attrs = {
            key: _text(row.get(key))
            for key in ("imported_module", "import_type", "resolution_method")
            if key in dependencies.columns
        }
        if graph.has_edge(source, target):
            existing = graph.edges[source, target]
            for key, value in edge_attrs.items():
                if value and value not in _text(existing.get(key)).split(" | "):
                    existing[key] = " | ".join(filter(None, [existing.get(key, ""), value]))
        else:
            graph.add_edge(source, target, **edge_attrs)

    return DependencyGraphCollection(
        graphs=graphs,
        self_imports=pd.DataFrame(self_rows, columns=list(dependencies.columns)),
    )


build_dependency_graph = construct_dependency_graph


def direct_dependencies(graph: nx.DiGraph, file_path: str) -> list[str]:
    """Return sorted direct dependencies (successors)."""

    return sorted(graph.successors(_path(file_path)))


def direct_dependents(graph: nx.DiGraph, file_path: str) -> list[str]:
    """Return sorted direct dependents (predecessors)."""

    return sorted(graph.predecessors(_path(file_path)))


def transitive_dependencies(graph: nx.DiGraph, file_path: str) -> list[str]:
    """Return sorted descendants, excluding the queried node itself."""

    return sorted(nx.descendants(graph, _path(file_path)))


def transitive_dependents(graph: nx.DiGraph, file_path: str) -> list[str]:
    """Return sorted ancestors, excluding the queried node itself."""

    return sorted(nx.ancestors(graph, _path(file_path)))


def dependency_paths(graph: nx.DiGraph, source: str, target: str) -> list[list[str]]:
    """Return all simple directed paths from source to target in stable order."""

    return sorted(nx.all_simple_paths(graph, _path(source), _path(target)))


def isolated_nodes(graph: nx.DiGraph) -> list[str]:
    """Return nodes with no incoming or outgoing edges."""

    return sorted(node for node, degree in graph.degree() if degree == 0)


def weak_components(graph: nx.DiGraph) -> list[set[str]]:
    """Return weak components ordered by their smallest node name."""

    return sorted((set(component) for component in nx.weakly_connected_components(graph)), key=lambda c: min(c) if c else "")


def graph_statistics(graph: nx.DiGraph, self_import_count: int = 0) -> dict:
    """Calculate deterministic graph-level statistics."""

    nodes, edges = graph.number_of_nodes(), graph.number_of_edges()
    components = weak_components(graph)
    largest = max((len(component) for component in components), default=0)
    return {
        "repository": _text(next(iter(graph.nodes(data="repository")), ("", ""))[1]) if nodes else "",
        "commit_hash": _text(next(iter(graph.nodes(data="commit_hash")), ("", ""))[1]) if nodes else "",
        "total_nodes": nodes,
        "total_edges": edges,
        "graph_density": nx.density(graph) if nodes else 0.0,
        "average_in_degree": edges / nodes if nodes else 0.0,
        "average_out_degree": edges / nodes if nodes else 0.0,
        "maximum_in_degree": max((degree for _, degree in graph.in_degree()), default=0),
        "maximum_out_degree": max((degree for _, degree in graph.out_degree()), default=0),
        "isolated_nodes": len(isolated_nodes(graph)),
        "weakly_connected_components": len(components),
        "largest_component_size": largest,
        "largest_component_percentage": (largest / nodes * 100) if nodes else 0.0,
        "is_dag": nx.is_directed_acyclic_graph(graph),
        "self_imports_excluded": self_import_count,
    }


def calculate_graph_features(collection: DependencyGraphCollection) -> pd.DataFrame:
    """Calculate file-level graph features for every node in every snapshot."""

    rows: list[dict] = []
    for snapshot, graph in sorted(collection.items()):
        components = weak_components(graph)
        component_for = {
            node: (f"component_{index:04d}", len(component))
            for index, component in enumerate(components, 1)
            for node in component
        }
        for node in sorted(graph.nodes):
            component_id, component_size = component_for[node]
            rows.append({
                "repository": snapshot[0], "commit_hash": snapshot[1], "file_path": node,
                "in_degree": graph.in_degree(node), "out_degree": graph.out_degree(node),
                "total_degree": graph.degree(node),
                "transitive_dependency_count": len(nx.descendants(graph, node)),
                "transitive_dependent_count": len(nx.ancestors(graph, node)),
                "is_isolated": graph.degree(node) == 0,
                "weak_component_id": component_id, "weak_component_size": component_size,
            })
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)


def calculate_graph_summaries(collection: DependencyGraphCollection) -> pd.DataFrame:
    """Calculate graph-level statistics for each snapshot."""

    rows = []
    for snapshot, graph in sorted(collection.items()):
        self_count = len(collection.self_imports[
            (collection.self_imports.get("repository", pd.Series(dtype=str)) == snapshot[0])
            & (collection.self_imports.get("commit_hash", pd.Series(dtype=str)) == snapshot[1])
        ]) if not collection.self_imports.empty else 0
        rows.append(graph_statistics(graph, self_count))
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def export_graphs(
    collection: DependencyGraphCollection,
    output_directory: str | Path,
) -> tuple[list[Path], list[Path]]:
    """Export graphs as deterministic GraphML and node-link JSON files."""

    output_directory = Path(output_directory)
    graphml_dir, json_dir = output_directory / "graphml", output_directory / "node_link"
    graphml_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)
    graphml_paths, json_paths = [], []
    for snapshot, graph in sorted(collection.items()):
        name = _safe_name(snapshot)
        graphml_path, json_path = graphml_dir / f"{name}.graphml", json_dir / f"{name}.json"
        graphml_graph = nx.DiGraph()
        graphml_graph.graph.update(repository=snapshot[0], commit_hash=snapshot[1])
        for node in sorted(graph.nodes):
            graphml_graph.add_node(node, **{key: _text(value) for key, value in graph.nodes[node].items()})
        for source, target, attrs in sorted(graph.edges(data=True)):
            graphml_graph.add_edge(source, target, **{key: _text(value) for key, value in attrs.items()})
        nx.write_graphml(graphml_graph, graphml_path)
        data = nx.node_link_data(graph, edges="edges")
        data["repository"], data["commit_hash"] = snapshot
        data["nodes"] = sorted(data.get("nodes", []), key=lambda item: item.get("id", ""))
        data["edges"] = sorted(data.get("edges", []), key=lambda item: (item.get("source", ""), item.get("target", "")))
        json_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        graphml_paths.append(graphml_path)
        json_paths.append(json_path)
    return graphml_paths, json_paths


def load_graphml(path: str | Path) -> nx.DiGraph:
    """Load one exported GraphML graph."""

    return nx.read_graphml(path)


def load_node_link_json(path: str | Path) -> nx.DiGraph:
    """Load one exported node-link JSON graph."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return nx.node_link_graph(data, directed=True, edges="edges")


def render_dependency_graph(
    graph: nx.DiGraph,
    output_path: str | Path,
    title: str = "Python Internal Dependency Graph",
    seed: int = 42,
    max_nodes: int = 45,
) -> Path:
    """Render a deterministic high-resolution graph, focusing large graphs."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    displayed = graph
    subset_note = ""
    if graph.number_of_nodes() > max_nodes:
        ranked = sorted(graph.nodes, key=lambda node: (-graph.in_degree(node) - graph.out_degree(node), node))[:max_nodes]
        displayed = graph.subgraph(sorted(ranked)).copy()
        subset_note = f" (focused top {len(displayed)} of {graph.number_of_nodes()} files)"
    components = weak_components(displayed)
    colors = {node: index for index, component in enumerate(components) for node in component}
    positions = nx.spring_layout(displayed, seed=seed, k=1.1 / max(displayed.number_of_nodes() ** 0.5, 1)) if displayed else {}
    fig, ax = plt.subplots(figsize=(16, 11))
    if displayed:
        nx.draw_networkx_edges(displayed, positions, ax=ax, arrows=True, arrowsize=10, alpha=0.28, width=0.8, connectionstyle="arc3,rad=0.04")
        nx.draw_networkx_nodes(displayed, positions, ax=ax, node_size=[350 + 110 * displayed.in_degree(node) for node in displayed], node_color=[colors[node] for node in displayed], cmap="tab20", edgecolors="white", linewidths=0.5, alpha=0.92)
        important = sorted(displayed.nodes, key=lambda node: (-displayed.in_degree(node), node))[:min(12, displayed.number_of_nodes())]
        nx.draw_networkx_labels(displayed, positions, labels={node: node for node in important}, ax=ax, font_size=8, bbox={"facecolor": "white", "alpha": 0.72, "edgecolor": "none", "pad": 1.2})
    ax.set_title(title + subset_note, fontsize=16, pad=18)
    ax.axis("off")
    ax.legend(handles=[Line2D([0], [0], marker="o", color="w", label="Node size = in-degree", markerfacecolor="gray", markersize=10), Line2D([0], [0], color="gray", alpha=0.5, label="Directed internal import")], loc="upper right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return output_path


def load_graph_inputs(input_directory: str | Path) -> dict[str, pd.DataFrame]:
    """Load and validate the Day 9 graph input datasets."""

    input_directory = Path(input_directory)
    names = {"ast_features": "ast_features.csv", "dependencies": "dependencies.csv", "dependency_features": "dependency_features.csv", "import_resolution": "import_resolution.csv"}
    frames = {key: pd.read_csv(input_directory / filename, keep_default_na=False) for key, filename in names.items()}
    validate_graph_inputs(**frames)
    return frames


def run_from_csv(input_directory: str | Path, output_directory: str | Path, figure_path: str | Path) -> tuple[DependencyGraphCollection, pd.DataFrame, pd.DataFrame]:
    """Build all outputs from Day 9 CSVs without changing input files."""

    frames = load_graph_inputs(input_directory)
    collection = construct_dependency_graph(frames["ast_features"], frames["dependencies"])
    features = calculate_graph_features(collection)
    summaries = calculate_graph_summaries(collection)
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_directory / "graph_features.csv", index=False, encoding="utf-8-sig")
    (output_directory / "graph_summary.json").write_text(json.dumps(summaries.to_dict(orient="records"), indent=2) + "\n", encoding="utf-8")
    export_graphs(collection, output_directory)
    first_graph = collection.graphs[sorted(collection.graphs)[0]] if collection.graphs else nx.DiGraph()
    render_dependency_graph(first_graph, figure_path, title="Flask Internal Python Dependency Graph")
    return collection, features, summaries


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Construct static Python dependency graphs.")
    parser.add_argument("--input", default=project_root / "data")
    parser.add_argument("--output", default=project_root / "data")
    parser.add_argument("--figure", default=project_root / "reports" / "figures" / "dependency_graph.png")
    args = parser.parse_args()
    collection, features, summaries = run_from_csv(args.input, args.output, args.figure)
    for row in summaries.to_dict(orient="records"):
        print(f"{row['repository']}@{row['commit_hash']}: {row['total_nodes']} nodes, {row['total_edges']} edges, density={row['graph_density']:.6f}, isolated={row['isolated_nodes']}, components={row['weakly_connected_components']}, DAG={row['is_dag']}")
    print(f"Graph feature rows: {len(features)}")
    print(f"Self-imports excluded: {len(collection.self_imports)}")


if __name__ == "__main__":
    main()
