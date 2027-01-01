import json

import networkx as nx
import pandas as pd
import pytest

from backend.analysis.dependency_graph import (
    calculate_graph_features,
    calculate_graph_summaries,
    construct_dependency_graph,
    dependency_paths,
    direct_dependencies,
    direct_dependents,
    export_graphs,
    graph_statistics,
    isolated_nodes,
    load_graphml,
    load_node_link_json,
    transitive_dependencies,
    transitive_dependents,
    validate_graph_inputs,
    weak_components,
)


def tables():
    files = ["a.py", "b.py", "c.py", "d.py", "e.py"]
    ast = pd.DataFrame([{"repository": "repo", "commit_hash": "c1", "file_path": file} for file in files])
    edges = pd.DataFrame([
        {"repository": "repo", "commit_hash": "c1", "source_file": "a.py", "target_file": "b.py", "imported_module": "b", "import_type": "import", "resolution_method": "absolute_import"},
        {"repository": "repo", "commit_hash": "c1", "source_file": "a.py", "target_file": "b.py", "imported_module": "b", "import_type": "import", "resolution_method": "absolute_import"},
        {"repository": "repo", "commit_hash": "c1", "source_file": "b.py", "target_file": "c.py", "imported_module": "c", "import_type": "import", "resolution_method": "absolute_import"},
        {"repository": "repo", "commit_hash": "c1", "source_file": "c.py", "target_file": "a.py", "imported_module": "a", "import_type": "import", "resolution_method": "absolute_import"},
    ])
    return ast, edges


def test_graph_direction_and_duplicate_edges():
    ast, edges = tables()
    result = construct_dependency_graph(ast, edges)
    graph = result.graphs[("repo", "c1")]
    assert isinstance(graph, nx.DiGraph)
    assert set(graph.edges) == {("a.py", "b.py"), ("b.py", "c.py"), ("c.py", "a.py")}
    assert direct_dependencies(graph, "a.py") == ["b.py"]
    assert direct_dependents(graph, "a.py") == ["c.py"]
    assert len(result.self_imports) == 0


def test_transitive_queries_paths_and_cycles():
    ast, edges = tables()
    graph = construct_dependency_graph(ast, edges).graphs[("repo", "c1")]
    assert transitive_dependencies(graph, "a.py") == ["b.py", "c.py"]
    assert transitive_dependents(graph, "a.py") == ["b.py", "c.py"]
    assert dependency_paths(graph, "a.py", "c.py") == [["a.py", "b.py", "c.py"]]
    assert all(node not in transitive_dependencies(graph, node) for node in graph)


def test_isolated_nodes_components_and_features():
    ast, edges = tables()
    collection = construct_dependency_graph(ast, edges)
    graph = collection.graphs[("repo", "c1")]
    assert isolated_nodes(graph) == ["d.py", "e.py"]
    assert [len(component) for component in weak_components(graph)] == [3, 1, 1]
    features = calculate_graph_features(collection).set_index("file_path")
    assert features.loc["a.py", "in_degree"] == 1
    assert features.loc["a.py", "out_degree"] == 1
    assert features.loc["a.py", "total_degree"] == 2
    assert features.loc["a.py", "transitive_dependency_count"] == 2
    assert features.loc["d.py", "is_isolated"]
    assert features.loc["d.py", "weak_component_size"] == 1


def test_self_imports_are_reported_and_excluded():
    ast, edges = tables()
    self_edge = edges.iloc[[0]].copy()
    self_edge.loc[:, "source_file"] = "d.py"
    self_edge.loc[:, "target_file"] = "d.py"
    collection = construct_dependency_graph(ast, pd.concat([edges, self_edge], ignore_index=True))
    graph = collection.graphs[("repo", "c1")]
    assert not graph.has_edge("d.py", "d.py")
    assert len(collection.self_imports) == 1
    assert calculate_graph_summaries(collection).iloc[0].self_imports_excluded == 1


def test_cross_repository_and_commit_snapshots_are_separate():
    ast, edges = tables()
    ast = pd.concat([ast, pd.DataFrame([{"repository": "other", "commit_hash": "c1", "file_path": "a.py"}, {"repository": "repo", "commit_hash": "c2", "file_path": "a.py"}])], ignore_index=True)
    edges = pd.concat([edges, pd.DataFrame([{"repository": "other", "commit_hash": "c1", "source_file": "a.py", "target_file": "a.py"}, {"repository": "repo", "commit_hash": "c2", "source_file": "a.py", "target_file": "a.py"}])], ignore_index=True)
    collection = construct_dependency_graph(ast, edges)
    assert set(collection.graphs) == {("repo", "c1"), ("other", "c1"), ("repo", "c2")}
    assert collection.graphs[("repo", "c1")].number_of_edges() == 3
    assert collection.graphs[("other", "c1")].number_of_edges() == 0


def test_empty_and_single_node_graphs():
    empty_ast = pd.DataFrame(columns=["repository", "commit_hash", "file_path"])
    empty_edges = pd.DataFrame(columns=["repository", "commit_hash", "source_file", "target_file"])
    empty = construct_dependency_graph(empty_ast, empty_edges)
    assert empty.graphs == {}
    assert calculate_graph_features(empty).empty
    single_ast = pd.DataFrame([{"repository": "repo", "commit_hash": "c1", "file_path": "one.py"}])
    single = construct_dependency_graph(single_ast, empty_edges)
    graph = single.graphs[("repo", "c1")]
    assert graph.number_of_nodes() == 1
    assert graph_statistics(graph)["is_dag"] is True


def test_invalid_schema_and_unknown_references():
    with pytest.raises(ValueError, match="missing columns"):
        validate_graph_inputs(pd.DataFrame(), pd.DataFrame())
    ast, edges = tables()
    bad = edges.copy()
    bad.loc[0, "target_file"] = "missing.py"
    with pytest.raises(ValueError, match="Unknown dependency target"):
        construct_dependency_graph(ast, bad)


def test_export_and_reload_are_consistent(tmp_path):
    ast, edges = tables()
    collection = construct_dependency_graph(ast, edges)
    graphml_paths, json_paths = export_graphs(collection, tmp_path)
    graphml = load_graphml(graphml_paths[0])
    node_link = load_node_link_json(json_paths[0])
    assert set(graphml.nodes) == set(node_link.nodes) == set(collection.graphs[("repo", "c1")].nodes)
    assert set(graphml.edges) == set(node_link.edges) == set(collection.graphs[("repo", "c1")].edges)
    payload = json.loads(json_paths[0].read_text(encoding="utf-8"))
    assert payload["repository"] == "repo"


def test_metrics_and_deterministic_features():
    ast, edges = tables()
    collection = construct_dependency_graph(ast, edges)
    graph = collection.graphs[("repo", "c1")]
    stats = graph_statistics(graph)
    assert sum(dict(graph.in_degree()).values()) == stats["total_edges"]
    assert sum(dict(graph.out_degree()).values()) == stats["total_edges"]
    assert sum(dict(graph.degree()).values()) == 2 * stats["total_edges"]
    first = calculate_graph_features(collection)
    second = calculate_graph_features(construct_dependency_graph(ast, edges))
    pd.testing.assert_frame_equal(first, second)
