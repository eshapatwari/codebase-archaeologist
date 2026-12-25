import pandas as pd

from backend.analysis.ownership import calculate_ownership


def make_ownership_commits():
    return pd.DataFrame(
        [
            ["r", "c1", "A", "2025-12-01T00:00:00Z", "src/a.py"],
            ["r", "c2", "A", "2026-01-15T00:00:00Z", "src/a.py"],
            ["r", "c3", "B", "2026-02-15T00:00:00Z", "src/a.py"],
            ["r", "c4", "B", "2026-03-15T00:00:00Z", "src/a.py"],
            ["r", "c5", None, "2026-03-20T00:00:00Z", "src/b.py"],
        ],
        columns=["repository", "commit_hash", "author", "committer_date", "file_path"],
    ).assign(added_lines=1, deleted_lines=1, message="change")


def test_equal_multi_contributor_ownership_and_hhi():
    ownership = calculate_ownership(make_ownership_commits(), cutoff="2026-03-20T00:00:00Z")
    file_a = ownership[ownership["file_path"] == "src/a.py"].iloc[0]
    assert file_a["primary_ownership_percentage"] == 50.0
    assert file_a["secondary_ownership_percentage"] == 50.0
    assert file_a["knowledge_concentration_hhi"] == 0.5


def test_single_contributor_and_missing_author():
    ownership = calculate_ownership(make_ownership_commits())
    file_b = ownership[ownership["file_path"] == "src/b.py"].iloc[0]
    assert file_b["primary_contributor"] == "Unknown"
    assert file_b["primary_ownership_percentage"] == 100.0
    assert file_b["secondary_contributor"] == ""
    assert file_b["knowledge_concentration_hhi"] == 1.0


def test_recent_ownership_uses_only_last_90_days():
    ownership = calculate_ownership(make_ownership_commits(), cutoff="2026-03-20T00:00:00Z")
    file_a = ownership[ownership["file_path"] == "src/a.py"].iloc[0]
    assert file_a["recent_commit_count_90d"] == 3
    assert file_a["recent_primary_contributor_90d"] == "B"
    assert file_a["recent_primary_ownership_90d"] == round(2 / 3 * 100, 2)


def test_file_with_no_recent_commits_has_zero_recent_ownership():
    data = make_ownership_commits()
    data.loc[len(data)] = ["r", "old", "C", "2025-01-01T00:00:00Z", "src/old.py", 1, 1, "change"]
    ownership = calculate_ownership(data, cutoff="2026-03-20T00:00:00Z")
    old_file = ownership[ownership["file_path"] == "src/old.py"].iloc[0]
    assert old_file["recent_commit_count_90d"] == 0
    assert old_file["recent_primary_contributor_90d"] == ""
    assert old_file["recent_primary_ownership_90d"] == 0.0

