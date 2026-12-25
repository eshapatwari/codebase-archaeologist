import pandas as pd
import pytest

from backend.analysis.historical_features import (
    calculate_historical_features,
    display_summary,
    load_data,
    preprocess_data,
    save_features,
    validate_features,
)


def make_commits():
    return pd.DataFrame(
        [
            ["r", "c1", "A", "2026-01-01T00:00:00Z", "src/a.py", 2, 1],
            ["r", "c2", "A", "2026-03-01T00:00:00Z", "src/a.py", 3, 2],
            ["r", "c3", "B", "2026-03-02T00:00:00Z", "src/a.py", 1, 1],
            ["r", "c4", "B", "2026-03-31T00:00:00Z", "src/b.py", 4, 0],
        ],
        columns=[
            "repository", "commit_hash", "author", "committer_date", "file_path",
            "added_lines", "deleted_lines",
        ],
    )


def test_preprocess_removes_duplicate_records_and_calculates_churn():
    data = pd.concat([make_commits(), make_commits().iloc[[0]]], ignore_index=True)
    prepared = preprocess_data(data)
    assert len(prepared) == 4
    assert prepared.loc[0, "churn"] == 3


def test_preprocess_handles_empty_paths_and_rejects_bad_values():
    data = make_commits()
    data.loc[0, "file_path"] = ""
    assert len(preprocess_data(data)) == 3
    bad_number = make_commits()
    bad_number["added_lines"] = bad_number["added_lines"].astype(object)
    bad_number.loc[0, "added_lines"] = "not-a-number"
    with pytest.raises(ValueError):
        preprocess_data(bad_number)


def test_commit_and_contributor_counts():
    features = calculate_historical_features(preprocess_data(make_commits()))
    file_a = features[features["file_path"] == "src/a.py"].iloc[0]
    assert file_a["commit_count"] == 3
    assert file_a["contributor_count"] == 2
    assert file_a["total_added"] == 6
    assert file_a["total_deleted"] == 4
    assert file_a["code_churn"] == 10


def test_recent_activity_and_cutoff_boundary():
    prepared = preprocess_data(make_commits())
    features = calculate_historical_features(prepared, cutoff="2026-03-31T00:00:00Z")
    file_a = features[features["file_path"] == "src/a.py"].iloc[0]
    assert file_a["recent_commits_30d"] == 1
    assert file_a["recent_commits_90d"] == 3
    assert file_a["commit_count"] == 3
    before_c3 = calculate_historical_features(prepared, cutoff="2026-03-01T00:00:00Z")
    before_a = before_c3[before_c3["file_path"] == "src/a.py"].iloc[0]
    assert before_a["commit_count"] == 2


def test_validate_features_rejects_inconsistent_output():
    features = calculate_historical_features(preprocess_data(make_commits()))
    features.loc[0, "code_churn"] += 1
    with pytest.raises(ValueError, match="Incorrect churn"):
        validate_features(features)


def test_load_and_save_features_and_display_summary(tmp_path, capsys):
    input_path = tmp_path / "commits.csv"
    make_commits().to_csv(input_path, index=False)
    loaded = load_data(input_path)
    features = calculate_historical_features(preprocess_data(loaded))
    output_path = tmp_path / "nested" / "features.csv"
    save_features(features, output_path)
    display_summary(features)
    assert output_path.exists()
    assert "HISTORICAL ANALYSIS" in capsys.readouterr().out


def test_load_data_rejects_missing_and_empty_datasets(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_data(tmp_path / "missing.csv")
    empty_path = tmp_path / "empty.csv"
    pd.DataFrame(columns=make_commits().columns).to_csv(empty_path, index=False)
    with pytest.raises(ValueError, match="Dataset is empty"):
        load_data(empty_path)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("commit_count", 0, "Invalid commit count"),
        ("days_since_last_change", -1, "Negative recency"),
        ("file_age_days", -1, "Negative file age"),
        ("recent_commits_30d", 4, "Invalid recent commit counts"),
        ("recent_commits_90d", 99, "Recent commits exceed total commits"),
        ("code_churn", 999, "Incorrect churn"),
    ],
)
def test_validate_features_rejects_invalid_metric_values(column, value, message):
    features = calculate_historical_features(preprocess_data(make_commits()))
    features.loc[0, column] = value
    with pytest.raises(ValueError, match=message):
        validate_features(features)


def test_validate_features_rejects_nulls_and_duplicate_keys():
    features = calculate_historical_features(preprocess_data(make_commits()))
    features.loc[0, "avg_churn"] = None
    with pytest.raises(ValueError, match="Missing feature values"):
        validate_features(features)
    duplicate_base = calculate_historical_features(preprocess_data(make_commits()))
    duplicate = pd.concat([duplicate_base, duplicate_base.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate file paths"):
        validate_features(duplicate)

