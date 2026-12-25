import pandas as pd

from backend.analysis.bug_detection import (
    calculate_bug_fix_frequency,
    detect_bug_fix_commits,
    save_bug_detection_results,
    save_bug_fix_frequency,
)
from backend.analysis.historical_features import calculate_historical_features, preprocess_data
from backend.analysis.ownership import calculate_ownership, save_ownership_results


def make_pipeline_data():
    return pd.DataFrame(
        [
            ["synthetic", "c1", "A", "2026-01-01T00:00:00Z", "src/a.py", 2, 1, "fix crash"],
            ["synthetic", "c2", "B", "2026-02-01T00:00:00Z", "src/a.py", 1, 1, "refactor"],
            ["synthetic", "c3", "A", "2026-04-01T00:00:00Z", "src/a.py", 3, 0, "fix regression"],
        ],
        columns=[
            "repository", "commit_hash", "author", "committer_date", "file_path",
            "added_lines", "deleted_lines", "message",
        ],
    )


def test_modules_interoperate_and_preserve_repository_file_keys(tmp_path):
    raw = make_pipeline_data()
    prepared = preprocess_data(raw)
    features = calculate_historical_features(prepared, cutoff="2026-02-15T00:00:00Z")
    detected = detect_bug_fix_commits(raw, cutoff="2026-02-15T00:00:00Z")
    frequency = calculate_bug_fix_frequency(raw, cutoff="2026-02-15T00:00:00Z")
    ownership = calculate_ownership(raw, cutoff="2026-02-15T00:00:00Z")
    expected_key = {("synthetic", "src/a.py")}
    assert set(map(tuple, features[["repository", "file_path"]].to_records(index=False))) == expected_key
    assert set(map(tuple, frequency[["repository", "file_path"]].to_records(index=False))) == expected_key
    assert set(map(tuple, ownership[["repository", "file_path"]].to_records(index=False))) == expected_key
    assert detected["committer_date"].max() <= pd.Timestamp("2026-02-15", tz="UTC")
    assert features.iloc[0]["commit_count"] == 2
    assert features.iloc[0]["code_churn"] == 5
    save_bug_detection_results(detected, tmp_path / "bug_detection.csv")
    save_bug_fix_frequency(frequency, tmp_path / "bug_frequency.csv")
    save_ownership_results(ownership, tmp_path / "ownership.csv")
    assert (tmp_path / "bug_detection.csv").exists()
    assert (tmp_path / "bug_frequency.csv").exists()
    assert (tmp_path / "ownership.csv").exists()


def test_historical_features_are_not_changed_by_future_commits():
    raw = make_pipeline_data()
    future = pd.DataFrame(
        [["synthetic", "c4", "C", "2026-05-01T00:00:00Z", "src/a.py", 100, 100, "bug fix"]],
        columns=raw.columns,
    )
    cutoff = "2026-02-15T00:00:00Z"
    before = calculate_historical_features(preprocess_data(raw), cutoff=cutoff)
    after = calculate_historical_features(
        preprocess_data(pd.concat([raw, future], ignore_index=True)), cutoff=cutoff
    )
    pd.testing.assert_frame_equal(before, after)
