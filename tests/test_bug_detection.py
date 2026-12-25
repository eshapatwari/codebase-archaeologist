import pandas as pd

from backend.analysis.bug_detection import calculate_bug_fix_frequency, detect_bug_fix_commits


def make_bug_commits():
    return pd.DataFrame(
        [
            ["r", "c1", "A", "2026-01-01T00:00:00Z", "src/a.py", "Fix crash on startup"],
            ["r", "c2", "A", "2026-02-01T00:00:00Z", "src/a.py", "fix docs typo"],
            ["r", "c3", "B", "2026-03-01T00:00:00Z", "src/a.py", "BUG: handle bad input"],
            ["r", "c4", "B", "2026-03-02T00:00:00Z", "src/b.py", None],
            ["r", "c5", "B", "2026-03-03T00:00:00Z", "src/b.py", "PREFIX cleanup"],
        ],
        columns=["repository", "commit_hash", "author", "committer_date", "file_path", "message"],
    ).assign(added_lines=1, deleted_lines=1)


def test_true_false_positive_and_empty_message_handling():
    detected = detect_bug_fix_commits(make_bug_commits())
    assert detected.loc[0, "is_potential_bug_fix"] == True
    assert detected.loc[2, "is_potential_bug_fix"] == True
    assert detected.loc[1, "is_potential_bug_fix"] == False
    assert detected.loc[3, "is_potential_bug_fix"] == False
    assert detected.loc[4, "is_potential_bug_fix"] == False


def test_case_insensitive_matching_and_confidence_levels():
    detected = detect_bug_fix_commits(make_bug_commits())
    assert detected.loc[0, "bug_fix_confidence"] == "high"
    assert detected.loc[2, "bug_fix_confidence"] == "high"
    assert detected.loc[1, "bug_fix_confidence"] == "low"
    assert detected.loc[0, "bug_fix_reason"]


def test_file_level_bug_fix_frequency_uses_distinct_commits():
    frequency = calculate_bug_fix_frequency(make_bug_commits())
    file_a = frequency[frequency["file_path"] == "src/a.py"].iloc[0]
    assert file_a["bug_fix_count"] == 2
    assert file_a["total_commit_count"] == 3
    assert file_a["bug_fix_frequency"] == round(2 / 3, 4)


def test_action_keyword_gets_medium_confidence_and_cutoff_can_be_empty():
    data = make_bug_commits()
    data.loc[0, "message"] = "repair parser behavior"
    detected = detect_bug_fix_commits(data)
    assert detected.loc[0, "bug_fix_confidence"] == "medium"
    try:
        detect_bug_fix_commits(data, cutoff="2020-01-01T00:00:00Z")
    except ValueError as error:
        assert "No records available" in str(error)
    else:
        raise AssertionError("Expected an empty historical cutoff to fail")

