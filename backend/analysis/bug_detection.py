"""Heuristic detection of bug-fix commits and file-level bug history."""

import re
from pathlib import Path

import pandas as pd

from backend.analysis.historical_features import preprocess_data


# Word boundaries avoid matching words such as ``prefix`` or ``fixture``.
BUG_FIX_PATTERN = re.compile(
    r"\b(?:bug|defect|regression|vulnerability|security issue|"
    r"fix(?:es|ed|ing)?|hotfix|patch(?:es|ed|ing)?|"
    r"resolv(?:e|es|ed|ing)|repair(?:s|ed|ing)?|"
    r"correct(?:s|ed|ing)?)\b",
    re.IGNORECASE,
)

EXPLICIT_BUG_PATTERN = re.compile(
    r"\b(?:bug|defect|regression|vulnerability|security issue|"
    r"crash|exception|error)\b",
    re.IGNORECASE,
)

# These phrases are commonly maintenance/documentation changes rather than
# evidence of a production bug. They are retained for auditability but do not
# count as potential bug fixes by themselves.
FALSE_POSITIVE_PATTERN = re.compile(
    r"\b(?:fix(?:es|ed|ing)?\s+(?:a\s+)?(?:typo|link|doc|docs|"
    r"documentation|example|formatting|whitespace)|"
    r"update\s+(?:docs|documentation|examples?)|"
    r"prefix|fixture|fixed[- ]width)\b",
    re.IGNORECASE,
)


def _prepare_data(df: pd.DataFrame, cutoff=None) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Preprocess data and return only records available at ``cutoff``."""

    input_data = df.copy()
    for column in ("message", "file_path"):
        if column in input_data:
            input_data[column] = input_data[column].fillna("")

    prepared = preprocess_data(input_data)
    reference_date = (
        prepared["committer_date"].max()
        if cutoff is None
        else pd.to_datetime(cutoff, utc=True)
    )
    prepared = prepared[prepared["committer_date"] <= reference_date].copy()

    if prepared.empty:
        raise ValueError("No records available before cutoff date.")

    return prepared, reference_date


def _classify_message(message) -> tuple[bool, str, str]:
    """Classify one commit message as a potential bug fix."""

    text = "" if pd.isna(message) else str(message).strip()
    bug_match = BUG_FIX_PATTERN.search(text)
    explicit_match = EXPLICIT_BUG_PATTERN.search(text)
    false_positive_match = FALSE_POSITIVE_PATTERN.search(text)

    if not bug_match:
        return False, "low", "No bug-fix keyword detected"

    if false_positive_match and not explicit_match:
        return False, "low", "Likely documentation or maintenance false positive"

    if explicit_match:
        return True, "high", "Explicit bug, defect, regression, error, or security term"

    return True, "medium", "Bug-fix action keyword detected"


def detect_bug_fix_commits(df: pd.DataFrame, cutoff=None) -> pd.DataFrame:
    """Add heuristic bug-fix labels and confidence to preprocessed commit data."""

    prepared, reference_date = _prepare_data(df, cutoff)
    messages = prepared["message"].fillna("")
    classifications = messages.map(_classify_message)

    prepared[["is_potential_bug_fix", "bug_fix_confidence", "bug_fix_reason"]] = (
        pd.DataFrame(classifications.tolist(), index=prepared.index)
    )
    prepared["snapshot_date"] = reference_date
    return prepared.reset_index(drop=True)


def calculate_bug_fix_frequency(df: pd.DataFrame, cutoff=None) -> pd.DataFrame:
    """Calculate historical bug-fix frequency for every repository file."""

    detected = detect_bug_fix_commits(df, cutoff=cutoff)
    group_columns = ["repository", "file_path"]

    summary = (
        detected.groupby(group_columns)
        .agg(
            total_commit_count=("commit_hash", "nunique"),
            bug_fix_count=("commit_hash", lambda values: values[
                detected.loc[values.index, "is_potential_bug_fix"]
            ].nunique()),
            last_bug_fix=("committer_date", lambda values: values[
                detected.loc[values.index, "is_potential_bug_fix"]
            ].max()),
        )
        .reset_index()
    )

    summary["bug_fix_frequency"] = (
        summary["bug_fix_count"] / summary["total_commit_count"]
    ).round(4)
    summary["last_bug_fix"] = summary["last_bug_fix"].fillna("")
    summary["snapshot_date"] = detected["snapshot_date"].iloc[0]
    return summary.sort_values(
        by=["bug_fix_frequency", "bug_fix_count"],
        ascending=False,
    ).reset_index(drop=True)


def save_bug_detection_results(detected: pd.DataFrame, output_path) -> None:
    """Save commit-level bug detection results to CSV."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    detected.to_csv(output_path, index=False, encoding="utf-8-sig")


def save_bug_fix_frequency(frequency: pd.DataFrame, output_path) -> None:
    """Save file-level bug-fix frequency results to CSV."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frequency.to_csv(output_path, index=False, encoding="utf-8-sig")


def main() -> None:  # pragma: no cover
    """Generate the two Day 6 bug-analysis CSV files."""

    project_root = Path(__file__).resolve().parents[2]
    commits_path = project_root / "data" / "commits.csv"
    commits = pd.read_csv(commits_path, keep_default_na=False)

    detected = detect_bug_fix_commits(commits)
    frequency = calculate_bug_fix_frequency(commits)

    save_bug_detection_results(
        detected,
        project_root / "data" / "bug_detection.csv",
    )
    save_bug_fix_frequency(
        frequency,
        project_root / "data" / "bug_fix_frequency.csv",
    )


if __name__ == "__main__":
    main()
