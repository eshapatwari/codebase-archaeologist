"""Historical contributor ownership and knowledge concentration analysis."""

from pathlib import Path

import pandas as pd

from backend.analysis.historical_features import preprocess_data


def _prepare_data(df: pd.DataFrame, cutoff=None) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Preprocess data and return only records available at ``cutoff``."""

    input_data = df.copy()
    for column in ("author", "file_path"):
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

    prepared["author"] = prepared["author"].fillna("").replace("", "Unknown")
    return prepared, reference_date


def _ownership_counts(data: pd.DataFrame) -> pd.DataFrame:
    """Count distinct commits per file and contributor."""

    return (
        data.groupby(["repository", "file_path", "author"])["commit_hash"]
        .nunique()
        .reset_index(name="contributor_commit_count")
    )


def _summarize_file(
    file_data: pd.DataFrame,
    recent_data: pd.DataFrame,
    reference_date: pd.Timestamp,
) -> dict:
    """Build ownership metrics for one repository/file pair."""

    total_commits = file_data["commit_hash"].nunique()
    counts = _ownership_counts(file_data).sort_values(
        "contributor_commit_count", ascending=False
    )
    counts["ownership_share"] = counts["contributor_commit_count"] / total_commits

    recent_counts = _ownership_counts(recent_data)
    recent_primary_share = 0.0
    recent_primary_contributor = ""
    recent_commit_count = 0
    if not recent_counts.empty:
        recent_total = recent_data["commit_hash"].nunique()
        recent_counts = recent_counts.sort_values(
            "contributor_commit_count", ascending=False
        )
        recent_primary_contributor = recent_counts.iloc[0]["author"]
        recent_primary_share = (
            recent_counts.iloc[0]["contributor_commit_count"] / recent_total
        )
        recent_commit_count = recent_total

    primary = counts.iloc[0]
    secondary = counts.iloc[1] if len(counts) > 1 else None

    return {
        "repository": file_data["repository"].iloc[0],
        "file_path": file_data["file_path"].iloc[0],
        "total_commit_count": int(total_commits),
        "contributor_count": int(len(counts)),
        "primary_contributor": primary["author"],
        "primary_ownership_percentage": round(primary["ownership_share"] * 100, 2),
        "secondary_contributor": "" if secondary is None else secondary["author"],
        "secondary_ownership_percentage": (
            0.0 if secondary is None else round(secondary["ownership_share"] * 100, 2)
        ),
        "knowledge_concentration_hhi": round(
            (counts["ownership_share"] ** 2).sum(), 4
        ),
        "recent_commit_count_90d": int(recent_commit_count),
        "recent_primary_contributor_90d": recent_primary_contributor,
        "recent_primary_ownership_90d": round(recent_primary_share * 100, 2),
        "snapshot_date": reference_date,
    }


def calculate_ownership(df: pd.DataFrame, cutoff=None) -> pd.DataFrame:
    """Calculate file ownership and HHI using distinct historical commits."""

    prepared, reference_date = _prepare_data(df, cutoff)
    recent_start = reference_date - pd.Timedelta(days=90)
    recent_data = prepared[prepared["committer_date"] > recent_start]

    rows = []
    for (repository, file_path), file_data in prepared.groupby(
        ["repository", "file_path"]
    ):
        file_recent = recent_data[
            (recent_data["repository"] == repository)
            & (recent_data["file_path"] == file_path)
        ]
        rows.append(_summarize_file(file_data, file_recent, reference_date))

    if not rows:
        raise ValueError("No files available for ownership analysis.")

    return pd.DataFrame(rows).sort_values(
        by=["knowledge_concentration_hhi", "primary_ownership_percentage"],
        ascending=False,
    ).reset_index(drop=True)


def save_ownership_results(ownership: pd.DataFrame, output_path) -> None:
    """Save ownership results to CSV."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ownership.to_csv(output_path, index=False, encoding="utf-8-sig")


def main() -> None:  # pragma: no cover
    """Generate the Day 6 ownership CSV file."""

    project_root = Path(__file__).resolve().parents[2]
    commits = pd.read_csv(
        project_root / "data" / "commits.csv",
        keep_default_na=False,
    )
    ownership = calculate_ownership(commits)
    save_ownership_results(ownership, project_root / "data" / "ownership.csv")


if __name__ == "__main__":
    main()
