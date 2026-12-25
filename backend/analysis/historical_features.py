import pandas as pd
from pathlib import Path


# 1. Load the dataset
def load_data(file_path):

    if not file_path.exists():
        raise FileNotFoundError("commits.csv not found.")

    df = pd.read_csv(
        file_path,
        keep_default_na=False
    )

    if df.empty:
        raise ValueError("Dataset is empty.")

    print("Dataset loaded successfully.")
    print("Total records:", len(df))

    return df


# 2. Clean and preprocess the dataset
def preprocess_data(df):

    df = df.copy()

    required_columns = [
        "repository",
        "commit_hash",
        "author",
        "committer_date",
        "file_path",
        "added_lines",
        "deleted_lines"
    ]

    for column in required_columns:

        if column not in df.columns:
            raise ValueError(f"Missing column: {column}")

    # Remove identical duplicate records
    df = df.drop_duplicates().copy()

    # Remove empty file paths
    df = df[df["file_path"].str.strip() != ""].copy()

    # Convert dates into UTC datetime format
    df["committer_date"] = pd.to_datetime(
        df["committer_date"],
        utc=True,
        errors="raise"
    )

    # Convert line counts to numeric values
    df["added_lines"] = pd.to_numeric(
        df["added_lines"],
        errors="raise"
    )

    df["deleted_lines"] = pd.to_numeric(
        df["deleted_lines"],
        errors="raise"
    )

    # Calculate code churn
    df["churn"] = (
        df["added_lines"] + df["deleted_lines"]
    )

    if df.empty:
        raise ValueError("No valid records remain.")

    print("Preprocessing completed.")
    print("Valid records:", len(df))

    return df


# 3. Calculate historical features
def calculate_historical_features(df, cutoff=None):

    df = df.copy()

    # Select reference date
    if cutoff is None:
        reference_date = df["committer_date"].max()

    else:
        reference_date = pd.to_datetime(
            cutoff,
            utc=True
        )

        df = df[
            df["committer_date"] <= reference_date
        ].copy()

    if df.empty:
        raise ValueError("No records before cutoff date.")

    group_columns = ["repository", "file_path"]

    # Aggregate data for each file
    features = df.groupby(group_columns).agg(

        commit_count=("commit_hash", "nunique"),

        total_added=("added_lines", "sum"),

        total_deleted=("deleted_lines", "sum"),

        code_churn=("churn", "sum"),

        contributor_count=("author", "nunique"),

        first_change=("committer_date", "min"),

        last_change=("committer_date", "max")

    ).reset_index()

    # Calculate average churn per commit
    features["avg_churn"] = (
        features["code_churn"] /
        features["commit_count"]
    ).round(2)

    # Calculate days since last modification
    features["days_since_last_change"] = (
        reference_date - features["last_change"]
    ).dt.days

    # Calculate observed file age
    features["file_age_days"] = (
        reference_date - features["first_change"]
    ).dt.days

    # Calculate recent commits
    for days in [30, 90]:

        start_date = reference_date - pd.Timedelta(days=days)

        recent_data = df[
            df["committer_date"] > start_date
        ]

        column_name = f"recent_commits_{days}d"

        recent_counts = (
            recent_data.groupby(group_columns)["commit_hash"]
            .nunique()
            .reset_index(name=column_name)
        )

        features = features.merge(
            recent_counts,
            on=group_columns,
            how="left"
        )

        features[column_name] = (
            features[column_name]
            .fillna(0)
            .astype(int)
        )

    # Store snapshot date for future ML training
    features["snapshot_date"] = reference_date

    # Sort files by modification frequency
    features = features.sort_values(
        by="commit_count",
        ascending=False
    ).reset_index(drop=True)

    print("\nFeature engineering completed.")
    print("Reference date:", reference_date)
    print("Total file paths:", len(features))

    return features


# 4. Save historical features
def save_features(features, output_path):

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    features.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nFeatures saved successfully.")
    print("Output:", output_path)


# 5. Display summary
def display_summary(features):

    print("\n========== HISTORICAL ANALYSIS ==========")

    print("\nTotal file paths:", len(features))

    print(
        "Total code churn:",
        features["code_churn"].sum()
    )

    print(
        "Average commits per file:",
        round(features["commit_count"].mean(), 2)
    )

    print(
        "Average contributors per file:",
        round(features["contributor_count"].mean(), 2)
    )

    print("\nTop 10 Most Modified Files:")

    print(
        features[
            ["file_path", "commit_count"]
        ].head(10).to_string(index=False)
    )

    print("\nTop 10 Files With Highest Churn:")

    print(
        features.nlargest(10, "code_churn")[
            ["file_path", "code_churn"]
        ].to_string(index=False)
    )

    print("\nTop 10 Files With Most Contributors:")

    print(
        features.nlargest(10, "contributor_count")[
            ["file_path", "contributor_count"]
        ].to_string(index=False)
    )

    print("\nTop 10 Recently Active Files:")

    print(
        features.nlargest(10, "recent_commits_30d")[
            ["file_path", "recent_commits_30d"]
        ].to_string(index=False)
    )

    print("\n=========================================")


# 6. Validate calculated features
def validate_features(features):

    if features.empty:
        raise ValueError("Feature dataset is empty.")

    if features.isnull().any().any():
        raise ValueError("Missing feature values detected.")

    if features.duplicated(
        subset=["repository", "file_path"]
    ).any():
        raise ValueError("Duplicate file paths detected.")

    if (features["commit_count"] <= 0).any():
        raise ValueError("Invalid commit count.")

    if (features["days_since_last_change"] < 0).any():
        raise ValueError("Negative recency detected.")

    if (features["file_age_days"] < 0).any():
        raise ValueError("Negative file age detected.")

    if (
        features["recent_commits_30d"]
        > features["recent_commits_90d"]
    ).any():
        raise ValueError("Invalid recent commit counts.")

    if (
        features["recent_commits_90d"]
        > features["commit_count"]
    ).any():
        raise ValueError("Recent commits exceed total commits.")

    if (
        features["code_churn"]
        != features["total_added"] + features["total_deleted"]
    ).any():
        raise ValueError("Incorrect churn calculation.")

    print("All feature validation checks passed.")


# 7. Main function
def main():  # pragma: no cover

    project_root = Path(__file__).resolve().parents[2]

    input_path = project_root / "data" / "commits.csv"

    output_path = (
        project_root / "data" / "historical_features.csv"
    )

    try:

        df = load_data(input_path)

        df = preprocess_data(df)

        features = calculate_historical_features(df)

        validate_features(features)

        save_features(features, output_path)

        display_summary(features)

    except FileNotFoundError as e:
        print("File error:", e)

    except ValueError as e:
        print("Data error:", e)

    except PermissionError:
        print("Permission denied. Close the CSV file if open.")


if __name__ == "__main__":
    main()
