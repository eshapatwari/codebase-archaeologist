import pandas as pd
from pathlib import Path


def check_dataset():

    project_root = Path(__file__).resolve().parents[1]

    file_path = project_root / "data" / "commits.csv"

    if not file_path.exists():
        print("Dataset not found.")
        return

    df = pd.read_csv(file_path, keep_default_na=False)

    print("\nFirst 5 Records:")
    print(df.head())

    print("\nDataset Shape:")
    print(df.shape)

    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nDataset Information:")
    df.info()

    print("\nEmpty Values:")
    print(df.eq("").sum())

    print("\nDuplicate Records:")
    print(df.duplicated().sum())

    print("\nStatistical Summary:")
    print(df.describe())

    print("\nChecking Code Churn:")

    correct_churn = (
        df["added_lines"] + df["deleted_lines"]
        == df["churn"]
    )

    print("Incorrect churn records:", (~correct_churn).sum())

    print("\nMissing File Paths:")
    print((df["file_path"] == "").sum())

    print("\nUnique Commits With File Changes:")
    print(df["commit_hash"].nunique())

    print("\nTop 10 Contributors:")
    print(
        df.drop_duplicates("commit_hash")["author"]
        .value_counts()
        .head(10)
    )

    print("\nTop 10 Modified Files:")
    print(df["file_path"].value_counts().head(10))

    print("\nDataset verification completed.")


if __name__ == "__main__":
    check_dataset()