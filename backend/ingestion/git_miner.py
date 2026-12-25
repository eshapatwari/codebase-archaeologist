from pydriller import Repository
from git import Repo, InvalidGitRepositoryError, NoSuchPathError
from itertools import islice
from pathlib import Path
import pandas as pd


# 1. Validate the repository
def validate_repository(path):
    try:
        with Repo(path) as repo:
            return not repo.bare and repo.head.is_valid()

    except (InvalidGitRepositoryError, NoSuchPathError):
        return False


# 2. Extract individual file information
def extract_file_data(commit, file):

    file_path = file.new_path or file.old_path

    churn = file.added_lines + file.deleted_lines

    return {
        "repository": commit.project_name,
        "commit_hash": commit.hash,
        "author": commit.author.name,
        "author_date": commit.author_date.isoformat(),
        "committer_date": commit.committer_date.isoformat(),
        "message": commit.msg,
        "filename": file.filename,
        "file_path": file_path,
        "old_path": file.old_path,
        "new_path": file.new_path,
        "added_lines": file.added_lines,
        "deleted_lines": file.deleted_lines,
        "churn": churn,
        "change_type": file.change_type.name,
        "is_merge": commit.merge
    }


# 3. Extract commit history
def extract_commits(path, limit=None):

    data = []
    commit_count = 0

    repo = Repository(str(path), order="reverse")

    commits = repo.traverse_commits()

    if limit is not None:
        commits = islice(commits, limit)

    for commit in commits:

        commit_count += 1

        for file in commit.modified_files:

            record = extract_file_data(commit, file)

            if record["file_path"] is not None:
                data.append(record)

        if commit_count % 100 == 0:
            print(f"Processed {commit_count} commits...")

    return data, commit_count


# 4. Save the extracted data into CSV
def save_to_csv(data, output_path):

    if not data:
        print("No file modifications found.")
        return None

    output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(data)

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\nDataset saved to {output_path}")

    return df


# 5. Display extraction summary
def display_summary(df, commit_count):

    print("\n========== EXTRACTION SUMMARY ==========")

    print("Total commits processed:", commit_count)

    print("Total file modifications:", len(df))

    print("Unique file paths:", df["file_path"].nunique())

    print("Unique author names:", df["author"].nunique())

    print("Total lines added:", df["added_lines"].sum())

    print("Total lines deleted:", df["deleted_lines"].sum())

    print("Total code churn:", df["churn"].sum())

    print("\nChange Types:")
    print(df["change_type"].value_counts())

    print("\nMost Frequently Modified Files:")
    print(df["file_path"].value_counts().head(10))

    print("\n========================================")


# 6. Main function
def main():  # pragma: no cover

    path = input("Enter repository path: ").strip().strip('"')

    if not path:
        print("Repository path cannot be empty.")
        return

    path = Path(path).expanduser().resolve()

    try:

        if not validate_repository(path):
            print("Invalid or empty Git repository.")
            return

        print("\nRepository validated successfully.")

        print("Extracting commit history...\n")

        # Process only 20 commits during testing
        data, commit_count = extract_commits(path, limit=200)

        print("\nExtraction completed.")

        project_root = Path(__file__).resolve().parents[2]

        output_path = project_root / "data" / "commits.csv"

        df = save_to_csv(data, output_path)

        if df is not None:
            display_summary(df, commit_count)

    except PermissionError:
        print("Permission denied. Check the folder or close the CSV file.")

    except OSError as e:
        print("File system error:", e)

    except Exception as e:
        print("Extraction failed:", e)


# Entry point
if __name__ == "__main__":
    main()
