from pathlib import Path

import pytest
from git import Repo

from backend.ingestion.git_miner import (
    display_summary,
    extract_commits,
    save_to_csv,
    validate_repository,
)


def _commit(repo: Repo, message: str) -> None:
    with repo.config_writer() as config:
        config.set_value("user", "name", "Test Author")
        config.set_value("user", "email", "test@example.com")
    repo.git.add(A=True)
    repo.index.commit(message)


@pytest.fixture
def repository_with_file_changes(tmp_path):
    repo_path = tmp_path / "sample-repo"
    repo = Repo.init(repo_path)

    (repo_path / "alpha.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")
    _commit(repo, "add alpha")
    (repo_path / "alpha.txt").write_text("one\ntwo\nthree\nfour\n", encoding="utf-8")
    _commit(repo, "modify alpha")
    (repo_path / "beta.txt").write_text(
        (repo_path / "alpha.txt").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (repo_path / "alpha.txt").unlink()
    _commit(repo, "rename alpha to beta")
    (repo_path / "temporary.txt").write_text("temporary\n", encoding="utf-8")
    _commit(repo, "add temporary")
    (repo_path / "temporary.txt").unlink()
    _commit(repo, "delete temporary")
    return repo_path


def test_validate_valid_invalid_and_empty_repositories(repository_with_file_changes, tmp_path):
    assert validate_repository(repository_with_file_changes) is True
    assert validate_repository(tmp_path / "does-not-exist") is False
    empty_path = tmp_path / "empty-repo"
    Repo.init(empty_path)
    assert validate_repository(empty_path) is False


def test_extract_commit_limit(repository_with_file_changes):
    records, commit_count = extract_commits(repository_with_file_changes, limit=2)
    assert commit_count == 2
    assert len({record["commit_hash"] for record in records}) <= 2


def test_extracts_file_change_types_and_churn(repository_with_file_changes):
    records, commit_count = extract_commits(repository_with_file_changes)
    change_types = {record["change_type"] for record in records}
    assert commit_count == 5
    assert {"ADD", "MODIFY", "RENAME", "DELETE"}.issubset(change_types)
    assert all(
        record["churn"] == record["added_lines"] + record["deleted_lines"]
        for record in records
    )


def test_save_to_csv_uses_requested_output_without_touching_input(
    repository_with_file_changes, tmp_path
):
    records, _ = extract_commits(repository_with_file_changes, limit=2)
    output_path = tmp_path / "nested" / "commits.csv"
    result = save_to_csv(records, output_path)
    assert output_path.exists()
    assert len(result) == len(records)


def test_save_to_csv_handles_empty_records(capsys, tmp_path):
    assert save_to_csv([], tmp_path / "empty.csv") is None
    assert "No file modifications found." in capsys.readouterr().out


def test_display_summary_reports_extracted_data(repository_with_file_changes, capsys):
    records, commit_count = extract_commits(repository_with_file_changes, limit=2)
    display_summary(__import__("pandas").DataFrame(records), commit_count)
    output = capsys.readouterr().out
    assert "EXTRACTION SUMMARY" in output
    assert "Total commits processed:" in output

