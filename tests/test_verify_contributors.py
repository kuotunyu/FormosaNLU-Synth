from __future__ import annotations

import pytest

from scripts.verify_contributors import (
    LEGACY_COMMITS,
    CommitIdentity,
    audit_history,
    parse_git_log,
)


def _record(**overrides: str) -> CommitIdentity:
    values = {
        "commit": "a" * 40,
        "author_name": "kuotunyu",
        "author_email": "61350295+kuotunyu@users.noreply.github.com",
        "committer_name": "kuotunyu",
        "committer_email": "61350295+kuotunyu@users.noreply.github.com",
        "body": "M8: safe commit",
    }
    values.update(overrides)
    return CommitIdentity(**values)


def test_parse_and_audit_current_identity() -> None:
    record = _record()
    raw = "\x1f".join(
        [
            record.commit,
            record.author_name,
            record.author_email,
            record.committer_name,
            record.committer_email,
            record.body,
        ]
    )
    assert parse_git_log(raw + "\x1e") == [record]
    assert audit_history([record]) == []


def test_audit_rejects_other_identity_and_coauthor_trailer() -> None:
    errors = audit_history(
        [
            _record(
                author_name="someone-else",
                committer_name="someone-else",
                committer_email="other@example.com",
                body="M8: unsafe\n\nCo-Authored-By: Other <other@example.com>",
            )
        ]
    )
    assert any("unexpected author name" in error for error in errors)
    assert any("unexpected committer name" in error for error in errors)
    assert any("unexpected committer email" in error for error in errors)
    assert any("co-author trailer" in error for error in errors)


def test_audit_accepts_github_as_platform_committer_for_maintainer_authored_commit() -> None:
    errors = audit_history(
        [
            _record(
                committer_name="GitHub",
                committer_email="noreply@github.com",
            )
        ]
    )

    assert errors == []


@pytest.mark.parametrize("commit", sorted(LEGACY_COMMITS))
def test_audit_skips_only_the_email_checks_for_legacy_commits(commit: str) -> None:
    emails = {"author_email": "old@example.com", "committer_email": "old@example.com"}

    assert audit_history([_record(commit=commit, **emails)]) == []

    errors = audit_history(
        [
            _record(
                commit=commit,
                author_name="someone-else",
                committer_name="someone-else",
                body="unsafe\n\nCo-Authored-By: Other <other@example.com>",
                **emails,
            )
        ]
    )
    assert any("unexpected author name" in error for error in errors)
    assert any("unexpected committer name" in error for error in errors)
    assert any("co-author trailer" in error for error in errors)


def test_audit_rejects_the_same_email_on_any_other_commit() -> None:
    errors = audit_history(
        [_record(author_email="old@example.com", committer_email="old@example.com")]
    )

    assert any("unexpected author email" in error for error in errors)
    assert any("unexpected committer email" in error for error in errors)


def test_unset_local_config_returns_none_instead_of_raising(monkeypatch) -> None:
    """A fresh clone has no repo-local identity; that is an answer, not a crash.

    `git config --local --get` exits 1 when the key is unset, and treating that
    as an exception made the audit traceback for every third party.
    """
    import subprocess

    import scripts.verify_contributors as module

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a[0], 1, "", "not set"),
    )

    assert module._git_optional("config", "--local", "user.name") is None


def test_present_local_config_is_returned_stripped(monkeypatch) -> None:
    import subprocess

    import scripts.verify_contributors as module

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a[0], 0, "kuotunyu\n", ""),
    )

    assert module._git_optional("config", "--local", "user.name") == "kuotunyu"


def test_load_history_can_target_the_pr_head_instead_of_the_synthetic_merge(
    monkeypatch,
) -> None:
    import scripts.verify_contributors as module

    record = _record()
    raw = "\x1f".join(
        [
            record.commit,
            record.author_name,
            record.author_email,
            record.committer_name,
            record.committer_email,
            record.body,
        ]
    ) + "\x1e"
    captured: list[tuple[str, ...]] = []

    def fake_git(*args: str) -> str:
        captured.append(args)
        return raw

    monkeypatch.setattr(module, "_git", fake_git)

    assert module.load_history("pr-head-sha") == [record]
    assert captured == [
        (
            "log",
            "pr-head-sha",
            "--format=%H%x1f%an%x1f%ae%x1f%cn%x1f%ce%x1f%B%x1e",
        )
    ]
