"""What must never appear in files that are published."""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {
    ".py", ".md", ".toml", ".yml", ".yaml", ".json", ".js", ".html", ".css", ".txt",
    ".lock", ".cfg", "", ".gitignore", ".dockerignore", ".gitkeep",
}  # fmt: skip
SERIALISED = {".joblib", ".pkl", ".pickle", ".db", ".sqlite", ".sqlite3", ".log", ".env", ".pem"}
LIMIT = 300_000


def _tracked() -> list[Path]:
    try:
        out = subprocess.run(
            ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a Git checkout")
    return [ROOT / name for name in out if (ROOT / name).is_file()]


# Built from pieces so this file does not contain what it looks for.
FORBIDDEN = {
    "personal or windows paths": re.compile(
        r"[A-Za-z]:[\\/](?:Users|Documents and Settings)\b|/Users/[a-z]|/home/[a-z]", re.I
    ),
    # One exception: the account-level hostname of the published demo, chosen by the owner.
    "a windows account name": re.compile("dc" + "sga" + r"(?!ndrade\.workers\.dev\b)", re.I),
    "an email address": re.compile(
        r"[\w.+-]+@(?!users\.noreply\.github\.com|anthropic\.com)[\w-]+\.\w+"
    ),
    "a token or key": re.compile(
        r"gh[pousr]_[A-Za-z0-9]{20,}|github_"
        "pat_|AKIA[0-9A-Z]{12,}|sk-[A-Za-z0-9]{20,}"
        r"|-----BEGIN [A-Z ]*PRIVATE KEY-----|xox[bap]-"
    ),
}


def test_no_serialised_models_databases_logs_or_large_files_are_tracked():
    for path in _tracked():
        assert path.suffix.lower() not in SERIALISED, path
        assert path.stat().st_size <= LIMIT, (path, path.stat().st_size)


@pytest.mark.parametrize("label", sorted(FORBIDDEN))
def test_no_tracked_text_file_contains(label):
    pattern = FORBIDDEN[label]
    for path in _tracked():
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        match = pattern.search(text)
        assert match is None, (path.relative_to(ROOT), label, match and match.group(0)[:20])


def test_account_name_exception_is_only_the_published_demo_hostname():
    pattern = FORBIDDEN["a windows account name"]
    name = "dc" + "sga"
    assert pattern.search(name)
    assert pattern.search("a-folder-of-" + name)
    assert pattern.search(f"https://{name}ndrade.example.com")
    assert not pattern.search(f"https://ml-production-lab.{name}ndrade.workers.dev")
