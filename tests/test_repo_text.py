"""Offline: names that must never appear anywhere in the repo, in the app, the README or the code.
They're kept in rot13 here so that this file doesn't contain them either."""
import codecs
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NEVER = [codecs.decode(word, "rot13") for word in ("ivtarfu", "zrqvhz.pbz", "fbyhgvbaf uho")]
NEVER_AT_WORD_START = [codecs.decode(word, "rot13") for word in ("nvfu",)]


def tracked_text_files() -> list[Path]:
    try:
        names = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git isn't available to list the repo's files")
    files = []
    for name in names.splitlines():
        path = ROOT / name
        if path.is_file() and b"\0" not in path.read_bytes()[:4096]:
            files.append(path)
    return files


def test_the_repo_never_names_them():
    found = []
    for path in tracked_text_files():
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
        if any(word in text for word in NEVER) or any(re.search(rf"\b{w}", text) for w in NEVER_AT_WORD_START):
            found.append(path.relative_to(ROOT).as_posix())
    assert found == []
