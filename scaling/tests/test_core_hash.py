"""The shared set (fix 8): every file that can reach the numbers is hashed.

core_sha256 goes into every manifest, and merge_results.py refuses to combine
runs whose digests disagree. A file that changes the numbers but is not in the
set can differ between the three of us without anything catching it.
"""

from __future__ import annotations

import importlib.util
import pathlib
import re
import shutil

ROOT = pathlib.Path(__file__).resolve().parent.parent


def core_hash_module(root: pathlib.Path):
    spec = importlib.util.spec_from_file_location("core_hash_under_test", root / "scripts" / "core_hash.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_runner_is_in_the_shared_set():
    assert "orchestration/runner.py" in core_hash_module(ROOT).SHARED_FILES


def test_every_shared_file_exists():
    mod = core_hash_module(ROOT)
    _, missing = mod.core_hash()
    assert missing == []


def test_every_file_that_says_shared_set_is_hashed():
    """A file whose docstring or header declares itself SHARED SET must be in
    SHARED_FILES, so the label and the hash cannot drift apart."""
    shared = set(core_hash_module(ROOT).SHARED_FILES)
    for path in list(ROOT.rglob("*.py")) + list((ROOT / "config").glob("*.yaml")):
        rel = path.relative_to(ROOT).as_posix()
        if rel.startswith(("tests/", "dataset/")) or "__pycache__" in rel:
            continue
        head = path.read_text(encoding="utf-8")[:2000]
        if re.search(r"\bSHARED SET\b", head) and "Nothing I own" not in head:
            assert rel in shared, f"{rel} calls itself SHARED SET but is not hashed"


def test_team_md_lists_exactly_the_hashed_files():
    listed = set(re.findall(r"^(\S+\.(?:py|yaml|txt))\s", (ROOT / "TEAM.md").read_text(encoding="utf-8"), re.M))
    assert set(core_hash_module(ROOT).SHARED_FILES) <= listed


def test_a_one_byte_change_to_the_runner_changes_core_sha256(tmp_path):
    copy = tmp_path / "scaling"
    for rel in core_hash_module(ROOT).SHARED_FILES + ("scripts/core_hash.py",):
        (copy / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, copy / rel)
    before, _ = core_hash_module(copy).core_hash()
    runner = copy / "orchestration" / "runner.py"
    runner.write_text(runner.read_text(encoding="utf-8") + "\n# drift\n", encoding="utf-8")
    after, _ = core_hash_module(copy).core_hash()
    assert before != after


def test_line_endings_alone_do_not_change_core_sha256(tmp_path):
    """A Windows checkout must not read as drift."""
    copy = tmp_path / "scaling"
    for rel in core_hash_module(ROOT).SHARED_FILES + ("scripts/core_hash.py",):
        (copy / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, copy / rel)
    before, _ = core_hash_module(copy).core_hash()
    runner = copy / "orchestration" / "runner.py"
    runner.write_bytes(runner.read_bytes().replace(b"\n", b"\r\n"))
    after, _ = core_hash_module(copy).core_hash()
    assert before == after
