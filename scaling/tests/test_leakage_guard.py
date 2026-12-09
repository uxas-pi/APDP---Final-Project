"""
The leakage guard, in two layers (PIPELINE_SPEC.md, Stage 0).

Behavioural -- what matters: the real loader, pointed at a temp directory,
refuses every way of reaching outside the context directory and loads a valid
id. Static -- belt and braces: no module under agents/, topologies/ or
orchestration/ imports the scoring side or names the answer directories, and
no module imports both loaders. With the allowlist this passes with no
exemptions.
"""

from __future__ import annotations

import ast
import json
import pathlib
import re

import pytest

from agents import loader
from agents.loader import ContextLoadError, load_context
from tests.mocks import mock_context, mock_context_record

ROOT = pathlib.Path(__file__).resolve().parent.parent


@pytest.fixture
def ctx_dir(tmp_path, monkeypatch):
    """A temp 'dataset/context' with one valid paper, and decoy directories
    beside it holding things an agent must never reach."""
    base = tmp_path / "dataset"
    ctx = base / "context"
    ctx.mkdir(parents=True)
    (ctx / "PMC1.json").write_text(json.dumps(mock_context_record("PMC1")), encoding="utf-8")
    for decoy in ("keys", "answers"):
        (base / decoy).mkdir()
        (base / decoy / "PMC1.json").write_text(
            json.dumps({"paper_id": "PMC1", "slots": {"primary_finding": "SECRET"}}), encoding="utf-8")
    monkeypatch.setattr(loader, "CONTEXT_DIR", ctx.resolve())
    return ctx


# ------------------------------------------------------------- behavioural

def test_valid_id_loads(ctx_dir):
    c = load_context("PMC1")
    assert c.paper_id == "PMC1"
    assert set(c.sections) == {"introduction", "methods"}
    assert c.category == "in_vivo" and c.year == 2025
    assert c.word_count == sum(len(t.split()) for t in c.sections.values()) > 0


@pytest.mark.parametrize("bad", [
    "../keys/PMC1", "../answers/PMC1", "..", ".", "../../etc/passwd",
    "keys/PMC1", "a/b", "/etc/passwd", "PMC1/../../keys/PMC1", "..\\keys\\PMC1",
    "", " ", "PMC1\x00", "PMC1.json", "PMC1 ", "%2e%2e/keys/PMC1", "~/PMC1",
])
def test_traversal_and_malformed_ids_raise(ctx_dir, bad):
    with pytest.raises(ContextLoadError):
        load_context(bad)


@pytest.mark.parametrize("bad", [None, 1, b"PMC1", ["PMC1"]])
def test_non_string_ids_raise(ctx_dir, bad):
    with pytest.raises(ContextLoadError):
        load_context(bad)


def test_error_is_a_value_error(ctx_dir):
    with pytest.raises(ValueError):
        load_context("../keys/PMC1")


def test_missing_file_raises(ctx_dir):
    with pytest.raises(ContextLoadError):
        load_context("PMC404")


def test_symlink_out_of_context_dir_is_refused(ctx_dir):
    target = ctx_dir.parent / "answers" / "PMC1.json"
    try:
        (ctx_dir / "PMC2.json").symlink_to(target)
    except (OSError, NotImplementedError):
        # Windows without Developer Mode may not create symlinks. The guard is
        # still covered by the traversal tests; Mac, Linux and the cluster run this.
        pytest.skip("cannot create symlinks on this machine")
    with pytest.raises(ContextLoadError):
        load_context("PMC2")


def test_a_context_dir_that_is_itself_a_link_works_and_still_guards(tmp_path, monkeypatch):
    """Teammates point scaling/dataset/context at the repo's dataset/context with a
    link or junction. Loading through it must work, and the guard must still hold."""
    real = tmp_path / "repo" / "dataset" / "context"
    real.mkdir(parents=True)
    (real / "PMC1.json").write_text(json.dumps(mock_context_record("PMC1")), encoding="utf-8")
    (real.parent / "answers").mkdir()
    (real.parent / "answers" / "PMC1.json").write_text('{"slots": {}}', encoding="utf-8")
    link_parent = tmp_path / "repo" / "scaling" / "dataset"
    link_parent.mkdir(parents=True)
    link = link_parent / "context"
    try:
        link.symlink_to(real, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("cannot create symlinks on this machine")
    monkeypatch.setattr(loader, "CONTEXT_DIR", link.resolve())   # what the module does at import
    assert load_context("PMC1").paper_id == "PMC1"
    for bad in ("../answers/PMC1", "..", "../../scaling/dataset/context/PMC1"):
        with pytest.raises(ContextLoadError):
            load_context(bad)


def test_context_dir_itself_is_never_the_answers_dir():
    assert loader.CONTEXT_DIR.name == "context"
    assert loader.CONTEXT_DIR.parent.name == "dataset"


def _write(ctx_dir, pid, rec):
    (ctx_dir / f"{pid}.json").write_text(json.dumps(rec), encoding="utf-8")


def test_file_with_an_answer_section_is_rejected(ctx_dir):
    rec = mock_context_record("PMC3")
    rec["sections"]["results"] = "the drug reduced weight by 10%"
    _write(ctx_dir, "PMC3", rec)
    with pytest.raises(ContextLoadError):
        load_context("PMC3")


def test_file_with_extra_top_level_key_is_rejected(ctx_dir):
    rec = mock_context_record("PMC3")
    rec["source_sections"] = {"results": "leak"}
    _write(ctx_dir, "PMC3", rec)
    with pytest.raises(ContextLoadError):
        load_context("PMC3")


def test_file_with_answer_slots_is_rejected(ctx_dir):
    _write(ctx_dir, "PMC3", {"paper_id": "PMC3", "slots": {"primary_finding": "x"}})
    with pytest.raises(ContextLoadError):
        load_context("PMC3")


def test_mismatched_paper_id_inside_file_is_rejected(ctx_dir):
    _write(ctx_dir, "PMC3", mock_context_record("PMC999"))
    with pytest.raises(ContextLoadError):
        load_context("PMC3")


def test_bad_json_is_rejected(ctx_dir):
    (ctx_dir / "PMC3.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ContextLoadError):
        load_context("PMC3")


def test_unknown_category_is_rejected(ctx_dir):
    _write(ctx_dir, "PMC3", mock_context_record("PMC3", category="answers"))
    with pytest.raises(ContextLoadError):
        load_context("PMC3")


def test_loaded_context_matches_the_mock(ctx_dir):
    assert load_context("PMC1") == mock_context("PMC1")


def test_summary_fields_are_loaded(ctx_dir):
    c = load_context("PMC1")
    assert c.stated_objective == "To test compound X in mice."
    assert c.experimental_units == "Adult mice, randomised, eight weeks."
    assert c.measurements_taken == ("Body weight", "Fasting glucose", "OGTT")


def test_null_summary_fields_load_as_empty(ctx_dir):
    rec = mock_context_record("PMC3")
    rec.update(stated_objective=None, experimental_units=None, measurements_taken=None)
    _write(ctx_dir, "PMC3", rec)
    c = load_context("PMC3")
    assert (c.stated_objective, c.experimental_units, c.measurements_taken) == (None, None, ())


@pytest.mark.parametrize("field,bad", [
    ("stated_objective", 5), ("experimental_units", ["a"]),
    ("measurements_taken", "Body weight"), ("measurements_taken", [1, 2]),
])
def test_wrongly_typed_summary_fields_are_rejected(ctx_dir, field, bad):
    rec = mock_context_record("PMC3")
    rec[field] = bad
    _write(ctx_dir, "PMC3", rec)
    with pytest.raises(ContextLoadError):
        load_context("PMC3")


def test_prompt_text_is_deterministic(ctx_dir):
    assert load_context("PMC1").as_prompt_text() == load_context("PMC1").as_prompt_text()


# ------------------------------------------------------------------ static

AGENT_SIDE = ("agents", "topologies", "orchestration")
FORBIDDEN_LITERALS = re.compile(r"dataset/keys|dataset/answers|dataset\\keys|dataset\\answers")


def _modules(*dirs):
    for d in dirs:
        base = ROOT / d
        if base.is_dir():
            yield from sorted(p for p in base.rglob("*.py") if "__pycache__" not in p.parts)


def _imports(path: pathlib.Path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            names.add(base)
            names.update(f"{base}.{a.name}" if base else a.name for a in node.names)
    return names


def test_agent_side_modules_do_not_import_scoring():
    for p in _modules(*AGENT_SIDE):
        bad = [n for n in _imports(p) if n == "scoring" or n.startswith("scoring.")]
        assert not bad, f"{p.relative_to(ROOT)} imports {bad}"


def test_agent_side_modules_do_not_name_the_answer_directories():
    for p in _modules(*AGENT_SIDE):
        text = p.read_text(encoding="utf-8")
        assert not FORBIDDEN_LITERALS.search(text), f"{p.relative_to(ROOT)} names a key/answer directory"


def test_scoring_does_not_import_the_agent_side():
    for p in _modules("scoring"):
        bad = [n for n in _imports(p)
               if n.split(".")[0] in {"agents", "topologies", "orchestration"}]
        assert not bad, f"{p.relative_to(ROOT)} imports {bad}"


def test_no_module_imports_both_loaders():
    for p in _modules(*AGENT_SIDE, "scoring", "scripts", "metrics"):
        names = _imports(p)
        has_agent = any(n == "agents.loader" or n.startswith("agents.loader.") for n in names)
        has_score = any(n == "scoring.loader" or n.startswith("scoring.loader.") for n in names)
        assert not (has_agent and has_score), f"{p.relative_to(ROOT)} imports both loaders"


def test_loader_has_the_allowlist_check():
    src = (ROOT / "agents" / "loader.py").read_text(encoding="utf-8")
    assert "is_relative_to(CONTEXT_DIR)" in src
