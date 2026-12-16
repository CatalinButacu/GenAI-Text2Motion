import json
from pathlib import Path

import pytest
from scripts.maintenance import question_tree as qt

REFERENCES = "- **FlowMDM** - arXiv:2402.15509. [to verify]\n"


def node(**changes) -> dict:
    base = {
        "id": "root",
        "parent": None,
        "q": "Main?",
        "kind": "main",
        "status": "limit",
        "why": "Because.",
    }
    return {**base, **changes}


def test_a_minimal_ledger_has_no_problems():
    assert qt.ledger_problems([node()], REFERENCES) == []


def test_an_open_critical_question_must_say_how_it_resolves():
    problems = qt.node_problems(node(status="next", critical=True))
    assert len(problems) == 3
    assert all("open critical" in problem for problem in problems)


def test_an_answered_question_needs_evidence_and_sources():
    assert qt.node_problems(node(status="answered", evidence=["x"])) == [
        "root: an answered question needs evidence and sources"
    ]


def test_unknown_status_and_kind_are_reported():
    problems = qt.node_problems(node(status="maybe", kind="idea"))
    assert any("status" in problem for problem in problems)
    assert any("kind" in problem for problem in problems)


def test_structure_finds_unknown_links_duplicates_and_extra_roots():
    nodes = [node(), node(id="a", parent="ghost", depends_on=["nope"]), node(id="a", parent=None)]
    problems = qt.structure_problems(nodes)
    assert "a: duplicate id" in problems
    assert any("unknown parent ghost" in problem for problem in problems)
    assert any("depends on unknown nope" in problem for problem in problems)
    assert any("exactly one root" in problem for problem in problems)


def test_a_parent_loop_is_reported():
    nodes = [node(), node(id="a", parent="b"), node(id="b", parent="a")]
    assert "a: parent chain loops" in qt.structure_problems(nodes)


def test_papers_must_be_arxiv_ids_listed_in_the_references():
    nodes = [node(papers=["2402.15509", "2501.00001", "FlowMDM"])]
    problems = qt.paper_problems(nodes, REFERENCES)
    assert problems == [
        f"root: paper 2501.00001 is not in {qt.REFERENCES}",
        "root: paper FlowMDM is not an arXiv id",
    ]


def test_render_page_puts_the_ledger_into_the_template_once():
    page = qt.render_page([node(q="a </script> b")], f"<p>{qt.DATA_MARK}</p>")
    assert page.startswith("<p>const LEDGER = [")
    assert "<\\/script>" in page
    with pytest.raises(ValueError, match="exactly once"):
        qt.render_page([node()], "<p></p>")


def test_build_refuses_a_ledger_with_problems(tmp_path: Path):
    ledger = tmp_path / "ledger.json"
    ledger.write_text(json.dumps({"questions": [node(status="answered")]}), encoding="utf-8")
    references = tmp_path / "refs.md"
    references.write_text(REFERENCES, encoding="utf-8")
    template = tmp_path / "page.html"
    template.write_text(qt.DATA_MARK, encoding="utf-8")
    out = tmp_path / "out.html"
    assert qt.run_build(ledger, references, template, out) == 1
    assert not out.exists()


def test_the_repository_ledger_passes_its_own_check():
    nodes = qt.load_ledger(qt.LEDGER)
    assert qt.ledger_problems(nodes, qt.REFERENCES.read_text(encoding="utf-8")) == []


def test_a_stated_position_must_name_its_alternatives():
    assert qt.node_problems(node(status="stated", position="We hold X.")) == [
        "root: a stated position needs alternatives"
    ]
