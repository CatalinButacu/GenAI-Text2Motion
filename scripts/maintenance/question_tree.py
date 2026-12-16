# .\.venv\Scripts\python.exe scripts/maintenance/question_tree.py check   (or: build --out <page.html>)
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

LEDGER = Path("docs/project/question_tree.json")
REFERENCES = Path("docs/project/references.md")
TEMPLATE = Path("scripts/maintenance/question_tree_page.html")
DATA_MARK = "/*QUESTION_TREE_DATA*/"
STATUSES = frozenset(("stated", "answered", "running", "next", "open", "limit"))
OPEN_STATUSES = frozenset(("running", "next", "open"))
KINDS = frozenset(("main", "foundation", "pipeline", "risk", "verdict", "side", "limit"))
REQUIRED = ("id", "q", "kind", "status", "why")
OPEN_CRITICAL_FIELDS = ("resolve_by", "challenge", "next")
STATED_FIELDS = ("position", "alternatives")
ARXIV_ID = re.compile(r"\d{4}\.\d{4,5}")


def load_ledger(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    nodes = data.get("questions")
    if not isinstance(nodes, list) or not nodes:
        raise ValueError(f"{path}: needs a non-empty 'questions' list")
    return nodes


def node_problems(node: dict) -> list[str]:
    name = node.get("id", "<no id>")
    problems = [f"{name}: missing {field}" for field in REQUIRED if not node.get(field)]
    if node.get("status") not in STATUSES:
        problems.append(f"{name}: status must be one of {sorted(STATUSES)}")
    if node.get("kind") not in KINDS:
        problems.append(f"{name}: kind must be one of {sorted(KINDS)}")
    if node.get("critical") and node.get("status") in OPEN_STATUSES:
        problems += [
            f"{name}: an open critical question needs {field}"
            for field in OPEN_CRITICAL_FIELDS
            if not node.get(field)
        ]
    if node.get("status") == "answered" and not (node.get("evidence") and node.get("sources")):
        problems.append(f"{name}: an answered question needs evidence and sources")
    if node.get("status") == "stated":
        problems += [
            f"{name}: a stated position needs {field}"
            for field in STATED_FIELDS
            if not node.get(field)
        ]
    return problems


def parent_chain_has_cycle(start: str, parents: dict[str, str | None]) -> bool:
    seen = set()
    current: str | None = start
    while current is not None:
        if current in seen:
            return True
        seen.add(current)
        current = parents.get(current)
    return False


def structure_problems(nodes: list[dict]) -> list[str]:
    ids = [str(node.get("id", "")) for node in nodes]
    known = set(ids)
    problems = [f"{name}: duplicate id" for name in sorted(known) if ids.count(name) > 1]
    parents: dict[str, str | None] = {str(node.get("id", "")): node.get("parent") for node in nodes}
    roots = [name for name, parent in parents.items() if parent is None]
    if len(roots) != 1:
        problems.append(f"need exactly one root question, found {roots}")
    for node in nodes:
        name = node.get("id")
        if node.get("parent") is not None and node.get("parent") not in known:
            problems.append(f"{name}: unknown parent {node.get('parent')}")
        problems += [
            f"{name}: depends on unknown {other}"
            for other in node.get("depends_on", [])
            if other not in known
        ]
    problems += [
        f"{name}: parent chain loops" for name in parents if parent_chain_has_cycle(name, parents)
    ]
    return problems


def paper_problems(nodes: list[dict], references: str) -> list[str]:
    problems = []
    for node in nodes:
        for paper in node.get("papers", []):
            if not ARXIV_ID.fullmatch(paper):
                problems.append(f"{node.get('id')}: paper {paper} is not an arXiv id")
            elif paper not in references:
                problems.append(f"{node.get('id')}: paper {paper} is not in {REFERENCES}")
    return problems


def ledger_problems(nodes: list[dict], references: str) -> list[str]:
    problems = structure_problems(nodes)
    for node in nodes:
        problems += node_problems(node)
    return problems + paper_problems(nodes, references)


def render_page(nodes: list[dict], template: str) -> str:
    if template.count(DATA_MARK) != 1:
        raise ValueError(f"the page template must hold {DATA_MARK} exactly once")
    payload = json.dumps(nodes, ensure_ascii=False).replace("</", "<\\/")
    return template.replace(DATA_MARK, f"const LEDGER = {payload};")


def run_check(ledger: Path, references: Path) -> int:
    problems = ledger_problems(load_ledger(ledger), references.read_text(encoding="utf-8"))
    for problem in problems:
        print(problem)
    print(f"{len(problems)} problem(s) in {ledger}")
    return 1 if problems else 0


def run_build(ledger: Path, references: Path, template: Path, out: Path) -> int:
    if run_check(ledger, references):
        return 1
    page = render_page(load_ledger(ledger), template.read_text(encoding="utf-8"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="check the thesis question ledger and build its page"
    )
    parser.add_argument("command", choices=("check", "build"))
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    parser.add_argument("--references", type=Path, default=REFERENCES)
    parser.add_argument("--template", type=Path, default=TEMPLATE)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "check":
        return run_check(args.ledger, args.references)
    if args.out is None:
        parser.error("build needs --out")
    return run_build(args.ledger, args.references, args.template, args.out)


if __name__ == "__main__":
    sys.exit(main())
