# C:/Users/ic.butacu/.codex/tools/paper-orchestra/.venv/Scripts/python.exe D:/thesis/docs/paper/orchestra/run_literature.py <outline run folder>
import os
import sys
from pathlib import Path

TOOL = Path("C:/Users/ic.butacu/.codex/tools/paper-orchestra")
HERE = Path(__file__).parent

sys.path.insert(0, str(TOOL))
sys.path.insert(0, str(HERE))
os.chdir(TOOL)


def main():
    import utils.scholar_utils as scholar
    from dotenv import load_dotenv
    from run_outline import MODELS, answers

    load_dotenv(TOOL / ".env")
    from s2_pacing import install

    if not os.environ.get("SEMANTIC_SCHOLAR_API_KEY"):
        raise SystemExit("SEMANTIC_SCHOLAR_API_KEY is empty")
    install(scholar)
    from methods.agents.literature_review_agent import HybridLiteratureAgent

    run = Path(sys.argv[1])
    model = next((m for m in MODELS if answers(m)), None)
    if model is None:
        raise SystemExit("no model in the list answers now")
    print("model", model, flush=True)
    HybridLiteratureAgent(
        idea_path=str(HERE / "idea_sparse.md"),
        experimental_log_path=str(HERE / "experimental_log.md"),
        latex_template_path=str(HERE / "template" / "template.tex"),
        conference_guidelines_path=str(HERE / "template" / "guidelines.md"),
        output_dir=str(run / "literature_agent_output"),
        model_name=model,
        max_workers=3,
    ).run(outline_path=str(run / "outline.json"), cutoff_date="2026-12")


if __name__ == "__main__":
    main()
