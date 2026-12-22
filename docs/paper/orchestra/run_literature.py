# C:/Users/ic.butacu/.codex/tools/paper-orchestra/.venv/Scripts/python.exe D:/thesis/docs/paper/orchestra/run_literature.py <outline run folder> [deepseek-flash]
import os
import sys
import threading
import time
from pathlib import Path

TOOL = Path("C:/Users/ic.butacu/.codex/tools/paper-orchestra")
HERE = Path(__file__).parent
SERP_MONTHLY = 250
HARD_CODED = "gemini-3-flash-preview"
DEEPSEEK_BUDGET_USD = 1.50
GEMINI_GAP_S = 13.0
GEMINI_TURN = threading.Lock()
GEMINI_LAST = [0.0]

sys.path.insert(0, str(TOOL))
sys.path.insert(0, str(HERE))
os.chdir(TOOL)


def pick_model():
    from run_outline import MODELS, answers

    model = next((m for m in MODELS if answers(m)), None)
    if model is None:
        raise SystemExit("no model in the list answers now")
    return model


def wait_gemini_turn():
    with GEMINI_TURN:
        gap = GEMINI_LAST[0] + GEMINI_GAP_S - time.monotonic()
        if gap > 0:
            time.sleep(gap)
        GEMINI_LAST[0] = time.monotonic()


def swap_model(function, model):
    def call(*args, **kwargs):
        if kwargs.get("model_name") == HARD_CODED:
            kwargs["model_name"] = model
        wait_gemini_turn()
        return function(*args, **kwargs)

    return call


def install_discovery(agent_module, scholar, model):
    from discovery import SERP_MAX_PER_RUN, HybridDiscovery, serp_key, serp_used_this_month

    used = serp_used_this_month()
    if used + SERP_MAX_PER_RUN > SERP_MONTHLY:
        raise SystemExit(
            f"SerpAPI used {used} of {SERP_MONTHLY} this month; a run may need {SERP_MAX_PER_RUN}"
        )
    finder = HybridDiscovery(
        agent_module.call_gemini_with_contents, scholar.requests.get, model, serp_key()
    )
    agent_module.HybridLiteratureAgent._discover_candidates = lambda self, task, outline, cutoff: (
        finder.discover(task, cutoff)
    )
    return finder


def route_models(agent_module, parsing):
    if len(sys.argv) > 2:
        from deepseek_backend import DeepSeekBackend

        deepseek = DeepSeekBackend(os.environ["DEEPSEEK_API_KEY"], sys.argv[2], DEEPSEEK_BUDGET_USD)
        agent_module.call_gemini_with_contents = deepseek.call_contents
        parsing.call_gemini_with_text_prompt = deepseek.call_text
        return sys.argv[2], deepseek
    model = pick_model()
    agent_module.call_gemini_with_contents = swap_model(
        agent_module.call_gemini_with_contents, model
    )
    parsing.call_gemini_with_text_prompt = swap_model(parsing.call_gemini_with_text_prompt, model)
    return model, None


def main():
    from dotenv import load_dotenv

    load_dotenv(TOOL / ".env")
    if not os.environ.get("SEMANTIC_SCHOLAR_API_KEY"):
        raise SystemExit("SEMANTIC_SCHOLAR_API_KEY is empty")
    import methods.agents.literature_review_agent as agent_module
    import utils.content_parsing_utils as parsing
    import utils.scholar_utils as scholar
    from s2_pacing import install

    install(scholar)
    model, deepseek = route_models(agent_module, parsing)
    print("model", model, flush=True)
    finder = install_discovery(agent_module, scholar, model)
    run = Path(sys.argv[1])
    agent_module.HybridLiteratureAgent(
        idea_path=str(HERE / "idea_sparse.md"),
        experimental_log_path=str(HERE / "experimental_log.md"),
        latex_template_path=str(HERE / "template" / "template.tex"),
        conference_guidelines_path=str(HERE / "template" / "guidelines.md"),
        output_dir=str(run / "literature_agent_output"),
        model_name=model,
        max_workers=3,
    ).run(outline_path=str(run / "outline.json"), cutoff_date="2026-12")
    print("serp calls this run", finder.serp_calls, flush=True)
    if deepseek is not None:
        print(f"deepseek spend this run {deepseek.spent:.4f} USD at peak prices", flush=True)


if __name__ == "__main__":
    main()
