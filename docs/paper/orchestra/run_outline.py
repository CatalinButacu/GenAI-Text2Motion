# C:/Users/ic.butacu/.codex/tools/paper-orchestra/.venv/Scripts/python.exe D:/thesis/docs/paper/orchestra/run_outline.py
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

TOOL = Path("C:/Users/ic.butacu/.codex/tools/paper-orchestra")
HERE = Path(__file__).parent
OUT = Path("D:/thesis/runs/outputs/orchestra") / time.strftime("%Y%m%d-%H%M%S")
MODELS = (
    "gemini-4-helium",
    "gemini-helium",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-flash-latest",
)

sys.path.insert(0, str(TOOL))
os.chdir(TOOL)


def answers(model):
    body = json.dumps(
        {"contents": [{"parts": [{"text": "Reply with the single word OK."}]}]}
    ).encode()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "x-goog-api-key": os.environ["GEMINI_API_KEY"],
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status == 200
    except (urllib.error.HTTPError, TimeoutError):
        return False


def main():
    from dotenv import load_dotenv

    load_dotenv(TOOL / ".env")
    model = next((m for m in MODELS if answers(m)), None)
    if model is None:
        raise SystemExit("no model in the list answers now")
    print("model", model, flush=True)
    from methods.agents.outline_agent import OutlineAgent

    OUT.mkdir(parents=True, exist_ok=True)
    OutlineAgent(model_name=model, cutoff_date="2026-12").run(
        idea_file=str(HERE / "idea_sparse.md"),
        experimental_log_file=str(HERE / "experimental_log.md"),
        latex_template_file=str(HERE / "template" / "template.tex"),
        conference_guidelines_file=str(HERE / "template" / "guidelines.md"),
        output_filepath=str(OUT / "outline.json"),
    )
    (OUT / "model.txt").write_text(model)
    print("outline", OUT / "outline.json", flush=True)


if __name__ == "__main__":
    main()
