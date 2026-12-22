# imported by the PaperOrchestra runners in docs/paper/orchestra
import csv
import datetime
import json
import re
import threading
import time
from pathlib import Path

import requests

URL = "https://api.deepseek.com/chat/completions"
PEAK_USD_PER_TOKEN = {
    "deepseek-flash": (0.006e-6, 0.30e-6, 1.20e-6),
    "deepseek-v4-pro": (0.044e-6, 1.32e-6, 3.96e-6),
}
RETRY_CODES = frozenset({429, 500, 502, 503, 504})
MAX_TOKENS = 8192
LEDGER = Path("D:/thesis/runs/outputs/orchestra/deepseek_usage.csv")


class BudgetExceeded(RuntimeError):
    pass


class DeepSeekBackend:
    def __init__(self, key, model, budget_usd, post=requests.post, sleep=time.sleep, ledger=LEDGER):
        if model not in PEAK_USD_PER_TOKEN:
            raise ValueError(f"no price for {model}; known: {sorted(PEAK_USD_PER_TOKEN)}")
        self.key, self.model, self.budget = key, model, budget_usd
        self.post, self.sleep, self.ledger = post, sleep, ledger
        self.spent, self.lock = 0.0, threading.Lock()

    def call_contents(
        self,
        contents,
        model_name=None,
        result_parsing_func=None,
        generation_configs=None,
        check_parsed_response_not_none=True,
        max_retries=5,
        base_interval_sec=5,
    ):
        configs = dict(generation_configs or {})
        if configs.pop("tools", None):
            raise ValueError("DeepSeek has no Google Search tool; discovery must not ask for it")
        raw = self.complete(
            messages(contents, configs.pop("system_instruction", None)), configs.get("temperature")
        )
        parsed = (result_parsing_func or parse_json)(raw)
        if check_parsed_response_not_none and parsed is None:
            raise ValueError(f"DeepSeek reply could not be parsed: {raw[:300]}")
        return {"raw_response": raw, "parsed_response": parsed}

    def call_text(self, prompt, model_name=None, **kwargs):
        return self.call_contents([prompt], model_name, **kwargs)

    def complete(self, chat, temperature):
        with self.lock:
            if self.spent >= self.budget:
                raise BudgetExceeded(
                    f"DeepSeek spend {self.spent:.4f} USD reached the budget {self.budget}"
                )
        body = {"model": self.model, "messages": chat, "max_tokens": MAX_TOKENS}
        if temperature is not None:
            body["temperature"] = temperature
        data = self.send(body)
        choice = data["choices"][0]
        if choice.get("finish_reason") == "length":
            raise RuntimeError(f"DeepSeek reply hit max_tokens {MAX_TOKENS}")
        self.charge(data["usage"])
        return choice["message"]["content"]

    def send(self, body):
        for attempt in range(6):
            rsp = self.post(
                URL, json=body, headers={"Authorization": f"Bearer {self.key}"}, timeout=300
            )
            if rsp.status_code == 200:
                return rsp.json()
            if rsp.status_code not in RETRY_CODES:
                raise RuntimeError(f"DeepSeek refused the call: {rsp.status_code} {rsp.text[:300]}")
            self.sleep(2**attempt)
        raise RuntimeError(f"DeepSeek kept failing with {rsp.status_code}")

    def charge(self, usage):
        hit_price, miss_price, out_price = PEAK_USD_PER_TOKEN[self.model]
        hit = usage.get("prompt_cache_hit_tokens", 0)
        miss = usage.get("prompt_cache_miss_tokens", usage["prompt_tokens"] - hit)
        cost = hit * hit_price + miss * miss_price + usage["completion_tokens"] * out_price
        with self.lock:
            self.spent += cost
            self.write_row(usage, cost)

    def write_row(self, usage, cost):
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        new = not self.ledger.exists()
        with self.ledger.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if new:
                writer.writerow(
                    [
                        "time",
                        "model",
                        "prompt_tokens",
                        "completion_tokens",
                        "usd_at_peak",
                        "run_total_usd",
                    ]
                )
            writer.writerow(
                [
                    datetime.datetime.now().isoformat(timespec="seconds"),
                    self.model,
                    usage["prompt_tokens"],
                    usage["completion_tokens"],
                    f"{cost:.6f}",
                    f"{self.spent:.6f}",
                ]
            )


def messages(contents, system):
    texts = [part if isinstance(part, str) else part.text for part in contents]
    chat = [{"role": "system", "content": system}] if system else []
    return [*chat, {"role": "user", "content": "\n\n".join(texts)}]


def parse_json(raw):
    blocks = re.findall(r"```json(.*?)```", raw or "", re.DOTALL) or re.findall(
        r"(\{.*\}|\[.*\])", raw or "", re.DOTALL
    )
    for block in blocks:
        try:
            return json.loads(block.strip())
        except json.JSONDecodeError:
            continue
    return None
