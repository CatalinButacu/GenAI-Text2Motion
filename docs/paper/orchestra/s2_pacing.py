# imported by the PaperOrchestra runners in docs/paper/orchestra
import threading
import time

import requests

S2_HOST = "api.semanticscholar.org"
MIN_GAP_S = 1.1
RETRY_CODES = frozenset({429, 500, 502, 503, 504})
MAX_TRIES = 6


class PacedRequests:
    def __init__(self, sleep=time.sleep, clock=time.monotonic, get=requests.get):
        self.sleep, self.clock, self.raw_get = sleep, clock, get
        self.lock = threading.Lock()
        self.last = -MIN_GAP_S

    def wait_turn(self):
        with self.lock:
            gap = self.last + MIN_GAP_S - self.clock()
            if gap > 0:
                self.sleep(gap)
            self.last = self.clock()

    def get(self, url, **kwargs):
        if S2_HOST not in url:
            return self.raw_get(url, **kwargs)
        for attempt in range(MAX_TRIES):
            self.wait_turn()
            rsp = self.raw_get(url, **kwargs)
            if rsp.status_code not in RETRY_CODES:
                return rsp
            self.sleep(2**attempt)
        raise RuntimeError(
            f"Semantic Scholar kept refusing after {MAX_TRIES} tries: {rsp.status_code}"
        )


def install(module):
    module.requests = PacedRequests()
