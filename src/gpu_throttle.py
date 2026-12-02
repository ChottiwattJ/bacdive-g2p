"""Keep an unattended GPU job gentle: rest between steps, pause when hot.

    from gpu_throttle import Throttle
    th = Throttle(duty=0.5)            # GPU busy at most ~half the time
    for batch in ...:
        with th:                       # the work inside is timed
            ...GPU work...
                                       # on exit: sleep so busy/total ~ duty,
                                       # and every 30 s check the temperature

Asked for by CJ (2026-12-02) for overnight runs: throttle the card on
purpose, inside our own scripts, without touching driver settings.

- duty cycle: after each step that took w seconds, sleep w*(1-duty)/duty
  (CUDA is synchronised first, so w is the real GPU time)
- temperature guard: every CHECK_S seconds read the GPU core temperature
  with nvidia-smi; above HOT_C, pause until it is back under COOL_C. The
  memory (GDDR6X) temperature is not readable this way on GeForce cards,
  so the backplate fan is still needed.
Pauses are counted and reported by summary().
"""

from __future__ import annotations

import subprocess
import time

import torch

HOT_C, COOL_C, CHECK_S = 72, 65, 30


def gpu_temp() -> float | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10).stdout
        return float(out.split()[0])
    except Exception:
        return None


class Throttle:
    def __init__(self, duty: float = 0.5, hot: float = HOT_C, cool: float = COOL_C,
                 check_s: float = CHECK_S, log=print):
        self.duty, self.hot, self.cool, self.check_s, self.log = duty, hot, cool, check_s, log
        self.last_check = 0.0
        self.busy = self.rested = self.paused = 0.0
        self.n_pauses = 0
        self.max_temp = 0.0

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        w = time.perf_counter() - self.t0
        self.busy += w
        if self.duty < 1:
            rest = w * (1 - self.duty) / self.duty
            time.sleep(rest)
            self.rested += rest
        self.guard()
        return False

    def guard(self):
        now = time.monotonic()
        if now - self.last_check < self.check_s:
            return
        self.last_check = now
        t = gpu_temp()
        if t is None:
            return
        self.max_temp = max(self.max_temp, t)
        if t <= self.hot:
            return
        self.n_pauses += 1
        self.log(f"    [throttle] GPU {t:.0f} C > {self.hot} C: pausing until < {self.cool} C",
                 flush=True)
        p0 = time.monotonic()
        while (t := gpu_temp()) is not None and t >= self.cool:
            time.sleep(10)
        self.paused += time.monotonic() - p0

    def summary(self) -> str:
        return (f"GPU busy {self.busy / 60:.1f} min, rested {self.rested / 60:.1f} min, "
                f"heat pauses {self.n_pauses} ({self.paused / 60:.1f} min), "
                f"max core temp seen {self.max_temp:.0f} C")
