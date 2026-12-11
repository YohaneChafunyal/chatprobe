"""Model adapters, on-disk caching, scoring against the VERIFIER's recovered answers."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import threading
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from tenacity import retry, retry_if_exception, stop_after_attempt, stop_after_delay

from .factors import FACTORS
from .pairs import read_jl
from .render import svg_to_png

RETRY_SUFFIX = '\n\nYour previous reply was not valid JSON. Reply with ONLY the JSON object.'


class ModelAdapter(ABC):
    name: str

    @abstractmethod
    def ask(self, image_png: bytes, prompt: str) -> str: ...

    def pop_usage(self):
        return getattr(self, "_usage", threading.local()).__dict__.pop("v", None)

    def _set_usage(self, tin, tout):
        if not hasattr(self, "_usage"):
            self._usage = threading.local()
        self._usage.v = (tin, tout)


def _need_key(*names: str) -> str:
    for n in names:
        if os.environ.get(n):
            return os.environ[n]
    raise RuntimeError(f"set one of these environment variables: {', '.join(names)}")


class AnthropicAdapter(ModelAdapter):
    def __init__(self, model: str):
        import anthropic  # lazy
        self.model, self.name = model, f"anthropic:{model}"
        self.client = anthropic.Anthropic(api_key=_need_key("ANTHROPIC_API_KEY"))

    def ask(self, image_png, prompt):
        b64 = base64.b64encode(image_png).decode()
        m = self.client.messages.create(
            model=self.model, max_tokens=200, temperature=0,
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
                {"type": "text", "text": prompt}]}])
        self._set_usage(m.usage.input_tokens, m.usage.output_tokens)
        return "".join(b.text for b in m.content if getattr(b, "type", "") == "text")


class OpenAIAdapter(ModelAdapter):
    def __init__(self, model: str):
        import openai  # lazy
        self.model, self.name = model, f"openai:{model}"
        self.client = openai.OpenAI(api_key=_need_key("OPENAI_API_KEY"))

    def ask(self, image_png, prompt):
        url = "data:image/png;base64," + base64.b64encode(image_png).decode()
        r = self.client.chat.completions.create(
            model=self.model, temperature=0, max_completion_tokens=200,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": url}}]}])
        if r.usage:
            self._set_usage(r.usage.prompt_tokens, r.usage.completion_tokens)
        return r.choices[0].message.content or ""


class GeminiAdapter(ModelAdapter):
    def __init__(self, model: str):
        from google import genai  # lazy
        from google.genai import types
        self.model, self.name, self._types = model, f"gemini:{model}", types
        key = _need_key("GEMINI_API_KEY", "GOOGLE_API_KEY")
        try:                                   # 90 s per request (milliseconds); older SDKs may not accept it
            self.client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=90_000))
        except Exception:
            self.client = genai.Client(api_key=key)

    def ask(self, image_png, prompt):
        t = self._types
        r = self.client.models.generate_content(
            model=self.model,
            contents=[t.Part.from_bytes(data=image_png, mime_type="image/png"), prompt],
            config=t.GenerateContentConfig(temperature=0, max_output_tokens=1024))
        u = getattr(r, "usage_metadata", None)
        if u:
            self._set_usage(u.prompt_token_count, u.candidates_token_count)
        return r.text or ""


class MockAdapter(ModelAdapter):
    """Offline stand-in: knows the truth (registered per image hash) and errs more as the
    difficulty of the chart grows. ``sens`` maps factor -> error probability at the hardest level."""

    PROFILES = {
        "strong": (0.02, {"bar_gap": 0.10, "label_clutter": 0.25, "font_size": 0.35,
                          "axis_truncation": 0.15, "gridlines": 0.20, "data_labels": 0.10}),
        "mid": (0.04, {"bar_gap": 0.45, "label_clutter": 0.40, "font_size": 0.70,
                       "axis_truncation": 0.45, "gridlines": 0.40, "data_labels": 0.35}),
        "weak": (0.08, {"bar_gap": 0.35, "label_clutter": 0.60, "font_size": 0.85,
                        "axis_truncation": 0.80, "gridlines": 0.55, "data_labels": 0.70}),
    }

    def __init__(self, profile: str = "strong"):
        self.profile = profile
        self.name = f"mock:{profile}"
        self.base, self.sens = self.PROFILES[profile]
        self.truth: dict[str, dict] = {}
        self._calls: dict[str, int] = {}
        self._lock = threading.Lock()

    def register(self, image_sha: str, truth: dict) -> None:
        self.truth[image_sha] = truth

    def ask(self, image_png, prompt):
        sha = hashlib.sha256(image_png).hexdigest()
        t = self.truth[sha]
        key = sha + prompt
        with self._lock:
            n = self._calls.get(key, 0)
            self._calls[key] = n + 1
        h = int(hashlib.sha256(f"{self.name}|{sha}|{n}".encode()).hexdigest()[:12], 16)
        rng = np.random.Generator(np.random.PCG64(h))
        if rng.random() < 0.01:
            return "I would estimate it is roughly the middle value."          # parse error
        p = self.base + self.sens.get(t["factor"], 0.0) * t["hardness"] ** 1.5
        wrong = rng.random() < p
        tol, exp = t["tolerance"], t["expected"]
        if t["format"] == "number":
            off = (1.5 + rng.random()) * tol * rng.choice([-1, 1]) if wrong else (rng.random() - .5) * tol
            ans = round(exp + off, 1)
        elif t["format"] == "label":
            ans = [x for x in t["targets"] if x != exp][0] if wrong else exp
        else:
            ans = max(0, exp + int(rng.choice([-1, 1]))) if wrong else exp
            if wrong and ans == exp:
                ans = exp + 1
        return json.dumps({"answer": ans})


def make_adapter(spec: str) -> ModelAdapter:
    prov, _, model = spec.partition(":")
    if prov == "mock":
        return MockAdapter(model or "strong")
    if prov == "anthropic":
        return AnthropicAdapter(model)
    if prov == "openai":
        return OpenAIAdapter(model)
    if prov in ("gemini", "google"):
        return GeminiAdapter(model)
    raise ValueError(f"unknown model spec {spec!r}; use provider:model (anthropic|openai|gemini|mock)")


# ----------------------------------------------------------------------------- scoring
def parse_answer(text: str):
    """-> (ok, answer, difference)"""
    if not isinstance(text, str):
        return False, None, None
    m = re.search(r"\{.*\}", text.replace("```json", "").replace("```", ""), re.S)
    if not m:
        return False, None, None
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return False, None, None
    if not isinstance(obj, dict) or "answer" not in obj:
        return False, None, None
    return True, obj["answer"], obj.get("difference")


def score(item: dict, parsed) -> bool:
    q, exp, tol = item["question"], item["verifier"]["answer"], item["tolerance"]
    fmt = q["answer_format"]
    try:
        if fmt == "number":
            if isinstance(parsed, bool):
                return False
            return abs(float(parsed) - float(exp)) <= tol + 1e-9
        if fmt == "label":
            return str(parsed).strip().lower() == str(exp).strip().lower()
        if isinstance(parsed, bool):
            return False
        v = float(parsed)
        return v == int(v) and int(v) == int(exp)
    except (TypeError, ValueError):
        return False


class RateLimiter:
    """Thread-safe pacing: at most ``rpm`` requests per minute across all worker threads."""

    def __init__(self, rpm: float):
        self.interval = 60.0 / rpm
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self.interval
        if start > now:
            time.sleep(start - now)


_WAIT_SCALE = 1.0          # tests set this to 0 so retry loops do not really sleep


def _wait_strategy(retry_state) -> float:
    """Honour the server's 'retry in 18.3s' hint (429s); otherwise exponential backoff."""
    exc = retry_state.outcome.exception()
    m = re.search(r"retry in ([\d.]+)\s*s", str(exc), re.I)
    if m:
        return min(float(m.group(1)) + 2.0, 120.0) * _WAIT_SCALE
    return min(2.0 ** retry_state.attempt_number, 60.0) * _WAIT_SCALE


def _is_daily_quota(exc: BaseException) -> bool:
    """A quota that will not reset within minutes (per-day cap, or a 'retry in 21h48m' hint)."""
    msg = str(exc).lower()
    if "per day" in msg or "perday" in msg or re.search(r"retry in \d+h", msg) or "limit: 0" in msg:
        return True
    m = re.search(r"retry in ([\d.]+)\s*s", msg)
    return bool(m and float(m.group(1)) > 90)      # a per-minute limit never asks for more than ~60 s


def _transient(exc: BaseException) -> bool:
    """Retry short rate limits, timeouts and server errors. Fail fast on wrong model / bad key /
    bad request, and on daily quotas (waiting inside one run cannot help)."""
    if _is_daily_quota(exc):
        return False
    code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    return not (isinstance(code, int) and code in (400, 401, 403, 404))


def _log_retry(rs) -> None:
    exc = rs.outcome.exception()
    print(f"  retry #{rs.attempt_number} in {rs.next_action.sleep:.0f}s after: {str(exc)[:140]}", flush=True)


@retry(retry=retry_if_exception(_transient), wait=_wait_strategy, before_sleep=_log_retry,
       stop=(stop_after_attempt(8) | stop_after_delay(300)), reraise=True)
def _call(adapter: ModelAdapter, png: bytes, prompt: str) -> str:
    lim = getattr(adapter, "_limiter", None)
    if lim is not None:
        lim.wait()                      # every attempt, including retries, is paced
    return adapter.ask(png, prompt)


def _cache_path(root: Path, model: str, sha: str, prompt: str) -> Path:
    k = hashlib.sha256(f"{model}\x00{sha}\x00{prompt}".encode()).hexdigest()
    return root / re.sub(r"[^A-Za-z0-9_.-]", "_", model) / f"{k}.json"


def evaluate(data_dir, adapters: list[ModelAdapter], concurrency: int = 8, log=print,
             rpm: float | None = None, max_calls: int | None = None,
             subset: str = "all", factors: list[str] | None = None) -> list[dict]:
    """subset='hardest' evaluates only the baseline and the hardest level of each factor (a call-budget
    saver for free API tiers); ``factors`` restricts the run to those factors. Baseline is always kept."""
    data = Path(data_dir)
    if rpm:
        for a in adapters:
            if not isinstance(a, MockAdapter):
                a._limiter = RateLimiter(rpm)
    items = read_jl(data / "items.jsonl")
    if subset not in ("all", "hardest"):
        raise ValueError("subset must be 'all' or 'hardest'")

    def wanted(it: dict) -> bool:
        if it["factor"] == "baseline":
            return True
        if factors and it["factor"] not in factors:
            return False
        return subset == "all" or it["level"] == FACTORS[it["factor"]].n_levels - 1

    items = [it for it in items if wanted(it)]
    pair_ids: dict[str, list[str]] = {}
    for p in read_jl(data / "pairs.jsonl"):
        for c in (p["chart_a_id"], p["chart_b_id"]):
            pair_ids.setdefault(c, []).append(p["pair_id"])
    png_dir, cache_root = data / "png", data / "cache"
    shas: dict[str, str] = {}
    pngs: dict[str, bytes] = {}
    for it in items:
        png = svg_to_png(data / it["svg"], png_dir / f"{it['chart_id']}.png")
        pngs[it["chart_id"]] = png
        shas[it["chart_id"]] = hashlib.sha256(png).hexdigest()
        for a in adapters:
            if isinstance(a, MockAdapter):
                nl = FACTORS[it["factor"]].n_levels if it["factor"] in FACTORS else 1
                a.register(shas[it["chart_id"]], {
                    "factor": it["factor"], "hardness": (it["level"] / (nl - 1)) if nl > 1 else 0.0,
                    "expected": it["verifier"]["answer"], "tolerance": it["tolerance"],
                    "format": it["question"]["answer_format"], "targets": it["question"]["targets"]})

    if len(set(shas.values())) != len(shas):
        raise RuntimeError("two different charts rendered to identical PNGs; the cache and mock "
                           "truth table are keyed by image hash, so this would corrupt results")

    progress = {"done": 0}
    stop = threading.Event()                 # set when a daily quota is hit or the service is down
    why = {"reason": None}
    fails = {"total": 0, "streak": 0}
    budget = {"used": 0}
    budget_lock = threading.Lock()

    def one(a: ModelAdapter, it: dict):
        sha, prompt = shas[it["chart_id"]], it["question"]["prompt"]
        cp = _cache_path(cache_root, a.name, sha, prompt)
        c = None
        if cp.exists():
            c = json.loads(cp.read_text())
            if parse_answer(c["response"])[0]:
                c["cached"] = True
            else:                            # an old cached reply was cut off / malformed: ask again
                cp.unlink(missing_ok=True)
                c = None
        if c is None:
            if stop.is_set():
                return None
            with budget_lock:                # --max-calls: stay inside a daily API budget
                if max_calls is not None and budget["used"] >= max_calls:
                    return None
                budget["used"] += 1
            t0 = time.time()
            try:
                text = _call(a, pngs[it["chart_id"]], prompt)
                ok, ans, diff = parse_answer(text)
                retried = False
                if not ok:                   # one retry on malformed output
                    retried = True
                    text = _call(a, pngs[it["chart_id"]], prompt + RETRY_SUFFIX)
            except Exception as e:
                if _is_daily_quota(e):
                    why["reason"] = "quota"
                    stop.set()
                    return None
                if _transient(e):            # overloaded / disconnected even after retries: skip, keep going
                    with budget_lock:
                        fails["total"] += 1
                        fails["streak"] += 1
                        print(f"  giving up on {it['chart_id']} for now: {type(e).__name__}: {str(e)[:110]}", flush=True)
                        if fails["streak"] >= 3:      # circuit breaker: the service is down, stop burning time
                            why["reason"] = why["reason"] or "outage"
                            stop.set()
                    return None
                raise
            with budget_lock:
                fails["streak"] = 0
            usage = a.pop_usage()
            c = {"response": text, "latency": round(time.time() - t0, 3), "retried": retried,
                 "tokens_in": usage[0] if usage else None, "tokens_out": usage[1] if usage else None,
                 "cached": False}
            if parse_answer(c["response"])[0]:      # never cache an unparseable reply: it is re-asked next run
                cp.parent.mkdir(parents=True, exist_ok=True)
                cp.write_text(json.dumps(c))
        ok, ans, diff = parse_answer(c["response"])
        correct = bool(ok and score(it, ans))
        with budget_lock:
            progress["done"] += 1
            print(f"[{progress['done']}/{len(jobs)}] {a.name} {it['chart_id']} "
                  f"{'ok' if correct else 'wrong'}{' (cached)' if c['cached'] else ''}", flush=True)
        return {"model": a.name, "trial_id": it["trial"], "item_id": it["item_id"],
                "chart_id": it["chart_id"], "pair_ids": pair_ids.get(it["chart_id"], []),
                "factor": it["factor"], "level": it["level"], "factors": it["factors"],
                "qtype": it["qtype"], "expected": it["verifier"]["answer"], "tolerance": it["tolerance"],
                "response": c["response"], "parsed_answer": ans, "correct": correct,
                "parse_error": not ok, "latency": c["latency"], "tokens_in": c["tokens_in"],
                "tokens_out": c["tokens_out"], "cached": c["cached"], "retried": c["retried"]}

    jobs = [(a, it) for a in adapters for it in items]
    log(f"evaluating {len(jobs)} (model, chart) jobs with {concurrency} workers")
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        rows = list(ex.map(lambda j: one(*j), jobs))
    skipped = sum(r is None for r in rows)
    rows = [r for r in rows if r is not None]
    log(f"{len(rows)} answers available ({budget['used']} new API calls this run); "
        f"{skipped} not attempted yet")
    if fails["total"]:
        log(f"{fails['total']} call(s) failed with temporary service errors and were skipped; "
            "they are retried the next time you run the same command.")
    if stop.is_set() and why["reason"] == "outage":
        log("SERVICE UNSTABLE: stopped after 3 failures in a row. Progress is saved in the cache. "
            "Run the same command again later and it will continue where it stopped.")
    elif stop.is_set():
        log("DAILY QUOTA REACHED: progress is saved in the cache. Run the same command again after "
            "the quota resets and it will continue where it stopped.")
    elif skipped:
        log("Stopped at --max-calls. Run the same command again to continue.")
    (data / "results.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    return rows