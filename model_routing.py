"""Bounded, no-cost model routing for financial research review.

Numerical calculations stay in Python. Models select and classify evidence from
the verified report; every returned finding is validated against that evidence.
Mock providers are labeled and are never substituted for unavailable live models.
"""

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass


LOCAL_MODELS = ("qwen2.5:3b", "llama3.2:3b")
METRICS = ("cumulative_return", "annualized_volatility", "maximum_drawdown_magnitude", "annualized_sharpe", "beta")
DIRECTIONS = ("higher", "lower", "equal", "unavailable")
LIMITATIONS = ("short_sample", "synthetic_data", "costs_excluded", "risk_free_assumption")
FINDING_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["findings", "limitations"],
                  "properties": {"findings": {"type": "array", "minItems": 3, "maxItems": 3,
                      "items": {"type": "object", "additionalProperties": False, "required": ["metric", "direction"],
                                "properties": {"metric": {"type": "string", "enum": list(METRICS)},
                                               "direction": {"type": "string", "enum": list(DIRECTIONS)}}}},
                      "limitations": {"type": "array", "items": {"type": "string", "enum": list(LIMITATIONS)}}}}


class ProviderError(RuntimeError):
    pass


class InvalidReview(ValueError):
    pass


class RoutingError(RuntimeError):
    def __init__(self, attempts):
        self.attempts = attempts
        super().__init__("No provider produced a valid review: " + json.dumps(attempts, separators=(",", ":")))


@dataclass
class Reply:
    value: object
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


def evidence(report, data_kind):
    """Expose only necessary numeric facts, not raw data or private context."""
    portfolio, benchmark = report["portfolio"], report["benchmark"]
    comparisons = {}
    for name in METRICS:
        if name == "maximum_drawdown_magnitude":
            p, b = abs(portfolio["maximum_drawdown"]), abs(benchmark["maximum_drawdown"])
        else:
            p, b = portfolio[name], benchmark[name]
        comparisons[name] = {"portfolio": p, "benchmark": b}
    limitations = ["costs_excluded", "risk_free_assumption"]
    if portfolio["observations"] < 60:
        limitations.append("short_sample")
    if data_kind == "synthetic":
        limitations.append("synthetic_data")
    return {"comparisons": comparisons, "return_observations": portfolio["observations"],
            "required_limitations": limitations, "data_kind": data_kind}


def direction(comparison):
    p, b = comparison["portfolio"], comparison["benchmark"]
    if p is None or b is None:
        return "unavailable"
    if abs(p-b) <= 1e-9 * max(abs(p), abs(b), 1.0):
        return "equal"
    return "higher" if p > b else "lower"


def validate_review(value, payload, task):
    if not isinstance(value, dict) or set(value) != {"findings", "limitations"}:
        raise InvalidReview("Expected exactly findings and limitations")
    findings, limitations = value["findings"], value["limitations"]
    if not isinstance(findings, list) or len(findings) != 3:
        raise InvalidReview("Expected exactly three findings")
    expected_limits = set(payload["required_limitations"])
    if not isinstance(limitations, list) or any(not isinstance(x, str) for x in limitations) or len(limitations) != len(set(limitations)) or set(limitations) != expected_limits:
        raise InvalidReview("Missing, duplicated or invented limitations")
    seen = set()
    for finding in findings:
        if not isinstance(finding, dict) or set(finding) != {"metric", "direction"}:
            raise InvalidReview("Finding must contain only metric and direction")
        metric = finding["metric"]
        if not isinstance(metric, str) or metric not in payload["comparisons"] or metric in seen:
            raise InvalidReview("Unknown or duplicate metric")
        seen.add(metric)
        if finding["direction"] != direction(payload["comparisons"][metric]):
            raise InvalidReview(f"Direction inconsistent with verified evidence: {metric}")
    if task == "review_findings" and seen != {x["metric"] for x in payload["draft_findings"]}:
        raise InvalidReview("Reviewer must independently check the same three metrics")
    return value


class MockProvider:
    """Deterministic fake model, intended solely for instructor demos/tests."""
    kind = "mock"

    def __init__(self, name):
        self.name = name

    def generate(self, task, payload):
        selected = [x["metric"] for x in payload["draft_findings"]] if task == "review_findings" else list(METRICS[:3])
        return Reply({"findings": [{"metric": name, "direction": direction(payload["comparisons"][name])} for name in selected],
                      "limitations": list(payload["required_limitations"])})


class OllamaProvider:
    """Local loopback-only adapter; never calls a commercial/cloud endpoint."""
    kind = "ollama-local"

    def __init__(self, model, timeout=90):
        if model not in LOCAL_MODELS:
            raise ValueError("Model is not in the explicit local-model allowlist")
        self.name = model
        self.timeout = timeout

    def generate(self, task, payload):
        instruction = (
            "Choose exactly three distinct useful portfolio-versus-benchmark metrics from the evidence."
            if task == "draft_findings" else
            "Independently verify the directions for exactly the same three metrics named in draft_findings; do not just copy draft directions.")
        prompt = ("You are a financial research quality-control assistant. " + instruction +
                  " For each selected metric, compare the portfolio number to the benchmark number: higher, lower, equal (within 0.000000001 relative to max absolute value or 1), or unavailable if either is null."
                  " Include ALL and ONLY the required_limitations. Return only the required JSON; no financial advice, external data, extra fields, reasoning or estimated values.\n"
                  + json.dumps(payload, separators=(",", ":"), allow_nan=False))
        body = json.dumps({"model": self.name, "prompt": prompt, "format": FINDING_SCHEMA,
                           "stream": False, "keep_alive": 0,
                           "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 512}}).encode()
        request = urllib.request.Request("http://127.0.0.1:11434/api/generate", data=body, headers={"Content-Type": "application/json"}, method="POST")
        # Ignore proxy environment variables; never send portfolio data externally.
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                raise ProviderError("Redirect from loopback endpoint refused")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        try:
            with opener.open(request, timeout=self.timeout) as response:
                raw = response.read(1_000_001)
            if len(raw) > 1_000_000:
                raise ProviderError("Local model response exceeded size limit")
            parsed = json.loads(raw)
            if not isinstance(parsed, dict) or not parsed.get("done") or parsed.get("done_reason") == "length":
                raise ProviderError("Local model did not complete within generation limit")
            return Reply(json.loads(parsed["response"]), parsed.get("prompt_eval_count"), parsed.get("eval_count"))
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError) as exc:
            raise ProviderError(f"Local model request unsuccessful: {type(exc).__name__}: {exc}") from exc


class Router:
    def __init__(self, providers):
        self.providers = list(providers)
        if not self.providers or len({p.name for p in self.providers}) != len(self.providers):
            raise ValueError("Provider names must be unique and at least one provider is required")

    def route(self, task, payload, avoid=None):
        """Try each provider at most once; prioritize a different reviewer."""
        ordered = sorted(self.providers, key=lambda provider: provider.name == avoid)
        attempts = []
        for provider in ordered:
            started = time.perf_counter()
            record = {"provider": provider.name, "kind": provider.kind}
            try:
                reply = provider.generate(task, payload)
                validated = validate_review(reply.value, payload, task)
                record.update(status="accepted", elapsed_ms=round((time.perf_counter()-started)*1000, 2),
                              prompt_tokens=reply.prompt_tokens, completion_tokens=reply.completion_tokens)
                attempts.append(record)
                return {"provider": provider.name, "kind": provider.kind, "output": validated,
                        "attempts": attempts, "different_from_draft": None if avoid is None else provider.name != avoid}
            except (ProviderError, InvalidReview) as exc:
                record.update(status="rejected" if isinstance(exc, InvalidReview) else "unavailable",
                              error=str(exc), elapsed_ms=round((time.perf_counter()-started)*1000, 2))
                attempts.append(record)
        raise RoutingError(attempts)


def make_router(mode):
    if mode == "mock":
        return Router([MockProvider("mock-researcher"), MockProvider("mock-reviewer")])
    if mode == "ollama":
        return Router([OllamaProvider(model) for model in LOCAL_MODELS])
    raise ValueError("Unknown model mode")


def execute_model_stage(task, config, outputs):
    if not outputs["verify_metrics"]["all_passed"]:
        raise ValueError("Cannot route unverified financial report to a research model")
    payload = evidence(outputs["calculate_metrics"], config.get("data_kind", "synthetic"))
    avoid = None
    if task == "review_findings":
        draft = outputs["draft_findings"]
        # Pass only the selected metric names, not the first model's answers.
        payload["draft_findings"] = [{"metric": item["metric"]} for item in draft["output"]["findings"]]
        avoid = draft["provider"]
    return make_router(config["model_mode"]).route(task, payload, avoid=avoid)
