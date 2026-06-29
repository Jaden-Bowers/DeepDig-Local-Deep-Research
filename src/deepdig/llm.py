from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    model: str | None = None
    timeout: int = 180
    temperature: float = 0.2
    max_tokens: int = 4096


class LLMClient:
    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.base_v1 = normalize_base_url(config.base_url)
        self.model = config.model

    def available(self) -> bool:
        try:
            self.discover_model()
            return True
        except Exception:
            return False

    def discover_model(self) -> str:
        if self.model:
            return self.model
        url = f"{self.base_v1}/models"
        request = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(request, timeout=10) as response:
            data = json.loads(response.read().decode("utf-8"))
        models = data.get("data") or []
        if not models:
            raise RuntimeError("LM Studio returned no models")
        model_id = models[0].get("id")
        if not model_id:
            raise RuntimeError("LM Studio model response did not include an id")
        self.model = model_id
        return model_id

    def chat(self, messages: list[dict[str, str]], *, max_tokens: int | None = None, temperature: float | None = None) -> str:
        model = self.discover_model()
        payload = {
            "model": model,
            "messages": messages,
            "temperature": self.config.temperature if temperature is None else temperature,
            "max_tokens": self.config.max_tokens if max_tokens is None else max_tokens,
        }
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_v1}/chat/completions",
            data=body,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
            raise RuntimeError(f"LLM request failed: {detail}") from exc
        return data["choices"][0]["message"]["content"]


def normalize_base_url(base_url: str) -> str:
    value = base_url.rstrip("/")
    if value.endswith("/v1"):
        return value
    return f"{value}/v1"


def extract_json_object(text: str) -> Any:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        stripped = stripped.removeprefix("json").strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start >= 0 and end > start:
            return json.loads(stripped[start : end + 1])
        raise


def plan_queries(goal: str, client: LLMClient | None) -> dict[str, Any]:
    fallback = fallback_plan(goal)
    if client is None:
        return fallback
    prompt = (
        "Generate a practical research frontier plan for a local exhaustive research crawler. "
        "Return only JSON with keys perspectives and queries. "
        "perspectives must be a list of short strings. "
        "queries must be a list of search query strings tuned for niche technical sources, forums, docs, papers, and issue trackers. "
        "Avoid captcha bypass, proxy rotation, account abuse, or evasion-oriented queries."
    )
    try:
        text = client.chat(
            [
                {"role": "system", "content": "You are a precise research planner. Return valid JSON only."},
                {"role": "user", "content": f"Goal:\n{goal}\n\n{prompt}"},
            ],
            max_tokens=2048,
            temperature=0.3,
        )
        data = extract_json_object(text)
        if isinstance(data, dict) and isinstance(data.get("queries"), list) and data["queries"]:
            return data
    except Exception:
        return fallback
    return fallback


def fallback_plan(goal: str) -> dict[str, Any]:
    return {
        "perspectives": [
            "implementation details",
            "known failures",
            "obscure documentation",
            "forum workarounds",
            "research papers",
        ],
        "queries": [
            goal,
            f"{goal} GitHub issue workaround",
            f"{goal} forum edge case",
            f"{goal} undocumented flag",
            f"{goal} arxiv implementation",
        ],
    }


def synthesize_report(goal: str, chunks: list[dict[str, str]], client: LLMClient | None) -> str:
    if not chunks:
        return f"# Research Report\n\nGoal: {goal}\n\nNo evidence chunks were collected yet.\n"
    evidence = []
    for index, chunk in enumerate(chunks, start=1):
        content = chunk["content"][:3000]
        evidence.append(f"[{index}] {chunk['title']}\nURL: {chunk['url']}\nNovelty: {chunk['novelty_score']}\n\n{content}")
    evidence_text = "\n\n---\n\n".join(evidence)
    if client is None:
        lines = [f"# Research Report\n\nGoal: {goal}\n", "## Highest Scoring Evidence\n"]
        for index, chunk in enumerate(chunks, start=1):
            lines.append(f"### {index}. {chunk['title'] or chunk['url']}\n")
            lines.append(f"Source: {chunk['url']}\n")
            lines.append(chunk["content"][:1200].strip() + "\n")
        return "\n".join(lines)
    instruction = (
        "Write a concise technical research report from the evidence. "
        "Prefer obscure implementation details, edge cases, workarounds, and source-backed ideas. "
        "Do not average evidence into generic best practices. "
        "Cite sources inline using bracket numbers from the evidence. "
        "Include sections: Key Findings, Rabbit Holes Worth Following, Risks, Suggested Next Searches."
    )
    return client.chat(
        [
            {"role": "system", "content": "You are a local technical research synthesizer. Use only supplied evidence."},
            {"role": "user", "content": f"Goal:\n{goal}\n\n{instruction}\n\nEvidence:\n{evidence_text}"},
        ],
        max_tokens=8192,
        temperature=0.2,
    )


def extract_finding_cards(goal: str, chunk: dict[str, str], client: LLMClient | None) -> list[dict[str, Any]]:
    if client is None:
        return []
    prompt = (
        "Extract up to 3 finding cards from this evidence chunk. "
        "Only preserve obscure, high-value, source-backed implementation facts, edge cases, workarounds, niche tools, old forum discoveries, or research-paper ideas. "
        "Discard generic best practices. "
        "Return only JSON with key findings. findings must be a list of objects with keys: "
        "claim, why_it_matters, applicability, evidence_span, risk, related_symbols, followup_queries."
    )
    content = chunk["content"][:6000]
    try:
        text = client.chat(
            [
                {"role": "system", "content": "You extract compact, source-grounded technical findings. Return valid JSON only."},
                {
                    "role": "user",
                    "content": (
                        f"Goal:\n{goal}\n\nSource URL:\n{chunk['url']}\n\n{prompt}\n\nEvidence chunk:\n{content}"
                    ),
                },
            ],
            max_tokens=4096,
            temperature=0.1,
        )
        data = extract_json_object(text)
    except Exception:
        return []
    findings = data if isinstance(data, list) else data.get("findings", []) if isinstance(data, dict) else []
    if not isinstance(findings, list):
        return []
    clean: list[dict[str, Any]] = []
    for item in findings:
        if not isinstance(item, dict):
            continue
        claim = str(item.get("claim") or "").strip()
        if not claim:
            continue
        clean.append(
            {
                "claim": claim,
                "why_it_matters": str(item.get("why_it_matters") or "").strip(),
                "applicability": str(item.get("applicability") or "").strip(),
                "evidence_span": str(item.get("evidence_span") or "").strip(),
                "risk": str(item.get("risk") or "").strip(),
                "related_symbols": ensure_string_list(item.get("related_symbols")),
                "followup_queries": ensure_string_list(item.get("followup_queries")),
            }
        )
    return clean


def ensure_string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]
