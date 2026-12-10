"""A scripted fake provider for tests: answers each pipeline step deterministically and can
inject a hallucinated citation, invalid JSON, or provider failures."""
from __future__ import annotations

import asyncio
import json
import re

from app.llm.types import ProviderError, RateLimitError


class FakeLLM:
    def __init__(self, hallucinate=False, bad_json_once=False, fail_models=(), latency=0.0,
                 verify_rejects=(), quote_words=12):
        self.hallucinate = hallucinate
        self.bad_json_once = bad_json_once
        self.fail_models = set(fail_models)
        self.latency = latency
        self.verify_rejects = set(verify_rejects)
        self.quote_words = quote_words
        self.verify_quotes: list[str] = []      # quotes the verify step was shown
        self.verify_contexts: list[str] = []    # ... and the source text around each
        self.calls: list[tuple[str, str]] = []

    async def __call__(self, http, cfg, req):
        system = req.messages[0]["content"]
        user = req.messages[-1]["content"]
        step = "understand" if "analyse business scenarios" in system else \
            "verify" if "You check citations" in system else \
            "judge" if "You grade answers" in system else "draft"
        self.calls.append((cfg.id, step))
        if self.latency:
            await asyncio.sleep(self.latency)
        if cfg.id in self.fail_models:
            raise RateLimitError("429", retry_after=60) if "rl" in cfg.id else ProviderError("500", 500)
        if self.bad_json_once and step == "draft":
            self.bad_json_once = False
            return "Sure! Here is the plan: (not json)", 500, 20
        if step == "understand":
            out = {"actors": ["broker"], "issues": ["API access for retail clients"],
                   "queries": ["static IP API key client", "algo registration exchange"]}
        elif step == "judge":
            n_points = user.count('"point"')
            ids = re.findall(r'"id": "(A\d+)"', user)
            out = {"points": [{"n": i, "covered": i % 2 == 1, "section_ok": True} for i in range(1, n_points + 1)],
                   "items": [{"id": a, "supported": True} for a in ids], "forbidden": []}
        elif step == "verify":
            claims = json.loads(user.split("Claims:\n", 1)[1])
            self.verify_quotes += [e["quote"] for c in claims for e in c["evidence"]]
            self.verify_contexts += [e["context"] for c in claims for e in c["evidence"]]
            out = {"results": [{"id": c["id"], "supported": c["id"] not in self.verify_rejects, "reason": "x"}
                               for c in claims]}
        elif not any("Excerpts:" in m["content"] for m in req.messages):
            out = {"ok": True}   # anything else (e.g. optimize's health probe)
        else:
            # Quote the first `quote_words` words of excerpts C1 and C2 verbatim.
            blocks = re.findall(r"\[(C\d+) \|[^\]]*\] (.+?)(?=\n\[C\d+ \||\Z)",
                                "\n".join(m["content"] for m in req.messages), flags=re.S)
            cits = []
            for label, text in blocks[:2]:
                cits.append({"chunk": label, "quote": " ".join(text.split()[:self.quote_words])})
            plan = [{"step": "Register the algo with the exchange", "why": "rule", "citations": [cits[0]]},
                    {"step": "Whitelist a static IP", "why": "rule", "citations": [cits[1]]}]
            if self.hallucinate:
                plan.append({"step": "Invented rule", "why": "made up",
                             "citations": [{"chunk": "C1", "quote": "brokers must paint their offices purple every quarter"}]})
            out = {"plan": plan,
                   "not_allowed": [{"what": "Shared API key", "alternative": "per-client keys",
                                    "citations": [cits[0]]}],
                   "open_questions": [{"question": "Q?", "why_unclear": "not covered"}]}
        text = json.dumps(out)
        return text, 400 + len(user) // 4, len(text) // 4
