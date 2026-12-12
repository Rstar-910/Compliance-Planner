"""The Compliance Planner pipeline.

  understand (LLM)  ->  retrieve (no LLM)  ->  draft (LLM)  ->  verify (deterministic + optional LLM)

Each LLM step gets its model chain (primary + fallbacks) from config/selected.yaml, which the
optimizer writes. The special model id "skip" turns off an optional step (verify's LLM check).
"""
from __future__ import annotations

import asyncio
import copy
import json
import logging
import re
import time

from app.config import StepSelection
from app.ingest.index import Index
from app.llm.budget import RequestBudget
from app.llm.router import LLMRouter
from app.llm.types import AllModelsFailed, BudgetExceeded, ChatRequest
from app.pipeline import prompts
from app.pipeline.verify import check_citations, quote_context, trim_citations
from app.retrieve import Retriever

log = logging.getLogger("planner")

SKIP = "skip"
STEPS = ["understand", "draft", "verify"]
# For a model with a context_window: the repair and expand retries echo at most this much of the model's
# reply, and the draft prompt leaves room for that echo (in estimated tokens), so a retry still fits.
_ECHO_CHARS_SMALL = 3000
_RETRY_HEADROOM = 1200
_MIN_EXCERPTS = 3
# Retrieval searches with the scenario plus up to this many of the understand step's queries and issues
# (the retriever then keeps at most MAX_SEARCH_QUERIES of them in all).
MAX_QUERIES = 6
MAX_ISSUE_QUERIES = 3


class PipelineError(Exception):
    """Model output unusable even after a repair attempt."""


def parse_json(text: str) -> dict:
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        v = json.loads(t)
        if isinstance(v, dict):
            return v
    except ValueError:
        pass
    # Models sometimes wrap JSON in prose or reasoning: take the outermost {...}.
    start, end = t.find("{"), t.rfind("}")
    if start != -1 and end > start:
        v = json.loads(t[start:end + 1])
        if isinstance(v, dict):
            return v
    raise ValueError("no JSON object found")


def salvage_json(text: str) -> dict | None:
    """The longest prefix of a cut-off JSON object that ends at a complete element, closed off: a draft cut off at
    the output limit keeps the items it finished and drops the one cut mid-way. None if nothing can be saved."""
    start = text.find("{")
    if start < 0:
        return None
    stack: list[str] = []
    cuts: list[tuple[int, str]] = []        # (position after a complete element, closers needed there)
    in_str = esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            esc, in_str = (False, in_str) if esc else (ch == "\\", ch != '"')
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]" and stack:
            stack.pop()
            if not stack:
                return None                   # a complete object: parse_json would have handled it
            cuts.append((i + 1, "".join(reversed(stack))))
    for end, closers in reversed(cuts):
        try:
            v = json.loads(text[start:end] + closers)
        except ValueError:
            continue
        if isinstance(v, dict):
            return v
    return None


_NOT_COVERED = re.compile(r"\b(excerpts|documents|circulars|sources|texts?)\b[^.]{0,40}\b(do|does|did)\s*(not|n't)\s+"
                          r"(address|cover|mention|specify|discuss|deal with|say|state|regulate)", re.I)


def _split_not_covered(items: list[dict], key: str) -> tuple[list[dict], list[str]]:
    keep, moved = [], []
    for it in items:
        (moved.append(str(it.get(key, ""))) if _NOT_COVERED.search(str(it.get(key, ""))) else keep.append(it))
    return keep, moved


def _sort_draft(draft: dict) -> tuple[list[dict], list[dict], list[dict]]:
    """The draft's (plan, not_allowed, open_questions), each a list of dicts.

    "The documents do not cover X" is not a rule, so it is never a plan step or a prohibition: it is an
    open question by definition (a model put it in the plan, citing unrelated quotes)."""
    def items(key):
        return [i for i in (draft.get(key) or []) if isinstance(i, dict)]
    plan, moved = _split_not_covered(items("plan"), "step")
    not_allowed, moved_na = _split_not_covered(items("not_allowed"), "what")
    questions = items("open_questions") + [{"question": q, "why_unclear": "The provided documents do not address this."}
                                           for q in moved + moved_na]
    return plan, not_allowed, questions


def _superseded_question(item: dict, sources: list[tuple[str, str | None]]) -> dict:
    """An item supported only by a superseded document may still matter, but it cannot be cited as current:
    it becomes an open question that says so."""
    old = ", ".join(f"{d.split('_')[0]} (replaced by {(rb or '?').split('_')[0]})" for d, rb in sources)
    return {"question": f"Does this still apply: {item.get('step') or item.get('what')}?",
            "why_unclear": f"Only found in superseded document {old}; "
                           "the document in force does not repeat it in the retrieved excerpts."}


def _no_plan_question(draft: dict) -> dict:
    """Never an empty answer without explanation: say why there is no plan."""
    drafted = len(draft.get("plan") or []) + len(draft.get("not_allowed") or [])
    if drafted:
        why = (f"The model drafted {drafted} item(s), but none survived verification: their quotes were not "
               "found on the cited pages, were not supported (see the 'Not confirmed' questions), or came "
               "only from superseded documents.")
    else:
        why = "The model did not draft any plan step or prohibition from the retrieved excerpts."
    return {"question": "The documents found did not support a confident plan for this scenario. "
                        "Can it be rephrased with more detail (who is involved, what they want to do)?",
            "why_unclear": why}


class Planner:
    def __init__(self, router: LLMRouter, index: Index, retriever: Retriever,
                 selection: dict[str, StepSelection], pipeline_cfg: dict):
        self.router = router
        self.index = index
        self.retriever = retriever
        self.selection = selection
        self.cfg = pipeline_cfg

    def _max_tokens(self, step: str) -> int:
        return int(self.cfg.get("steps", {}).get(step, {}).get("max_tokens", 2000))

    def _window(self, chain: list[str], step: str) -> tuple[int | None, int]:
        """(context_window, output cap) of the first model in the chain that can run: the model the prompt is
        sized for. A smaller fallback is skipped by the router for a prompt it cannot hold."""
        for m in chain:
            cfg = self.router.models.get(m)
            if cfg is not None and cfg.available:
                return cfg.context_window, min(self._max_tokens(step), cfg.max_output_tokens)
        return None, self._max_tokens(step)

    def _echo_chars(self, chain: list[str], step: str) -> int:
        return _ECHO_CHARS_SMALL if self._window(chain, step)[0] else 6000

    def _fit_excerpts(self, scenario: str, analysis: dict, retrieved: list, chain: list[str], stats: dict):
        """Render the excerpts; with a context_window on the draft model, drop the lowest-ranked excerpts until
        the draft prompt, its output cap and a retry's echo fit. Returns (retrieved kept, excerpts, labels)."""
        def render(rs):
            return prompts.format_excerpts(rs, self.index.authority_order, self.index.as_of, self.index.registry)

        def size(excerpts: str) -> int:
            return ChatRequest(messages=[{"role": "system", "content": prompts.DRAFT_SYSTEM},
                                         {"role": "user", "content": prompts.draft_user(scenario, analysis, excerpts)}]
                               ).estimate_input_tokens()
        excerpts, labels = render(retrieved)
        window, max_out = self._window(chain, "draft")
        if not window:
            return retrieved, excerpts, labels
        room, n = window - max_out - _RETRY_HEADROOM, len(retrieved)
        while n > _MIN_EXCERPTS and size(excerpts) > room:
            n -= 1
            excerpts, labels = render(retrieved[:n])
        if n < len(retrieved):
            stats["excerpts_cut_for_context"] = len(retrieved) - n
            log.info("draft: %d of %d excerpts kept to fit a %d-token context window", n, len(retrieved), window)
        return retrieved[:n], excerpts, labels

    async def _json_step(self, step: str, chain: list[str], system: str, user: str,
                         budget: RequestBudget, models_used: list) -> dict:
        req = ChatRequest(messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                          max_tokens=self._max_tokens(step), json_mode=True)
        res = await self.router.chat(step, chain, req, budget)
        models_used.append({"step": step, "model": res.model_id})
        try:
            return parse_json(res.text)
        except ValueError:
            log.warning("step=%s model=%s returned invalid JSON; repairing", step, res.model_id)
        # One repair attempt on the same model that answered, then the rest of the chain.
        repair = ChatRequest(messages=req.messages + [{"role": "assistant",
                                                       "content": res.text[:self._echo_chars(chain, step)]},
                                                      {"role": "user", "content": prompts.DRAFT_REPAIR
                                                       if step == "draft" else prompts.JSON_REPAIR}],
                             max_tokens=self._max_tokens(step), json_mode=True)
        rest = [res.model_id] + [m for m in chain if m != res.model_id]
        res2 = await self.router.chat(step, rest, repair, budget)
        models_used.append({"step": step + ":repair", "model": res2.model_id})
        try:
            return parse_json(res2.text)
        except ValueError as e:
            if step == "draft":
                # Still cut off: keep the complete items of whichever reply has more of them (the verifier checks
                # each one's citations as usual) rather than fail the whole answer. Not for understand / verify:
                # a cut-off verify reply would silently pass the claims it did not reach.
                saved = [x for x in (salvage_json(res2.text), salvage_json(res.text)) if x]
                saved = [x for x in saved if any(isinstance(i, dict) for k in ("plan", "not_allowed")
                                                 for i in (x.get(k) or []))]
                if saved:
                    log.warning("step=draft: output cut off even after repair; kept the complete items")
                    return max(saved, key=lambda x: sum(len(x.get(k) or []) for k in ("plan", "not_allowed")))
            raise PipelineError(f"step '{step}': model output was not valid JSON after repair") from e

    async def _expand_if_thin(self, draft: dict, analysis: dict, chain: list[str], system: str, user: str,
                              budget: RequestBudget, models_used: list) -> dict:
        """One retry when a draft is too thin for the scenario: at most 2 plan/not_allowed items for 3 or more
        issues found by the understand step. Drafts collapse at random (the same scenario gave 11 items in
        one run and 1 in another, the rest turned into open questions), so open questions do not count as
        coverage. The retry message allows open questions where the excerpts are silent, so a scenario the
        documents do not cover is not pushed to invent rules. Any failure keeps the draft."""
        def n(key):
            return len([i for i in (draft.get(key) or []) if isinstance(i, dict)])
        items, n_issues = n("plan") + n("not_allowed"), len(analysis.get("issues") or [])
        if items > 2 or n_issues < 3:
            return draft
        echo = json.dumps(draft)[:self._echo_chars(chain, "draft")]
        req = ChatRequest(messages=[{"role": "system", "content": system}, {"role": "user", "content": user},
                                    {"role": "assistant", "content": echo},
                                    {"role": "user", "content": prompts.draft_expand(items, n_issues)}],
                          max_tokens=self._max_tokens("draft"), json_mode=True)
        try:
            res = await self.router.chat("draft", chain, req, budget)
            models_used.append({"step": "draft:expand", "model": res.model_id})
            bigger = parse_json(res.text)
        except (BudgetExceeded, AllModelsFailed, ValueError) as e:
            log.warning("thin draft not expanded: %s", e)
            return draft
        grown = len([i for k in ("plan", "not_allowed") for i in (bigger.get(k) or []) if isinstance(i, dict)])
        return bigger if grown >= items else draft

    async def plan(self, scenario: str, budget: RequestBudget, selection: dict[str, StepSelection] | None = None,
                   trace: bool = False, frozen: dict | None = None) -> dict:
        """Answer one scenario: understand -> retrieve -> draft -> check quotes -> LLM support check.

        frozen = {"analysis": ..., "chunk_ids": [...]} replays a saved understand output and its excerpts
        (eval.run --replay): only draft and verify run, so a change to them is measured on identical inputs."""
        t0 = time.perf_counter()
        sel = selection or self.selection
        models_used: list[dict] = []
        stats = {"citations": 0, "bad_quotes": 0, "relabelled": 0, "dropped_items": 0, "llm_unsupported": 0,
                 "superseded_redirected": 0, "superseded_dropped": 0, "quotes_trimmed": 0}

        # 1-2. understand the scenario and retrieve excerpts (or replay saved ones)
        if frozen is not None:
            analysis, retrieved = frozen["analysis"] or {}, self.retriever.from_ids(frozen["chunk_ids"])
        else:
            analysis = await self._understand(scenario, sel["understand"].chain, budget, models_used)
            retrieved = await self._retrieve(scenario, analysis)
        retrieved, excerpts, labels = self._fit_excerpts(scenario, analysis, retrieved, sel["draft"].chain, stats)

        # 3. draft
        draft = await self._draft(scenario, analysis, excerpts, sel["draft"].chain, budget, models_used)
        raw_draft = copy.deepcopy(draft)   # kept to evaluate the unverified answer
        plan_items, not_allowed, questions = _sort_draft(draft)

        # 4a. deterministic check: every quote must be on the page it cites
        plan_items, not_allowed, superseded_only = self._check_quotes(plan_items, not_allowed, labels, stats)
        questions += [_superseded_question(item, sources) for item, sources in superseded_only]

        # 4b. optional LLM check: does each quote support its claim?
        plan_items, not_allowed, rejected, verify_status = await self._verify_support(
            plan_items, not_allowed, sel["verify"], budget, models_used, stats)
        questions += rejected

        # 4c. quotes in the response: at most MAX_QUOTE_WORDS verbatim words (4b judged the full quotes)
        trim_citations(plan_items, stats)
        trim_citations(not_allowed, stats)
        if not plan_items and not not_allowed:
            questions.insert(0, _no_plan_question(draft))

        result = self._response(plan_items, not_allowed, questions, budget, t0, models_used, verify_status, stats)
        if trace:
            result["_trace"] = self._trace(analysis, retrieved, raw_draft, labels, budget, t0, stats)
        return result

    async def _understand(self, scenario: str, chain: list[str], budget: RequestBudget, models_used: list) -> dict:
        """Actors, issues and search queries for the scenario. {} if the output is unusable: retrieval then
        searches with the scenario text alone."""
        try:
            return await self._json_step("understand", chain, prompts.UNDERSTAND_SYSTEM,
                                         prompts.understand_user(scenario), budget, models_used)
        except PipelineError:
            return {}

    async def _retrieve(self, scenario: str, analysis: dict) -> list:
        queries = [str(q) for q in (analysis.get("queries") or []) if q][:MAX_QUERIES]
        queries += [str(i) for i in (analysis.get("issues") or [])][:MAX_ISSUE_QUERIES]
        # Embedding is CPU-bound: run it in a worker thread so the event loop keeps serving other requests.
        return await asyncio.to_thread(self.retriever.search, [scenario] + queries)

    async def _draft(self, scenario: str, analysis: dict, excerpts: str, chain: list[str],
                     budget: RequestBudget, models_used: list) -> dict:
        user = prompts.draft_user(scenario, analysis, excerpts)
        draft = await self._json_step("draft", chain, prompts.DRAFT_SYSTEM, user, budget, models_used)
        return await self._expand_if_thin(draft, analysis, chain, prompts.DRAFT_SYSTEM, user, budget, models_used)

    def _check_quotes(self, plan: list[dict], not_allowed: list[dict], labels: dict, stats: dict):
        """Returns (plan, not_allowed) with only verified citations, and the [(item, sources)] supported only by
        superseded documents."""
        def page_text(d, p):
            return self.index.pages.get((d, p), "")
        plan, sup_plan = check_citations(plan, labels, page_text, stats, self.index.doc_pages)
        not_allowed, sup_na = check_citations(not_allowed, labels, page_text, stats, self.index.doc_pages)
        return plan, not_allowed, sup_plan + sup_na

    async def _verify_support(self, plan: list[dict], not_allowed: list[dict], verify: StepSelection,
                              budget: RequestBudget, models_used: list, stats: dict):
        """Returns (plan, not_allowed, open questions for the rejected claims, status). A rejected claim becomes an
        open question rather than vanishing: a wrong rejection then costs little, and a right one still keeps the
        claim out of the plan. If the check cannot run, the answer is returned unchecked and the status says why."""
        if verify.model == SKIP or not (plan or not_allowed):
            return plan, not_allowed, [], "skipped"
        try:
            plan, not_allowed, rejected = await self._llm_verify(plan, not_allowed, verify.chain, budget,
                                                                 models_used, stats)
        except BudgetExceeded:
            return plan, not_allowed, [], "skipped_budget"   # the answer is already paid for: return it, flagged
        except (AllModelsFailed, PipelineError) as e:
            log.warning("verify step unavailable: %s", e)
            return plan, not_allowed, [], "unavailable"
        questions = [{"question": claim,
                      "why_unclear": "The verification step found the cited text does not clearly "
                                     f"support this ({reason or 'no reason given'})."}
                     for claim, reason in rejected]
        return plan, not_allowed, questions, "done"

    def _response(self, plan, not_allowed, questions, budget: RequestBudget, t0: float, models_used: list,
                  verify_status: str, stats: dict) -> dict:
        return {
            "plan": [{"step": str(i.get("step", "")), "why": str(i.get("why", "")), "citations": i["citations"]}
                     for i in plan],
            "not_allowed": [{"what": str(i.get("what", "")), "alternative": str(i.get("alternative", "")),
                             "citations": i["citations"]} for i in not_allowed],
            "open_questions": [{"question": str(i.get("question", "")), "why_unclear": str(i.get("why_unclear", ""))}
                               for i in questions if i.get("question")],
            "usage": {
                "cost_usd": round(budget.spent_usd, 6),
                "input_tokens": budget.input_tokens,
                "output_tokens": budget.output_tokens,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "as_of_date": str(self.index.as_of),
                "models": models_used,
                "verification": {"llm_check": verify_status,
                                 **{k: v for k, v in stats.items() if k != "dropped"}},
            },
        }

    @staticmethod
    def _trace(analysis: dict, retrieved: list, raw_draft: dict, labels: dict, budget: RequestBudget, t0: float,
               stats: dict) -> dict:
        """What evaluation and debugging need beyond the response: inputs, the unverified draft, every call."""
        return {
            "analysis": analysis,
            "retrieved": [{"label": f"C{n}", "chunk_id": r.chunk.chunk_id, "document": r.chunk.document,
                           "page": r.chunk.page}
                          for n, r in enumerate(retrieved, 1)],
            "raw_draft": raw_draft,
            "labels": {k: {"document": r.chunk.document, "page": r.chunk.page} for k, r in labels.items()},
            "nominal_cost_usd": sum(c.cost_usd for c in budget.calls),
            # wall time plus the original duration of calls served from cache
            "nominal_latency_ms": round((time.perf_counter() - t0) * 1000
                                        + sum(c.latency_ms for c in budget.calls if c.cached), 1),
            "calls": [{"step": c.step.split(":")[0], "model": c.model_id, "in": c.input_tokens,
                       "out": c.output_tokens, "cached": c.cached} for c in budget.calls],
            "dropped": stats.get("dropped", []),
        }

    def _source(self, document: str) -> str:
        """How the verifier sees a quote's document: number, issuer and type, and the date it is in force from
        (so a claim about when a rule applies can be judged against that date)."""
        m = self.index.doc_meta(document)
        kind = (str(m.get("doc_type") or m.get("issuer") or "document").replace("_", " ")
                .replace("sebi", "SEBI").replace("nse", "NSE").replace("faq", "FAQ"))
        return f"D{document.split('_')[0]} ({kind}, in force from {m.get('in_force_from') or m.get('date') or '?'})"

    async def _llm_verify(self, plan_items, na_items, chain, budget, models_used, stats):
        """LLM support check. Returns (kept plan, kept not_allowed, [(claim text, reason)] rejected)."""
        vcfg = self.cfg.get("steps", {}).get("verify", {})
        ctx_chars = int(vcfg.get("context_chars", 200))
        ctx_max_words = int(vcfg.get("context_max_quote_words", 15))
        claims, texts = [], {}
        for prefix, items, key in (("P", plan_items, "step"), ("N", na_items, "what")):
            for n, it in enumerate(items, 1):
                reason = it.get("why", "") or ("Forbidden; alternative: " + str(it.get("alternative", "")))
                text = f"{it.get(key, '')}. {reason}"
                # how a rejected claim is reported: say WHAT was not confirmed (a rejected prohibition must
                # not read like a permission)
                lead = "Not confirmed by the cited text" if prefix == "P" else "Not confirmed that this is forbidden"
                texts[f"{prefix}{n}"] = f"{lead}: {it.get(key, '') or text}"
                # Context only for short quotes (headings, clause numbers, fragments): a long quote
                # carries its own meaning, and context on every quote doubled the verify step's tokens.
                evidence = [{"quote": c["quote"],
                             "context": quote_context(c["quote"], self.index.pages.get((c["document"], c["page"]), ""),
                                                      ctx_chars) if len(c["quote"].split()) <= ctx_max_words else "",
                             "source": self._source(c["document"])}
                            for c in it["citations"]]
                claims.append({"id": f"{prefix}{n}", "claim": text[:600], "evidence": evidence})
        out = await self._json_step("verify", chain, prompts.VERIFY_SYSTEM,
                                    prompts.verify_user(claims, self.index.as_of), budget, models_used)
        verdicts = {str(r.get("id")): (bool(r.get("supported", True)), str(r.get("reason", ""))[:200])
                    for r in out.get("results", []) if isinstance(r, dict)}
        rejected: list[tuple[str, str]] = []

        def keep(prefix, items):
            kept = []
            for n, it in enumerate(items, 1):
                ok, why = verdicts.get(f"{prefix}{n}", (True, ""))
                if ok:
                    kept.append(it)
                else:
                    stats["llm_unsupported"] += 1
                    stats.setdefault("dropped", []).append(it.get("step") or it.get("what"))
                    rejected.append((texts[f"{prefix}{n}"], why))
            return kept

        return keep("P", plan_items), keep("N", na_items), rejected
