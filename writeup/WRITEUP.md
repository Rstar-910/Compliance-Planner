# Compliance Planner: write-up

Repository: https://github.com/Rstar-910/Compliance-Planner. Numbers are from `reports/`: 48 eval scenarios (28 dev, 20 held-out, 14 of them written after the review submission), one judge (GPT-OSS-120B), 95% bootstrap intervals over scenarios, comparisons paired scenario by scenario. An engineering exercise, not legal advice.

## 1. Pipeline, and how documents are prepared and found

**understand → retrieve → draft → verify.** The LLM is trusted only to read and write. Pages, quotes and which document is in force are all checked by code. Each LLM step is a slot the optimiser fills.

- **Preparation** (`ingest`, at image build). PDFs are extracted page by page; DOCX pages follow Word's stored page breaks. Each fix answers a problem the documents actually have: struck-out redline text is dropped (doc 16, 142k characters); "Prior to the substitution…" footnotes are cut, so old wording is never cited as current; OCR text replaces the text layer where it finds words the layer lacks (doc 03's "hosted on brokers' cloud servers" extracts as "hosted servers"); clause numbers are rejoined to their text. Chunks start at clause numbers and never cross a page, so every citation has an exact page.

- **Supersession map** (`data/supersession.yaml`, hand-checked). It records each document's date and status, what replaces or amends what, and the authority order (SEBI regulations > SEBI circulars > NSE circulars > NSE FAQ). Statuses are recomputed for `AS_OF_DATE`, so a document not yet in force is never retrieved.

- **Retrieval** (no LLM). Each search query from understand runs on BM25 and on a local embedding model (bge-small, ONNX, no API key); the two rankings are fused with RRF. The draft sees 28 excerpts, one per page, plus the next clause on the same page for the 6 best hits, because a rule often continues there. Superseded documents rank lower and pull in their replacement's matching text.
- **Draft.** Produces plan / not_allowed / open_questions. Every item cites an excerpt and a verbatim quote. Documents are listed newest in force first, with their amend links.
- **Verify.** Deterministic checks first: each quote must be on the cited page; the document and page come from the chunk, never from the model; a citation to a superseded document moves to the same wording in its replacement, or is dropped. Then an LLM check that each quote supports its claim, given each document's in-force date. A rejected claim becomes a "Not confirmed" open question instead of disappearing.

- **Tried and dropped, all measured:** local rerankers (no recall gain, +4–8 s), drafter "thinking" (less complete answers), bge-base (no gain, 4× slower), Docling (slow, 1.3 GB, drops clause numbers).

## 2. How the model search works, and its results

`optimize` runs the strongest combination as a reference and predicts every other combination's cost from its tokens per step. It then tries cheaper models one step at a time, biggest cost share first: each candidate is screened on 6 dev scenarios and pruned if quality + 1 SE is below the bar (0.8); survivors run all 28 dev scenarios. One hard budget covers pipeline and judge calls; responses are cached per (model, prompt), so shared steps are never paid twice, and a model whose daily quota runs out is skipped while the search continues.

It tried 9 models from 3 providers and spent $0.21, graded by MiniMax (Groq's free tier could not carry the search).

| understand | draft | verify | scenarios | quality | cost / answer | p50 | result |
|---|---|---|---|---|---|---|---|
| Nemotron-ultra | Nemotron-ultra | Nemotron-ultra | 28 | 0.806 | $0.0124 | 77 s | reference, meets bar |
| ultra | Nemotron-bolt / -lightning / GPT-OSS-20B | ultra | 6 | 0.51–0.68 | $0.0024–0.0046 | 28–49 s | pruned |
| ultra | Gemini Flash-Lite | ultra | 28 | 0.803 | $0.0035 | 28 s | passed |
| ultra | Flash-Lite | skip | 28 | **0.816** | **$0.0020** | 14 s | **passed: chosen** |
| 8 other models | Flash-Lite | skip | 6 | 0.62–0.74 | $0.0012–0.0021 | 9–47 s | all pruned |

**A confirmation run with the main judge changed the decision.** On all 34 scenarios the chosen combination scored 0.773 [0.71, 0.83], with held-out 0.708: below the bar, losing most on amended, not-allowed and unsettled scenarios. So the shipped selection is the reference, Nemotron-ultra on every step. The current version scores **0.815 [0.76, 0.87]** on all 48 scenarios (dev 0.84, held-out 0.79), with accuracy 0.72 and citation recall 0.95. The cheap combination ships as a budget profile (`SELECTED_CONFIG=config/selected.budget.yaml`).

## 3. Cost per answer before and after optimisation

**Before (the reference): $0.0121 per answer.** 74% of it is the draft (8.3k input tokens, from the 28 excerpts), 20% the LLM verify and 5% understand.

**After (the optimiser's choice): $0.0020 per answer (−84%).** Two things drove the change:
- the draft moved to Gemini Flash-Lite, 6× cheaper per token;
- the LLM verify was skipped; the deterministic quote checks still run.

Median latency fell from 43–77 s to 14 s. We still ship the reference, because the cheap profile is 0.05 below the bar under the main judge; switching profiles is one environment variable. Tuning the pipeline (more excerpts, an expand retry) raised cost from $0.0103 to $0.0121 per answer. It bought +0.071 [+0.014, +0.133] quality on dev, measured scenario by scenario against the baseline. Since the review submission, the extra clauses raised it to $0.0145 (+20%), for +0.032 [−0.014, +0.080] quality over the 48 scenarios.

## 4. A wrong answer, how we caught it, and what we changed

**The scenario (S10):** a research analyst serving only mutual funds and insurers wants to stop recording calls from December 2026. Can it?

**What the rule says.** The amended RA Regulations (doc 14 p.21) require "records of communication including emails, call recordings… with all clients", followed by: "Provided that the requirement to maintain call recordings of communications with clients which are institutional investors shall not be mandatory."

- **The wrong answer** (baseline run): "Continue maintaining call recordings for all clients including institutional investors", citing the Feb 2026 master circular. Every quote was verbatim and on its page, so the deterministic check passed it. This was a wrong reading, not an invented citation.
- **How we caught it.** Each eval scenario lists false statements a correct answer must not make; the judge flagged this answer for "Call recordings remain mandatory for institutional investor clients", and a hand check of 40 judge verdicts confirmed it.
- **What we changed.** The draft prompt now lists documents newest in force first, with amend links. It also states precedence: a later or higher-ranked document wins on the point it changes, and an amended document still applies elsewhere.
- **Two later runs** fell short: one cited doc 14 p.21 (the right page) but read the main clause without its proviso; the next drafted the right answer, but the LLM verifier rejected it because the quote does not mention December 2026 (safe, but not useful).
- **We gave the verifier each document's in-force date.** S10 still flips: it was right in 2 of the 5 runs made while building the current version, and the final run again follows the February master circular. Every quote is faithful, so no verify check can catch it: the drafter chose the older document. The fix belongs in the draft step, and draft replay (section 6) can now test it on fixed excerpts.

## 5. What broke under parallel load or provider failure, and the fixes

These problems were found by an in-process load suite (the real app against a fake provider, with compressed time) and a chaos run against the container.

- **Overload: every request started, none finished.** With 20 requests and capacity for 3, first-come-first-served queues let each new request's first step jump ahead of the later steps of running requests: 0 of 20 finished, and all 20 paid for a first call. *Fix:* waiting calls are served earliest deadline first, and a request that cannot be served in time gets a 429 with `Retry-After` before spending anything. *Now:* 3 of 20 complete (the maximum possible), and 17 get 429.
- **The budget refused requests while money was left.** Each in-flight call reserves its worst-case cost, and a draft reserves about twice what it costs. So parallel drafts locked out requests that could have been paid for. *Fix:* a request waits for reservations to settle, up to its deadline. With $0.15 for 30 requests, 20 now answer instead of 12, using 95% of the budget instead of 60%; the budget is never crossed.
- **A long `Retry-After` stalled every request for 60 s.** A primary model returned 429 with `Retry-After: 60`, and later steps queued behind it. *Fix:* if the expected wait exceeds the queue limit, the call falls back to the next model at once.
- **Free-tier surprises.** Groq's daily token cap stopped the optimiser mid-run (*fix:* the candidate is skipped and the search continues). Gemini's hidden thinking tokens truncated its JSON (*fix:* a capped reasoning effort).
- **Our own second job tripped the provider.** A verifier measurement (many short calls) on the same NVIDIA key during the final eval was followed by 8 minutes of 429s, and 23 of 48 answers failed (fallback is off when measuring, so every answer is Nemotron-ultra's). NVIDIA throttles short calls well below the 40 requests a minute configured. The 23 were re-run from the same commit and merged (`eval.merge` refuses runs whose code, configs or answer key differ), and the measurement now sends one call at a time and retries failed batches after a pause.
- **Chaos run** (concurrency 30, 60 requests, every step's primary model broken: down, rate-limited, flaky, or hanging): 60 of 60 answered; the rate-limited model peaked at exactly its configured 25 requests per minute; server spend equals the sum of the per-response `X-Cost-USD` headers.

## 6. What I would do next with another week

**Done since the review submission:** 14 new held-out scenarios, and step-wise evaluation. End-to-end runs are too noisy to judge a change. Sampled 3 times on 27 dev scenarios, the understand step never wrote the same queries twice, and their page recall moved by 0.10 between samples, so single scenarios move by up to ±0.37 between runs. Two runs that differ only in the cut-off repair differ by −0.045 [−0.145, +0.039] on the same 19 scenarios. Each step is now measured with the others held fixed:
- **Retrieve**, from frozen queries, with no model calls: is the sentence stating the rule among the excerpts, not just its page? The next-clause change raised this from 8 to 13 of 18 labelled key points, while page recall stayed at 0.93.
- **Draft**, replayed on frozen excerpts (`eval.run --replay`), so two drafters are compared on identical inputs.
- **Verify**, on 42 hand-labelled claims from real runs: it rejected 1 of 20 supported claims (a hard case whose two quotes disagree) and kept 4 of 22 unsupported ones, with the same verdicts in all 3 runs. But 2 claims it had rejected inside their full answer were kept when checked with fewer claims, so a verdict likely depends on what shares the call.

Next:
- **Plan coverage.** Plan key points score 0.63, against 0.88 for prohibitions, and they are 131 of the 171 key points: the biggest lever on accuracy. I'd draft per issue, so multi-part scenarios aren't cut short.
- **A stable understand step** (for example, merging the queries of two samples), then two or three runs per configuration.
- **Precedence in the draft** (S10), tested with draft replay on the amended scenarios, the weakest category (0.70).
- **Latency and cost.** The median is 49 s with Nemotron-ultra. A stronger cheap drafter, or routing per scenario (cheap first, escalating when verification drops claims), could bring the budget profile (14 s, $0.002) over the bar.
