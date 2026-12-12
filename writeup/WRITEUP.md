# Compliance Planner: write-up

Code: https://github.com/Rstar-910/Compliance-Planner. All numbers come from the files in `reports/`. I test on 48 scenarios: 28 "dev" scenarios that I tuned on, and 20 "held-out" ones that I kept aside to check I didn't overfit. One model (GPT-OSS-120B) grades every answer. Scores are shown with a 95% range in brackets, which says how much the score could move with a different set of scenarios. When I compare two versions, I compare them on the same scenarios. Quality = 0.6 × accuracy + 0.2 × citation recall + 0.2 × (1 − hallucination rate); the README explains each part. This is an engineering exercise, not legal advice.

## 1. Pipeline, and how documents are prepared and found

There are four steps: understand → retrieve → draft → verify. My main rule: the LLM only reads and writes. Anything code can check, such as page numbers, quotes and which document is in force, is checked by code. Each LLM step can use a different model, and the optimiser picks it.

**Preparing the documents.** When the Docker image is built, the documents are split into pages and small chunks. Most of the cleanup fixes real problems in these files. Doc 16 contains deleted text shown with strike-through (142k characters), so I remove it. Some footnotes quote old wording ("Prior to the substitution…"), so I cut them, or the old rule would look current. Some PDFs are missing words in their text (doc 03's "hosted on brokers' cloud servers" comes out as "hosted servers"), so for those pages I use OCR, which reads the text from the page image. A chunk never crosses a page, so every citation points to an exact page.

**Which document is in force.** I read the documents and wrote a file by hand (`data/supersession.yaml`) that records each document's date, which document replaces or amends which, and which source wins when two disagree: SEBI regulations, then SEBI circulars, then NSE circulars, then the NSE FAQ. A document that isn't in force yet is never used.

**Retrieval** uses no LLM. Each search query from the understand step runs two searches: keyword search (BM25) and meaning-based search with a small embedding model that runs locally. I merge the two ranked lists into one. The drafter then gets 28 excerpts, one per page, plus the next clause after the 6 best hits, because a rule often continues in the next clause. Old, replaced documents rank lower, and the matching text from the document that replaced them is added.

**Draft and verify.** The drafter writes the plan, what is not allowed, and open questions. Every item must cite an excerpt with an exact quote. Code then checks each quote: it must really be on the cited page, and the document name and page number come from our index, never from the model. A quote from a replaced document is swapped for the same wording in the new document, or removed. Finally, an LLM checks that each quote actually supports its claim. If it doesn't, the claim is moved to the open questions instead of being deleted.

I also tried a few things and dropped them because they didn't help: a reranking model (no better results, 4–8 s slower), letting the drafter "think" first (shorter, less complete answers) and a bigger embedding model (no better, 4× slower).

## 2. How the model search works, and its results

`optimize` first runs the strongest model on every step. That run tells it how many tokens each step uses, so it can work out what any other combination of models would cost. It then tries cheaper models, one step at a time. Each candidate first runs on 6 scenarios; if it is clearly below the 0.8 quality bar, it is dropped early to save money. The ones that look good run all 28 dev scenarios. The whole search has a hard spending limit, and answers are cached, so the same call is never paid for twice. It tried 9 models from 3 providers and spent $0.21.

| understand | draft | verify | scenarios | quality | cost / answer | p50 | result |
|---|---|---|---|---|---|---|---|
| Nemotron-ultra | Nemotron-ultra | Nemotron-ultra | 28 | 0.806 | $0.0124 | 77 s | reference, meets bar |
| ultra | Nemotron-bolt / -lightning / GPT-OSS-20B | ultra | 6 | 0.51–0.68 | $0.0024–0.0046 | 28–49 s | dropped early |
| ultra | Gemini Flash-Lite | ultra | 28 | 0.803 | $0.0035 | 28 s | passed |
| ultra | Flash-Lite | skip | 28 | **0.816** | **$0.0020** | 14 s | **passed: chosen** |
| 8 other models | Flash-Lite | skip | 6 | 0.62–0.74 | $0.0012–0.0021 | 9–47 s | dropped early |

(p50 is the median time per answer. "skip" means the LLM check in verify is turned off; the code checks still run.)

A second check changed my decision. The search was graded by a cheaper model (MiniMax), because Groq's free tier couldn't handle it. When I re-checked the chosen combination with my main grader on all 34 scenarios I had then, it scored 0.773, below the bar (0.708 on held-out). So I kept Nemotron-ultra on every step. The current version scores **0.815 [0.76, 0.87]** on all 48 scenarios (dev 0.84, held-out 0.79), with accuracy 0.72 and citation recall 0.95. Held-out is lower because of its topics: the 6 held-out scenarios without research-analyst rules score 0.95, and the other 14 score 0.72. Research-analyst rules make up 43% of the correct citations in those 14, but only 4% in dev, so I hadn't tuned for them. The cheap combination is still available as a "budget" setting.

## 3. Cost per answer before and after optimisation

With Nemotron-ultra on every step, an answer costs $0.0121. The draft step is 74% of that, because it reads the 28 excerpts (about 8,300 tokens); the LLM check is 20% and understand 5%. The optimiser's choice costs $0.0020, 84% less, for two reasons: the draft moved to Gemini Flash-Lite, which is 6× cheaper, and the LLM check is skipped. The median time also fell from 43–77 s to 14 s. I still use the expensive setting because the cheap one is 0.05 below the bar; switching takes one setting.

Better answers also cost more. More excerpts and a retry for too-short drafts raised cost from $0.0103 to $0.0121 and quality by +0.071 on dev. Adding the next clause raised cost to $0.0145 (+20%) and quality by +0.032.

## 4. A wrong answer, how I caught it, and what I changed

Scenario S10: a research analyst whose only clients are mutual funds and insurers wants to stop recording calls from December 2026. The newer RA Regulations (doc 14, page 21) say call recordings must be kept "with all clients", but then make an exception: recording calls with institutional investors "shall not be mandatory". Mutual funds and insurers are institutional investors, so they can stop.

An early run answered "Continue maintaining call recordings for all clients including institutional investors", citing an older document from February 2026. Every quote was real and on its page, so the code checks passed it. The model hadn't invented anything; it had used the older document. I caught it because each test scenario also lists wrong statements a good answer must not make, and the grader flagged this one. A hand check of 40 of the grader's verdicts confirmed it.

My first fix was in the draft prompt: documents are now listed newest first, and the prompt says the newer or higher-ranked document wins. The next two runs still missed. One cited the right page but ignored the exception. The other got it right, but the LLM check rejected it because the quote doesn't mention December 2026. So I also told the LLM check when each document came into force.

S10 is still unstable: it was right in 2 of 5 runs, and the final run used the older document again. The quotes are always real, so the checks can't catch it; the problem is which document the drafter picks. The next fix belongs in the draft step.

## 5. What broke under parallel load or provider failure, and the fixes

I found these with load tests (the real app against a fake model provider that I can make slow or broken) and a "chaos" test against the running container.

- **Under heavy load, no request finished.** With 20 requests and room for only 3, new requests kept jumping ahead of requests already halfway done. 0 of 20 finished, and all 20 paid for their first call. Now the request closest to its deadline goes first, and a request that can't finish in time gets an immediate "busy, retry later" (429) before spending anything. Now 3 of 20 finish (the most possible) and 17 get a 429.
- **The budget refused requests while money was left.** Before each call, the system sets aside the most it could cost, and a draft usually costs about half of that. So drafts running in parallel blocked requests that could have been paid for. Now a request waits a little for those amounts to be settled. With $0.15 for 30 requests, 20 are answered instead of 12, and the budget is never exceeded.
- **One slow provider held everything up for 60 s.** A provider said "retry in 60 s", and later steps waited behind it. Now, if the wait is too long, the call moves to the next model straight away.
- **Free-tier limits.** Groq's daily token limit stopped the optimiser halfway, so a model that hits its limit is now skipped. Gemini's hidden "thinking" used up its output space and cut off its answer, so I limited the thinking.
- **I overloaded the provider myself.** During the final evaluation I ran another test on the same NVIDIA key, and 23 of 48 answers failed with rate-limit errors. I re-ran them on the same code and merged the results, and my tests now send one call at a time.
- **Chaos test** (30 requests at a time, 60 in total, with the main model of every step down, rate-limited, failing at random or hanging): all 60 were answered, the rate-limited model never went over its limit of 25 requests per minute, and the total cost the server recorded matched the sum of the costs it reported per request.

## 6. Step-wise evaluation and next steps

Running the whole pipeline is too random to judge one change. The understand step writes different search queries every time, so a single scenario's score can move by up to ±0.37 between runs. So I also test each step on its own, with the others fixed:
- **Retrieve:** with saved search queries, does the sentence stating the rule reach the drafter? Adding the next clause raised this from 8 to 13 of 18 key points checked by hand.
- **Draft:** two drafters can be compared on exactly the same excerpts (`eval.run --replay`).
- **Verify:** on 42 claims labelled by hand as supported or not, the LLM check wrongly rejected 1 of 20 good claims and wrongly accepted 4 of 22 bad ones, the same in all 3 runs.

What I would work on next:
- **Plan steps.** They score 0.63, against 0.88 for "not allowed" items, and they are 131 of the 171 things checked, so they matter most. I'd draft one issue at a time so long scenarios don't get cut short.
- **More research-analyst scenarios in dev**, since that's where the held-out gap comes from.
- **A more stable understand step,** for example by combining the queries from two runs.
- **Picking the newer document in the draft** (like S10), tested on the amended scenarios, the weakest group (0.70).
- **Speed and cost.** Answers typically take 49 s with Nemotron-ultra. A better cheap model, or trying the cheap model first and switching only when the checks remove claims, could make the budget setting (14 s, $0.002) good enough.
