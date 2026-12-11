# Earlier runs kept as evidence

These files back statements in the main README. They are not current results: those are `reports/eval.*`
(see the README's Results section).

- **`eval_v1.*`: the first judging of the baseline.** These are the baseline answers (Nemotron-ultra on every step,
  before tuning), graded by the first version of the judge: one key point per bundled requirement, and no "complete"
  verdict.
  - Result: quality 0.794, accuracy 0.728.
  - The same answers re-graded with the stricter judge and split key points are `reports/eval_baseline.*`
    (0.743 / 0.646).
  - The 40-point hand check (`reports/handcheck.csv`) was drawn from these answers.
  - The verdicts here number key points as the answer key stood before bundled points were split. So
    `python -m eval.compare` against later runs would pair the wrong points; use `eval_baseline.*` for comparisons.
- **`think_test.json`: the drafter "thinking" trial.** Five hard scenarios (S03, S09, S10, S11, U05) were drafted
  with Nemotron-ultra's reasoning on (`|on`) and off (`|off`). Each entry has the answer and the time taken. One "on"
  call (S11) failed with a provider 429.
  - On the four scenarios answered both ways, reasoning-on answers have 21 plan and not-allowed items in total,
    against 40 with it off.
  - That is why reasoning stays off (README, Pipeline: "What was measured while building this").
