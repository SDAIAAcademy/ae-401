# Changes

## 2027.5.1 (2026-12-24)

No slide, lab, data, outcome or question changed.

- The audience line now opens with "Practitioners", the word the Academy uses for people who do, or are training to do, the hands-on work of a field. It said "Specialists". Who the course is for has not changed.

## 2027.5.0 (2026-12-20)

The course promises only what it has. No topic, lab, data, outcome or answer changes.

- Removed: the supervised entry and exit checks, which had no paper. Their 20% of the marks goes to the other two parts in proportion: the capstone rubric is now 75% (was 60%) and the live defence 25% (was 20%). The points inside the rubric are unchanged.
- Changed: passing is 70% overall and at least 60% on the capstone rubric. The second floor, 60% on the supervised check, goes with the check. AI stays off for the hand sizing of Labs 1.1 and 1.2.
- Replaced: "guided pre-work", which had no file, with a short list in the README of what to revise before Day 1.

## 2027.4.1 (2026-12-20)

Corrections. Each lab figure below was checked against the full-size run of its lab. Slide ids, checkpoint keys, outcomes, trace and evaluation data, and what the labs compute are unchanged.

- Fixed: figures that came from the smaller quick mode now come from the full-size labs the room runs: `three-limits` (24 and 25 preemptions, was 14 and 13); `queueing-signature`, `cap-sweep`, `preemption-signature` and `two-faults-opposite-fixes` (Lab 2.1); `interference-measured`, `budget-trade-off`, `third-diagnosis` and `day-2-recap` (Lab 2.2: attainment from 24% to 94%, was 27% to 96%). The conclusions hold. The stored results of Labs 2.1 and 2.2, used when an exercise is left unfinished, follow the same sizes.
- Fixed: `closed-loop-hides-the-queue` gives 2.31 requests per second for the two minutes it replays (was 2.13, the mean of the busiest hour).
- Fixed: the notes of `compile-queue` say that the wave brings fewer actions than the compiler can serve, 0.40 a second against 0.63, and that the queue comes from actions that arrive together.
- Fixed: the long evaluation items carry documents of 6,000 to 16,000 tokens (was 10,000), in `long-context-loss` and Lab 3.2.
- Fixed: the chart of `the-knee` has the arrival rates that were replayed, 1.85 to 3.00 requests per second (was 1.6 to 2.6).
- Fixed: `who-pays` says that nearly half of the long answers are document questions (was: event terms and access rules, and the hardest questions, which the trace does not show).
- Fixed: Lab 3.3 gives the gain of speculation at low load as about 18% (was 15%). Lab 4.2 names its 36% as a share of all conversations.
- Changed: the notes of `pipeline-stages` and Lab 4.4 follow the current vLLM page, which suggests trying pipeline parallelism on cards without NVLink.
- Changed: two practice questions: `q-lo3-budget` states how the team chooses between budgets, and the counts in `q-lo4-compile-queue` fit a compiler that takes 1.6 s a grammar. The keys are the same.

## 2027.4.0 (2026-12-20)

Revised to the pacing standard: the course stands on its own, names each term after the problem it solves, and shows its points step by step, with the question asked before its answer. Slide ids, checkpoint keys, outcomes, measured figures, data and lab code are unchanged.

- Added: two slides on day 1, `course-map` (the week on one page) and `course-assumes` (five ideas the course expects: token, weights, accelerator, inference engine and batch, percentile). The agenda of day 1 moves up beside the map.
- Added: 65 terms, each defined once where the room first meets it (`terms` in course.json). Day 2 recalls the prefix cache and the cache salt in one line on `adapter-in-hash`.
- Changed: content slides reveal in steps, five at most, and the notes say what each press shows and what to ask before it. Headings, kickers and highlighted rows that gave an answer away are now questions or neutral labels.
- Changed: lab and task numbers moved from the kickers to the notes; other courses are named only in the notes, as places to go deeper.
- Changed: `quality-by-language`, `tokens-per-step` and `long-context-loss` show English before Arabic; `allreduce-bill` shows the all-reduce before the step; `pipeline-stages` gives both transfers in milliseconds.
- Changed: the day 4 notes say that one L4 went from 0.16 to 2.5 good requests a second, a factor of about sixteen (was seventeen), and that losing one of three replicas moves most conversations under the lab's hash (was a third).
- Changed: the one-line session summaries on the agenda slides no longer state the result that the session is about to measure.
- Changed: day 2 tightened to at most 2,600 words.
- Changed: the capstone deck speaks of the day 1 deployment (was Monday's) and of the head of visitor digital services (was the Director).
- Changed: `long-context-loss`, `paired-difference` and the capstone answer key give the loss on long Arabic documents as −4.85 points, 5 items in 103 (was −4.8, the difference of two rounded scores); the English one is −0.92.
- Changed: `topology-decision` shows its four questions and reveals the answers and the rule.
- Changed: `bracket-prediction`, Lab 3.4 task 4 and the capstone answer key name the loads that the two runs replay, 3.0 and 5.6 requests per second, 91% and 170% of the predicted 3.31 (was 80% and 150%, the factors that set the replay speed). The knee lies between the two runs (was between the prediction and 150%). The runs and their results are the same; only text and messages change.

## 2027.3.0 (2026-12-15)

- Changed: the course keeps to the serving engine. Prompt layout for prefix caching, semantic caching, routing by difficulty and cost per successful request are taught in AE-312 (now a prerequisite); autoscaling and cold starts in AE-307; distillation in AE-310; input resizing on the device in AE-206.
- Changed: day 2, session 3 is now "Many adapters on one base model": adapter slots sized before the cache, `--max-loras` and `--max-lora-rank`, one slot serialising the tenants, the adapter in the block hash, adapters against merged models. Lab 2.3 is now `D2_3_serve_tenant_adapters.ipynb`.
- Changed: day 2, session 4 is now "Structured output in the decoder": a grammar compiled to a token mask, the mask on or off the critical path, the compile queue of per-request schemas, indented output against the answer cap, good actions. Lab 2.4 is now `D2_4_price_json_constraints.ipynb`.
- Changed: day 3, session 1 is now "Quantised weights in the engine": new slides `kernel-paths` (4-bit weight-only unpacks to 16 bits; FP8 multiplies in 8 bits) and `format-crossover` (above 107 tokens a step 4-bit is slower than FP8); Lab 3.1 adds the step-time crossover.
- Changed: day 3, session 4 is now "Choosing the accelerator for the workload" (T4, L4, L40S: fit, decode and prefill capacity, cost per request at full use, a prediction bracketed by a run, a spare card). Lab 3.4 is now `D3_4_choose_card_workload.ipynb`.
- Changed: day 4, session 3 is now "Queueing, answer length and the tail" (Little's law on the engine log, the knee, shortest predicted answer first, noisy predictions, aging). Lab 4.3 is now `D4_3_queue_tail_policy.ipynb`.
- Changed: day 4, session 4 is now "One model on two cards" (tensor parallelism against two replicas: cache, all-reduce per step, link sensitivity, pipeline stages, one failure domain). Lab 4.4 is now `D4_4_tensor_parallel_or_replicas.ipynb`.
- Removed: the photo-upload slides of day 1, session 3 and `labs/_tools/stage_timings.py`; `labs/scaling_sim.py`; `data/paraphrase_pairs.jsonl`; the distilled student in Lab 1.1 (now Qwen3-1.7B).
- Added: to the simulator, adapter slots, constrained decoding, queue order by predicted length with aging, tensor parallelism; `data/engine_features.json` (synthetic) and the L40S sheet. Outcomes LO4, LO5 and LO6, the capstone brief and rubric notes follow the new sessions.
- Added: 25 exam-style practice questions; 22 practice questions lengthened with figures and context; 9 questions of removed sessions removed. Every question links to a slide.
- Changed: the case uses descriptions instead of invented names: "a national events authority (the case organisation)" and "the visitor assistant"; the three tenants are an arts festival, a concert series and a heritage week (data keys `arts_festival`, `concerts`, `heritage_week`; adapter set `heritage_week_retrained_16`). Day 1's case slide has the new id `case-visitor-assistant`. The trace and every result are unchanged.
- Added: sources for vLLM LoRA, structured outputs and parallelism, LoRA, Punica, S-LoRA, Outlines, XGrammar, Megatron-LM, Fu et al. 2024, Little 1961, Kingman 1961, the NVIDIA L40S sheet and NCCL tests; removed Hinton et al. and KEDA.
- Fixed (review): Lab 1.3 no longer checks the single request against fixed wall-clock bounds, which failed on a busy laptop; it sends the request three times and checks that the fastest first token and end to end are never faster than the simulator's own request and that the first token carries the prefill (against the median TPOT, since the tokens behind a late first token arrive in a burst). `where-the-time-went` shows the full-mode figures (29 seconds) and the notes of `measure-from-the-stream` follow the new check.
- Fixed (review): `by-workload` shows 2.58 summaries a second for the L40S in 8 bits (was 1.02, the cost column).
- Added (review): AE-310 is a prerequisite (adapters are its subject); recalls of AE-310 on `lora-in-one-slide`, AE-202 and AE-203 on `grammar-to-mask`, AE-307 and AE-205 on `next-season`, AE-205 on `spare-card` and `the-knee`, AE-307 on `littles-law`, AE-206 in the notes of `iteration-level-scheduling`. The README's outcomes, prerequisites, data and practice count follow course.json; the labs README names the six recorded variants.
- Fixed (review): the figures of Labs 1.3 and 1.4 on the slides are those of the full-size labs the room runs, not of quick mode: `throughput-rose-goodput-fell` (now "From 2 to 24 users, throughput more than doubled and goodput fell to zero"), the 6-user row of `the-knee`, `baseline-curve` and its figure, `capacity-claim` (0.16 ± 0.02 at 6 users, thirteen times short of the peak), the wrap-ups of days 1 and 4, `yesterday-in-one-slide` and `review-checkpoint` of day 2, and the capstone answer key. The reference run of Lab 1.4 now uses 160 requests per repeat, like the supplied levels.

## 2027.2.0 (2026-11-24)

- Added: stage timings of a photo question read from the client's clock, where the upload of a full-size photo dominates the time to first token, and the fix of resizing on the phone confirmed by a rerun: `photo-upload-dominates`, `resize-on-the-phone`, and a parallel case where the queue dominates instead, `same-table-other-decision` (day 1, session 3).
- Added: the script that computes these tables, `labs/_tools/stage_timings.py`.
- Added: a practice question on photo upload time, `q-lo3-photo-upload`.
- Reworded: `three-clocks` (time to first token includes any upload); tightened `closed-loop-users` and the notes of `measure-from-the-stream` (day 1).
