---
course: "Inference Performance and Cost Engineering"
code: "AE-401"
version: "2027.3.0"
deck: "day3"
day: 3
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ae-401/slides/day3.html"
---

# Inference Performance and Cost Engineering

## Day 3: Cheaper tokens, same quality

Smaller numbers, guessed tokens and the right card: each re-evaluated in two languages

#### [day3#title] Cheaper tokens, same quality

*SDAIA Academy · Inference Performance and Cost Engineering*

Day 3: Smaller numbers, guessed tokens and the right card: each re-evaluated in two languages

AI Engineering Track · 4 teaching days + capstone day · 4 sessions · 4 labs · AE-401

#### [day3#where-day-2-left-us] A tuned engine still drowns at the peak in 16-bit weights

*Where Day 2 left us*

- **0.49** good requests per second at 8 users, tuned on Day 2
- **2.1** requests per second arriving in the first minutes of the peak
- **0%** of those requests meet the objective in 16 bits

Day 2 tripled the baseline's goodput. The memory is still full of weights.

#### [day3#review-checkpoint] Yesterday's adapter slots, read again

*Review*

**Question:** The platform engineer proposes slots of rank 64 "so that any future adapter loads", keeping three slots. The three adapters in use are rank 16. What does the change cost today?

- A. Nothing until a rank-64 adapter is loaded
- B. About 333 more cache blocks reserved before any request runs
- C. The engine refuses to start without a rank-64 adapter
- D. The isolation test fails because the ranks differ

#### [day3#two-numbers-per-change] Every change is judged on goodput and on quality in both languages

*The rule for today*

- **Quality floors.** Arabic 0.73 and English 0.81: the base model's scores less three points. A variant passes when it is at or above both.
- **The evaluation set.** 600 items, 300 per language, a third with long event-terms documents. Recorded outcomes, synthetic.

Scores are reported with 95% intervals; comparisons on the same items are paired.

#### [day3#agenda] Cheaper tokens, same quality

*Today*

- **Session 1 · Quantised weights in the engine**: Fewer bytes per weight free memory for the cache; the kernel decides which steps get faster.
- **Session 2 · Cache precision buys concurrency**: An 8-bit cache doubles the blocks; long contexts pay for it first.
- **Session 3 · Speculative decoding**: A small model guesses, the large one checks: faster when the engine is quiet, a cost when it is full.
- **Session 4 · Choosing the accelerator for the workload**: A larger card pays when traffic fills its batch; a spare card is cheaper in small cards.

### Session 1: Quantised weights in the engine

#### [day3#s1] Quantised weights in the engine

*Session 1*

- Choose a weight format the accelerator supports
- Explain why weight-only 4-bit and FP8 kernels win different steps
- Measure memory, goodput and quality of each precision, by language with intervals

Course map: Day 3 of 4, session 1 of 4

#### [day3#formats] Weights in 8 or 4 bits halve or quarter the bytes each step reads

*Number formats*

| Format | Bytes per weight | Runs on the L4 | How |
| --- | --- | --- | --- |
| BF16 | 2 | Yes | As trained |
| FP8 | 1 | Yes, FP8 tensor cores | Per-channel scales, often without calibration data |
| INT4 (weight-only) | 0.53 | Yes, unpacked to 16 bits | Group scales, calibration: AWQ, GPTQ |

4-bit counts 0.53 bytes: the scales take the rest. The L4 sheet's FP8 rate is twice its BF16 rate.

#### [day3#memory-freed] 8-bit weights free 8.2 GB, and the cache more than triples

*Lab 3.1 · task 1*

| Item | Value |
| --- | --- |
| BF16: 16.4 GB of weights | 1,525 blocks |
| FP8: 8.2 GB | 5,001 blocks |
| INT4: 4.3 GB | 6,635 blocks |

In conversations of 2,000 tokens: 12, 40 and 53.

#### [day3#peak-by-format] At the peak, 16-bit weights serve no one and 8-bit weights serve most

*Lab 3.1 · task 2*

| Weights | Goodput (req/s) | Attainment | p90 TTFT |
| --- | --- | --- | --- |
| BF16 | 0.00 | 0% | 312 s |
| FP8 | 1.59 | 82% | 3.7 s |
| INT4 | 1.89 | 96% | 1.4 s |

Open loop, first five minutes of the evening peak (2.1 requests per second), one L4, cap 32. Synthetic: the course simulator.

#### [day3#kernel-paths] 4-bit weights are unpacked to 16 bits; FP8 multiplies in 8 bits

*Inside the engine*

| Format | Weights read per step | Matrix multiply on the L4 | Extra work |
| --- | --- | --- | --- |
| BF16 | 16.4 GB | 16-bit, 121 TFLOPS | None |
| FP8 weights and activations (W8A8) | 8.2 GB | 8-bit, 242.5 TFLOPS | Scale the activations |
| 4-bit weight-only (W4A16) | 4.3 GB | 16-bit, 121 TFLOPS | Unpack every weight in the kernel |

A step with few tokens reads weights (memory-bound); a step with a prefill chunk multiplies (compute-bound). The two formats win different steps.

#### [day3#format-crossover] Above 107 tokens per step, 4-bit weights are slower than FP8

*Lab 3.1 · task 3*

| Tokens in the step | BF16 | FP8 | 4-bit |
| --- | --- | --- | --- |
| 16 | 72 ms | 38 ms | 22 ms |
| 64 | 72 ms | 38 ms | 25 ms |
| 107 | 72 ms | 38 ms | 38 ms |
| 256 | 76 ms | 40 ms | 86 ms |
| 1,024 | 295 ms | 149 ms | 338 ms |

Step time from the course's step model on one L4. The Day 2 budget puts up to 1,024 tokens in a step.

#### [day3#quality-by-language] 4-bit weights lose seven points in Arabic and almost none in English

*Lab 3.1 · tasks 3 and 4*

| Weights | Arabic (95% interval) | English (95% interval) | Both floors |
| --- | --- | --- | --- |
| BF16 | 0.763 (0.712 to 0.808) | 0.843 (0.798 to 0.880) | Pass |
| FP8 | 0.757 (0.705 to 0.802) | 0.837 (0.791 to 0.874) | Pass |
| INT4 | 0.693 (0.639 to 0.743) | 0.833 (0.787 to 0.871) | Fails Arabic |

Floors: Arabic 0.73, English 0.81. 300 items per language, recorded outcomes, synthetic.

#### [day3#serving-table] One serving table collects every variant you try this week

*Lab 3.1 · task 5*

| Variant | Weights | Blocks | Attainment | Arabic | English |
| --- | --- | --- | --- | --- | --- |
| BF16 weights, BF16 cache | 16.4 GB | 1,525 | 0% | 0.763 | 0.843 |
| FP8 weights, BF16 cache | 8.2 GB | 5,001 | 82% | 0.757 | 0.837 |
| INT4 weights, BF16 cache | 4.3 GB | 6,635 | 96% | 0.693 | 0.833 |

Labs 3.2 and 3.3 add rows, and Lab 3.4 a column for the card. The capstone's design document starts from this table.

#### [day3#checkpoint-1] Ship the fastest variant?

*Checkpoint*

**Question:** The platform engineer wants 4-bit weights: 96% attainment at the peak, and "English quality is unchanged". The Arabic score is 0.693 against a floor of 0.73. What do you recommend?

- A. Ship it: the Arabic interval reaches above the floor
- B. Ship it: the average of both languages is 0.76
- C. Keep 16-bit weights and buy a larger card
- D. Serve 8-bit weights, which pass both floors, and close the gap to the objective with the cache

#### [day3#lab-3-1] Two weight precisions

Lab 3.1 · 25 min

Compare 8-bit and 4-bit weights against the 16-bit base model on memory, goodput at the peak, step time by tokens per step, and Arabic and English task scores with intervals.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-401/blob/main/labs/D3_1_compare_two_weight.ipynb)

- [ ] Memory and cache left for each precision (4 min)
- [ ] Goodput at the peak for each precision (5 min)
- [ ] Step time by tokens per step: where 4-bit stops paying (5 min)
- [ ] Arabic and English scores with intervals (7 min)
- [ ] Check against the floors and write the serving rows (4 min)
- [ ] ✱ Stretch: Which formats the T4 of a notebook can run

### Session 2: Cache precision buys concurrency

#### [day3#s2] Cache precision buys concurrency

*Session 2*

- Compute the blocks gained by a lower cache precision
- Measure the concurrency and goodput gained
- Measure long-context accuracy lost, per language, as a paired difference

Course map: Day 3 of 4, session 2 of 4

#### [day3#cache-bytes] An 8-bit cache stores each key and value in one byte: twice the blocks

*Lab 3.2 · task 1*

- **147,456** bytes per token, 16-bit cache
- **73,728** bytes per token, 8-bit cache
- **10,002** blocks with 8-bit weights and cache

2 × 36 layers × 8 key-value heads × 128 × bytes per value.

#### [day3#cache-gain] With an 8-bit cache, one card meets the objective in the first minutes of the peak

*Lab 3.2 · task 2*

| Cache | Mean running | Mean waiting | Cache in use | Attainment | p90 TTFT |
| --- | --- | --- | --- | --- | --- |
| BF16 | 23.8 | 1.24 | 36% | 82% | 3.7 s |
| FP8 | 16.4 | 0.00 | 14% | 100% | 0.12 s |

Per million good output tokens: 4.69 SAR before, 3.77 after (case prices). The 16-bit cache was only a third full: the gain came from reading half the bytes every step.

#### [day3#long-context-loss] The loss is all in long contexts, and mostly in Arabic

*Lab 3.2 · task 3*

| Items | 16-bit cache | 8-bit cache | Change |
| --- | --- | --- | --- |
| Arabic, short | 0.777 | 0.777 | 0.0 |
| Arabic, long (103 items) | 0.718 | 0.670 | −4.8 points |
| English, short | 0.848 | 0.848 | 0.0 |
| English, long (109 items) | 0.817 | 0.807 | −0.9 points |

Both with 8-bit weights. Long items carry an event-terms document of 6,000 to 10,000 tokens.

#### [day3#paired-difference] Paired on the same items, the Arabic loss is real; separate intervals hide it

*Lab 3.2 · task 4*

- **Paired difference, Arabic long.** −4.8 points, 95% bootstrap interval −9.7 to −1.0: the whole interval below zero.
- **Two separate intervals.** 0.625 to 0.796 and 0.574 to 0.753: they overlap, and a reader would call it noise.

```python
d = items[(items.lang == "ar") & (items.context == "long")]
S.paired_diff(list(d.w_fp8), list(d.kv_fp8))   # (-0.0485, (-0.0971, -0.0097))
```

#### [day3#cache-decision] The 8-bit cache passes the floors; the long-document loss is the Director's call

*Lab 3.2 · task 5*

> **Decision.** Arabic 0.740 and English 0.833 overall, both above the floors, and one card meets the objective at the peak. Long Arabic documents lose about five points: the head of visitor digital services accepts that loss, or long-document requests keep a 16-bit cache in a pool of their own.

Stretch: a second pool for long contexts keeps Arabic at 0.757, and costs a card.

#### [day3#checkpoint-2] Is the loss real?

*Checkpoint*

**Question:** On 103 long Arabic items, the 16-bit cache scores 0.718 (interval 0.625 to 0.796) and the 8-bit cache 0.670 (0.574 to 0.753). The finance analyst says the intervals overlap, so there is no loss. What is the right test?

- A. A paired difference on the same items, which here lies wholly below zero
- B. Run each cache three times and average
- C. Pool the long and short items to get more data
- D. Accept the finance analyst's reading: overlap means no difference

#### [day3#lab-3-2] Lower cache precision

Lab 3.2 · 25 min

Switch the cache to 8 bits, measure the concurrency and goodput gained and the long-context accuracy lost in each language.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-401/blob/main/labs/D3_2_lower_cache_precision.ipynb)

- [ ] Blocks at 16-bit and 8-bit cache (4 min)
- [ ] Concurrency and goodput gained (6 min)
- [ ] Long-context accuracy by language (7 min)
- [ ] Paired difference with an interval (5 min)
- [ ] Decide, with the floor (3 min)
- [ ] ✱ Stretch: Keep the 16-bit cache only for long-context requests

### Session 3: Speculative decoding

#### [day3#s3] Speculative decoding

*Session 3*

- Compute the expected tokens per step from an acceptance rate
- Measure acceptance and time per output token at low and high load
- Decide when to switch speculation on

Course map: Day 3 of 4, session 3 of 4

#### [day3#draft-and-verify] A small model drafts a few tokens; the base model checks them in one step

*Speculative decoding*

1. **Draft** Qwen3-0.6B proposes k tokens
2. **Verify** the base scores all k at once
3. **Keep** the correct run, plus one token of its own

With greedy decoding the answer is exactly what the base model alone would have written.

#### [day3#tokens-per-step] The draft is accepted less in Arabic: 1.8 tokens a step against 2.4

*Lab 3.3 · tasks 1 and 2*

| Language | Per-token acceptance | Predicted tokens per step (k = 3) | Measured |
| --- | --- | --- | --- |
| Arabic | 0.46 | 1.77 | 1.75 |
| English | 0.66 | 2.38 | 2.39 |

Expected tokens per step: (1 − ak+1) / (1 − a). Acceptance figures are synthetic.

#### [day3#two-loads] Speculation cuts TPOT by a fifth when quiet and costs a fifth of attainment at the peak

*Lab 3.3 · tasks 3 and 4*

| Load | Speculation | TPOT p50 | p90 TTFT | Attainment | Blocks |
| --- | --- | --- | --- | --- | --- |
| 4 users | Off | 42 ms | 0.56 s | 100% | 10,002 |
| 4 users | On, k = 3 | 35 ms | 0.64 s | 100% | 5,054 |
| 64 users | Off | 94 ms | 4.2 s | 89% | 10,002 |
| 64 users | On, k = 3 | 74 ms | 6.0 s | 70% | 5,054 |

8-bit weights and cache. The draft's weights and cache take half the blocks. Synthetic.

#### [day3#identical-outputs] Not one recorded answer changed; the rule is about load

*Lab 3.3 · task 5*

**0 of 600** items answered differently with speculation

- **Rule.** On in the quiet hours, off at the evening peak. A schedule by hour can switch it.

#### [day3#checkpoint-3] When does speculation pay?

*Checkpoint*

**Question:** In the quietest hour of the night the visitor assistant serves three visitors at a time; at the evening peak about sixty. The draft is accepted at 0.46 per token in Arabic. Where should speculation be on?

- A. Always: answers are identical, so it can only help
- B. Never for Arabic: acceptance under 0.5 makes it slower
- C. At night, where decode waits on memory and the cache has room
- D. Only at the peak, where speed matters most

#### [day3#lab-3-3] Acceptance rate at two loads

Lab 3.3 · 25 min

Measure the draft model's acceptance rate by language and the time per output token with and without speculation at low and at high load.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-401/blob/main/labs/D3_3_measure_acceptance_rate.ipynb)

- [ ] Expected tokens per step from acceptance (5 min)
- [ ] Acceptance rate by language (5 min)
- [ ] TPOT at low load, on and off (5 min)
- [ ] TPOT at high load, on and off (5 min)
- [ ] Check the outputs are identical and decide (5 min)
- [ ] ✱ Stretch: Find the best draft length at each load

### Session 4: Choosing the accelerator for the workload

#### [day3#s4] Choosing the accelerator for the workload

*Session 4*

- Check what fits on a card and which formats it runs
- Predict a card's capacity at the objective from its sheet and bracket it with a run
- Choose the card and its count with a spare policy

Course map: Day 3 of 4, session 4 of 4

#### [day3#next-season] Next season brings three times today's peak: which card, and how many?

*The question of the afternoon*

| Card | Memory | Bandwidth | 16-bit dense | FP8 dense | SAR per hour |
| --- | --- | --- | --- | --- | --- |
| T4 | 16 GB | 320 GB/s | 65 TFLOPS | none | 2.30 |
| L4 | 24 GB | 300 GB/s | 121 TFLOPS | 242.5 TFLOPS | 4.10 |
| L40S | 48 GB | 864 GB/s | 362 TFLOPS | 733 TFLOPS | 9.50 |

Figures from the vendor's sheets (dense, without sparsity). Leases are the case's fictional prices plus 0.90 SAR of node share per card.

AE-307 sized devices from memory and a measured engine limit; AE-205 sized a fleet from a load test. Here a card's capacity comes from the engine's step model, before any card is leased.

#### [day3#fit-first] Fit comes first: on the T4 only 4-bit weights fit, and they fail the Arabic floor

*Lab 3.4 · task 1*

| Card, weights | Weights | Cache blocks | Servable |
| --- | --- | --- | --- |
| T4, 16-bit | 16.4 GB | 0 | Does not fit |
| T4, 4-bit | 4.3 GB | 3,583 | Arabic 0.693 < 0.73 |
| L4, 8-bit | 8.2 GB | 10,002 | Yes |
| L40S, 8-bit | 8.2 GB | 28,313 | Yes |

The T4 has no FP8 or BF16 tensor cores, so the 8-bit path of Session 1 is not available on it.

#### [day3#decode-capacity] Decode capacity: the largest batch that fits the cache and keeps a step under 100 ms

*Lab 3.4 · task 2*

| Card, weights | Batch | Step | Output tokens/s | Per SAR-hour |
| --- | --- | --- | --- | --- |
| L4, 16-bit | 11 | 88 ms | 126 | 31 |
| L4, 8-bit | 73 | 91 ms | 805 | 196 |
| L40S, 16-bit | 77 | 67 ms | 1,143 | 120 |
| L40S, 8-bit | 206 | 74 ms | 2,781 | 293 |

A chat sequence holds about 2,180 tokens. Both 8-bit batches are limited by the cache, not by the 100 ms step.

#### [day3#prefill-capacity] Prefill is limited by operations, and the L40S has three times the L4's

*Lab 3.4 · task 2*

- **6,836** prompt tokens per second, L4 in 8 bits
- **20,112** prompt tokens per second, L40S in 8 bits

A step of 2,048 prompt tokens: 0.30 s on the L4 and 0.10 s on the L40S, both bound by the matrix units.

#### [day3#by-workload] Per request, the L40S costs less on both workloads at full use

*Lab 3.4 · task 3*

| Card, weights | Chat (req/s) | SAR per 1,000 chat | Summaries (req/s) | SAR per 1,000 summaries |
| --- | --- | --- | --- | --- |
| L4, 16-bit | 0.67 | 1.70 | 0.27 | 4.25 |
| L4, 8-bit | 3.31 | 0.34 | 0.84 | 1.35 |
| L40S, 16-bit | 4.77 | 0.55 | 1.23 | 2.14 |
| L40S, 8-bit | 10.82 | 0.24 | 2.58 | 1.02 |

Chat: 680 prompt tokens computed after reuse, 163 output. Summaries: 6,000 prompt tokens never reused, 250 output. One request = its prefill time plus its decode time.

#### [day3#bracket-prediction] The simulator holds the objective at 80% of the prediction and fails at 150%

*Lab 3.4 · task 4*

| Replayed load on one L4, 8-bit, cap 73 | Attainment | TTFT p90 |
| --- | --- | --- |
| 80% of the predicted 3.31 requests/s | 100% | 0.43 s |
| 150% of the prediction | 50.4% | 5.7 s |

Two minutes of the evening peak, replayed faster. The knee sits between the prediction and 150% of it.

#### [day3#spare-card] Without a spare card one L40S is cheapest; with one spare, four L4s are

*Lab 3.4 · task 5*

| Card, 8-bit | Cards at 80% | SAR per hour | With one spare | SAR per hour |
| --- | --- | --- | --- | --- |
| L4 | 3 | 12.30 | 4 | 16.40 |
| L40S | 1 | 9.50 | 2 | 19.00 |

Next season's peak: 6.4 requests per second. AE-205's rule of headroom and a spare, applied per card: a spare is a whole card, so smaller cards cost less to protect.

#### [day3#card-method] Choose a card in four steps, then bracket the result with a run

*The method*

1. **Fit** weights, cache, formats the card runs
2. **Quality** the format passes both floors
3. **Capacity** prefill and decode at the objective
4. **Price** per request, then cards for the peak with a spare

AE-312 turns this capacity into a cost over a whole day and compares it with a hosted quote.

#### [day3#checkpoint-4] The bigger card per request

*Checkpoint*

**Question:** Finance reads the table: one L40S in 8 bits costs 0.24 SAR per 1,000 chat requests against 0.34 for the L4, so "lease L40S cards for every service from now on". What is missing from the argument?

- A. The node's share of the cost per card
- B. Both figures assume the card is full; a service with little traffic pays the whole lease
- C. Whether the 8-bit format runs on the L40S
- D. A new quality evaluation for the L40S

#### [day3#lab-3-4] Choose the accelerator for the workload

Lab 3.4 · 25 min

Check which formats fit on a T4, an L4 and an L40S, compute each card's capacity at the objective, price chat and summaries per request, bracket one prediction with the simulator and plan next season's cards.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-401/blob/main/labs/D3_4_choose_card_workload.ipynb)

- [ ] What fits on each card (4 min)
- [ ] Decode capacity at the objective (6 min)
- [ ] Requests per second and SAR per 1,000 requests, by workload (5 min)
- [ ] Bracket one prediction with the simulator (6 min)
- [ ] Cards for next season (4 min)
- [ ] ✱ Stretch: The same decision for 16-bit weights

#### [day3#day-3-recap] Measure quality per language, pair the comparison, fill the card's batch

*Day 3 · three things to keep*

- **Per language.** 4-bit weights pass in English and fail in Arabic. An average would have shipped them.
- **Paired.** The cache's long-context loss is real on the same items and invisible in two separate intervals.
- **Memory is the currency.** Weights, cache precision and the draft model trade in the same 24 GB; a larger card pays only when traffic fills its batch.

#### [day3#tomorrow-topology] Tomorrow: several cards, the router, the queue and the tail

*Next*

- Bring your serving table and your card plan: the capstone starts from them.
- Read the abstract of DistServe or Splitwise (in the sources).
- Little's law says L = λW. At today's peak, what are λ and W for the assistant, and what is L?
