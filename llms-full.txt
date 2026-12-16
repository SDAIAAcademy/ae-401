---
course: "Inference Performance and Cost Engineering"
code: "AE-401"
version: "2027.3.0"
scope: "course"
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ae-401/"
---

# Inference Performance and Cost Engineering

Make a language model service meet its latency objectives at the lowest cost you can defend, with quality held in Arabic and English

Participants take the bilingual visitor assistant of a fictional national events authority, too slow at evening peaks and too costly, and make it meet its service objective at the lowest cost they can defend. They build a first-principles cost model, measure goodput curves on replayed traffic, diagnose seeded bottlenecks, then work inside the serving engine: batching and admission, chunked prefill, adapter slots for several tenants, the cost of constrained decoding, quantisation kernels, speculative decoding, the choice of accelerator, disaggregated serving, routing, queue order and tensor parallelism, re-running an Arabic and English task evaluation after every change.

- **Audience:** Specialists. Engineers who have completed the level 300 core or can show equivalent work: a production AI system they built, operated and can defend.
- **Prerequisites:** AE-305 Operating Machine Learning and Language Model Systems; AE-307 Container Orchestration and Cloud Infrastructure for AI Workloads; AE-312 AI Cost Engineering and Model Routing; Has served an open-weight model behind an HTTP endpoint and load-tested it; Computes percentiles and reads a latency histogram; Estimates memory from parameter count and numeric precision
- **Case study:** A national events authority: The bilingual visitor assistant of a fictional national events authority serves three event organisers from one leased accelerator and is too slow at evening peaks and too costly. Every lab works on the same synthetic data: 40,000 Arabic and English visitor requests over a day, model cards and spec sheets, recorded evaluation outcomes for six model variants and a course simulator of the serving engine, all generated with a fixed seed.

## Outcomes

- LO1 (Applied): Compute prefill cost, decode cost and key-value cache memory, and predict the binding resource, given a model card, an accelerator specification sheet and a traffic profile
- LO2 (Performance): Evaluate a serving configuration by measuring its goodput curve over concurrency against latency objectives, given an engine, a small open-weight model and a replayed synthetic trace
- LO3 (Performance): Diagnose why a deployment misses its service objective and confirm the fix, given three seeded faults: queueing, preemption under cache pressure and prefill interference
- LO4 (Performance): Optimise batching, admission, chunked prefill, adapter serving, constrained decoding and cache precision while holding task quality, given a multi-tenant trace and Arabic and English evaluation sets
- LO5 (Performance): Evaluate quantised and speculative-decoding variants and the accelerator that serves them, and decide what to serve, given a quality floor per language, accelerator specification sheets and lease prices
- LO6 (Performance): Design and defend a serving topology covering disaggregation, routing, queue order, tensor parallelism and replica count, given a service objective, a peak to serve and the node's interconnect

## Day 1: Model the cost first

Prefill, decode, cache and goodput: predict before you measure

#### [day1#title] Model the cost first

*SDAIA Academy · Inference Performance and Cost Engineering*

Day 1: Prefill, decode, cache and goodput: predict before you measure

AI Engineering Track · 4 teaching days + capstone day · 4 sessions · 4 labs · AE-401

#### [day1#four-days-one-service] Four days on one service: predict, measure, fix, then design

*The course in one slide*

- **Day 1 · Model the cost.** Prefill, decode, cache arithmetic, goodput curves.
- **Day 2 · Inside the engine.** Three seeded faults, batching, chunking, adapters, constrained decoding.
- **Day 3 · Cheaper tokens.** Precision and its kernels, speculation, the card, each re-evaluated.
- **Day 4 · Several cards.** Disaggregation, routing, the waiting queue, one model on two cards.

The capstone tunes the deployment you measure today until it meets its objectives at the lowest cost you can defend.

#### [day1#case-visitor-assistant] The visitor assistant is too slow at the evening peak and too costly

*The case study*

- **A national events authority** (fictional; the case organisation) runs a bilingual visitor assistant.
- Three tenants share it: an arts festival, a concert series, a heritage week.
- One leased L4 accelerator serves Qwen3-8B in 16 bits.
- 40,000 synthetic requests a day; 7,656 in the busiest hour; 55% Arabic; 18% ask about long event terms.

- **The complaint.** Visitors wait, answers crawl, and the lease is the largest line of the digital services budget. The head of visitor digital services wants the objective met at a cost she can defend.

#### [day1#people-of-the-case] Five roles own a piece of the decision

*Who you work with*

| Role | Owns |
| --- | --- |
| Head of visitor digital services | the service objective and the budget |
| Platform engineer | the accelerator node and the engine settings |
| Evaluation lead | the Arabic and English evaluation sets and their floors |
| Data protection officer | what may be cached and shared between tenants |
| Finance analyst | the node lease and the hosted-API quote |

You are the inference engineer asked to fix it.

#### [day1#objective-of-the-service] The objective is per request, and it has three clocks

*What "fixed" means*

- **2.0 s** time to first token, at most
- **150 ms** time per output token, at most
- **1.0 s** longest pause between two tokens, at most
- **90%** of peak requests meet all three

> **Today's question.** How far is the deployment from that, and can we say so before we measure?

#### [day1#setup-check] A laptop processor or a Colab runtime is enough

*Before the first lab*

- Clone the course repository and open `labs/`.
- Install `uv`, then `uv sync` in `labs/`.
- Or open any lab in Colab from the course page: the first cell clones the repository.
- No model is downloaded to your laptop, and no key is needed today.

```bash
# file: labs/
uv sync
uv run prepare_data.py   # optional: same bytes
uv run jupyter lab
```

#### [day1#how-the-labs-run] The labs run a simulator of the engine; a notebook GPU can run the real one

*Two tiers*

- **Simulator tier (default).** A course simulator of a serving engine: continuous batching, a paged cache with prefix hashing, chunked prefill, preemption. Calibrated from the real model card and spec sheet. Every supplied run comes from it and is marked synthetic.
- **Engine tier (optional).** On a free notebook GPU, an OpenAI-compatible engine with a small open-weight model. The same load generator measures it. The model is downloaded into the notebook runtime, never to a laptop.

#### [day1#agenda] Model the cost first

*Today*

- **Session 1 · Prefill and decode are different problems**: Why a prompt is processed at the speed of arithmetic and an answer at the speed of memory.
- **Session 2 · Key-value cache arithmetic**: The cache, not the weights, decides how many visitors are served at once.
- **Session 3 · Goodput against an objective**: Requests per second that meet the whole latency objective, measured from a stream.
- **Session 4 · Curves, not single numbers**: A capacity is a point on a curve with an error bar, not a number from one run.

### Session 1: Prefill and decode are different problems

#### [day1#s1] Prefill and decode are different problems

*Session 1*

- Compute the operations and bytes of one token for a model card
- Place prefill and decode on the roofline of an accelerator
- Predict time to first token and time per output token from first principles

Course map: Day 1 of 4, session 1 of 4

#### [day1#two-phases] The prompt is read in one pass; the answer is written one token at a time

*One request, two phases*

1. **1 · Prompt** 2,000 tokens arrive
2. **2 · Prefill** all 2,000 in one pass
3. **3 · First token** the visitor sees a reply start
4. **4 · Decode** one pass per token

> **Two phases, two bottlenecks.** Prefill does a lot of work per byte read; decode does almost none.

#### [day1#two-operations-per-weight] A token costs about two operations per weight, and a read of every weight

*Lab 1.1 · task 2*

| Model | Operations per token | Bytes read per step (16-bit) | Operations per byte |
| --- | --- | --- | --- |
| Qwen3-8B (base) | 15.14 G | 16.40 GB | 0.92 |
| Qwen3-1.7B (smaller model) | 3.42 G | 3.40 GB | 1.01 |

Operations: 2 × (non-embedding parameters + the output head, hidden size × vocabulary). Bytes: every parameter, 2 bytes each.

#### [day1#roofline-for-serving] Below the ridge a step waits on memory; above it, on arithmetic

*The roofline*

- **Intensity** = operations ÷ bytes moved.
- **Ridge point** = reachable operations per second ÷ reachable bytes per second.
- On the L4: 121 dense BF16 TFLOPS at 45%, 300 GB/s at 80%: **227 operations per byte**.
- The sheet prints 242 TFLOPS *with sparsity*; dense is half.

- **Recap from AE-206.** The roofline of a layer and the efficiencies of an accelerator are in AE-206, Day 1. Here we apply it to the two phases of a language model.

#### [day1#prefill-is-compute-bound] A 2,000-token prefill is bound by arithmetic, eight times over

*Lab 1.1 · task 3*

| Item | Value |
| --- | --- |
| Compute time | 0.578 s |
| Weight reads | 0.068 s |

2,000 tokens share one read of the weights. The prompt's length sets the time to first token.

#### [day1#decode-is-memory-bound] Decoding one token does 0.92 operations per byte: it waits on memory

*Lab 1.1 · task 4*

- **0.92** operations per byte at batch 1
- **246** sequences decoded together to reach the ridge

> **Batching is free until the ridge.** Each extra sequence in a decode step reuses the same weight read.

#### [day1#predict-then-measure] The hand prediction lands within 10% of the single-request run

*Lab 1.1 · task 5*

|  | Predicted | Simulated run |
| --- | --- | --- |
| Time to first token, 2,000-token prompt | 0.578 s | 0.599 s |
| Time per output token | 68.3 ms | 73.6 ms |

The gap is the step overhead and the cache reads, which grow with the context.

#### [day1#checkpoint-1] Where does the time go?

*Checkpoint*

**Question:** The visitor assistant decodes one visitor's answer alone on the L4 at about 74 ms a token. The platform engineer proposes a card with twice the TFLOPS and the same memory bandwidth. What happens to the time per token?

- A. It halves, to about 37 ms
- B. It barely changes: decode waits on reading the weights
- C. It rises, because prefill takes more of each step
- D. It falls only if the card has more memory

#### [day1#lab-1-1] Operations and bytes per token

Lab 1.1 · 25 min

By hand, without AI: operations and bytes per token for two models on the L4, which resource bounds each phase, and a prediction checked against a single-request run.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-401/blob/main/labs/D1_1_compute_operations_bytes.ipynb)

- [ ] Read the model card and the spec sheet into numbers (4 min)
- [ ] Operations and bytes per decoded token for two models (6 min)
- [ ] Compute time and memory time of a 2,000-token prefill (6 min)
- [ ] Arithmetic intensity against the ridge point (5 min)
- [ ] Predict TTFT and TPOT and compare with a single-request run (4 min)
- [ ] ✱ Stretch: Repeat the sizing for the T4 of a free notebook GPU

### Session 2: Key-value cache arithmetic

#### [day1#s2] Key-value cache arithmetic

*Session 2*

- Compute key-value cache bytes per token from a model card
- Predict the concurrency limit at a given context length
- Explain the gap between a prediction and the engine's block count

Course map: Day 1 of 4, session 2 of 4

#### [day1#keys-and-values] Every token leaves a key and a value in every layer

*The cache*

```python
# file: Lab 1.2 · task 1
kv_per_token = 2 * layers * kv_heads * head_dim * bytes
#            = 2 * 36     * 8        * 128      * 2
#            = 147,456 bytes = 144 KiB per token
```

A 2,000-token conversation holds 0.29 GB of cache while it is served.

#### [day1#grouped-query-attention] Grouped-query attention cut the cache by four

*Read the model card*

- **32 query heads.** Used during the step, never stored.
- **8 key-value heads.** Stored for every token: the cache is a quarter of what 32 heads would need.

> **What goes wrong.** Sizing with `num_attention_heads` overestimates the cache four times and underestimates concurrency four times.

#### [day1#memory-left-for-cache] After the weights, 3.6 GB of the 24 are left for conversations

*Lab 1.2 · task 2*

| Item | Value |
| --- | --- |
| Card | 24.0 GB |
| Engine may use (90%) | 21.6 GB |
| Weights, 16-bit | 16.4 GB |
| Reserve | 1.6 GB |
| Cache | 3.6 GB |

#### [day1#pages-not-slabs] The engine hands out the cache in blocks of 16 tokens

*Paged cache*

- A conversation takes blocks as it grows, not a slab sized for the longest possible answer.
- The assistant's engine reports **1,525 blocks = 24,400 tokens** at start.
- Blocks can be shared between requests with the same beginning: Day 2's prefix cache.
- When no block is free, a running sequence is **preempted** and recomputed later.

#### [day1#three-limits] Three context lengths, three limits, all within the 25% band

*Lab 1.2 · tasks 3 to 5*

| Tokens per conversation | Predicted | Engine held at most | Preemptions |
| --- | --- | --- | --- |
| 2,000 | 12.2 | 14 | 14 |
| 4,000 | 6.1 | 7 | 13 |
| 8,000 | 3.0 | 3 | 0 |

The engine admits at the prompt's length, briefly holds one more, then preempts as answers grow.

#### [day1#answers-grow-the-cache] A full cache preempts during decoding, not only at admission

*Preemption*

- Every answer token needs room; at 16 tokens a block, a sequence asks for a new block every 16 tokens.
- No free block: the engine frees the newest sequence and recomputes it later.
- The visitor sees it as a sudden stall, and the work is done twice.

- **Seeded fault 2.** Tomorrow you meet a deployment that preempts all evening. This slide is how you will recognise it.

#### [day1#eight-bit-weights-teaser] With 8-bit weights the cache more than triples

*Lab 1.2 · stretch*

- **24,400** tokens of cache, 16-bit weights
- **80,016** tokens of cache, 8-bit weights

Halving the weights frees 8.2 GB, all of it for conversations. Whether quality holds is Day 3's question.

#### [day1#checkpoint-2] How many fit?

*Checkpoint*

**Question:** Another team serves a model with 32 layers, 32 query heads and 8 key-value heads of size 128, with a 16-bit cache, and has 4.2 GB left for the cache. About how many 4,000-token conversations fit at once?

- A. About 16
- B. About 2
- C. About 4
- D. About 8

#### [day1#lab-1-2] Concurrency limit at three context lengths

Lab 1.2 · 25 min

Predict how many sequences fit in the cache at 2,000, 4,000 and 8,000 tokens, then check against the engine's block count and a saturation run.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-401/blob/main/labs/D1_2_predict_concurrency_limit.ipynb)

- [ ] Cache bytes per token for the base model (4 min)
- [ ] Memory left for the cache after weights and reserve (5 min)
- [ ] Predict the concurrency limit at three context lengths (5 min)
- [ ] Read the engine's blocks and run it to saturation (6 min)
- [ ] Compare, explain the gap, check the 25% band (5 min)
- [ ] ✱ Stretch: Predict the limit again with 8-bit weights

### Session 3: Goodput against an objective

#### [day1#s3] Goodput against an objective

*Session 3*

- Measure time to first token and time per output token from a streamed response
- Compute goodput against two per-request objectives
- Break a request's time into queue, prefill and decode

Course map: Day 1 of 4, session 3 of 4

#### [day1#three-clocks] Four clocks per request, and the objective uses three of them

*What a visitor feels*

- **TTFT.** From sending to the first token: any upload, then queue plus prefill.
- **TPOT.** Per token after the first: the reading pace.
- **Longest stall.** The largest gap between two tokens: the freeze.
- **End to end.** The whole answer; not in the objective.

#### [day1#goodput-defined] Goodput counts only the requests that met the whole objective

*The measure of this course*

```python
# file: Lab 1.3 · task 4
met = (df.ttft_s <= 2.0) & (df.tpot_s <= 0.150) & (df.stall_s <= 1.0)
goodput = met.sum() / (df.end.max() - df.start.min())
attainment = met.mean()
```

Throughput counts every finished request. Goodput counts the visitors who were served well.

#### [day1#measure-from-the-stream] A client measures from the stream it receives

*Lab 1.3 · tasks 1 and 2*

```python
# file: Lab 1.3
data: {"choices": [{"index": 0, "text": "tok "}]}
data: {"choices": [{"index": 0, "text": "tok "}]}
data: [DONE]

ttft = (times[0] - t0) / scale
tpot = (times[-1] - times[0]) / (len(times) - 1) / scale
```

#### [day1#closed-loop-users] Concurrency is the number of visitors waiting for an answer at once

*Load*

- **Closed loop**: each user sends the next request when the last answer ends, so the load is a number of users, not a rate.
- Easy to control and repeat, which is why curves are drawn over it.
- Kinder than reality: when the engine slows, the users slow too.

#### [day1#throughput-rose-goodput-fell] From 2 to 24 users, throughput more than doubled and goodput fell to zero

*Lab 1.3 · tasks 3 and 4*

| Users | Throughput (req/s) | Goodput (req/s) | Attainment |
| --- | --- | --- | --- |
| 2 | 0.17 | 0.17 | 100% |
| 8 | 0.39 | 0.19 | 50% |
| 24 | 0.39 | 0.00 | 0% |

The baseline as deployed, through the HTTP stand-in.

#### [day1#where-the-time-went] At 24 users a request spends 29 seconds in the queue

*Lab 1.3 · task 5*

| Users | Queue (s) | Prefill (s) | Decode (s) |
| --- | --- | --- | --- |
| 2 | 0.00 | 0.62 | 12.55 |
| 8 | 0.14 | 1.20 | 17.43 |
| 24 | 29.23 | 3.18 | 18.81 |

Mean seconds per request, from the engine's own times in the simulator.

#### [day1#checkpoint-3] Which number goes in the report?

*Checkpoint*

**Question:** A run at 16 users shows a mean TTFT of 1.7 s, a p90 TTFT of 9 s, a TPOT p90 of 95 ms, no stall over 1 s and 0.44 requests per second. Is the objective met? What do you report?

- A. Yes: the mean TTFT is under 2 s
- B. Yes: it serves 0.44 requests per second
- C. The share of requests that met all three, which the TTFT p90 says is under 90%
- D. Yes: the TPOT p90 is under 150 ms

#### [day1#lab-1-3] The baseline at three concurrency levels

Lab 1.3 · 25 min

Load the visitor assistant as deployed through a streaming HTTP endpoint at three concurrency levels and compute goodput against the objectives.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-401/blob/main/labs/D1_3_load_baseline_three.ipynb)

- [ ] Start the endpoint and stream one request (4 min)
- [ ] Measure TTFT, TPOT and end-to-end time from the stream (6 min)
- [ ] Load at 2, 8 and 24 concurrent users (6 min)
- [ ] Goodput against the objectives (5 min)
- [ ] Where the time went: queue, prefill, decode (4 min)
- [ ] ✱ Stretch: Point the same load generator at a real engine on a notebook GPU

### Session 4: Curves, not single numbers

#### [day1#s4] Curves, not single numbers

*Session 4*

- Build a goodput curve over concurrency with repeated runs
- Read the knee of a curve and state a capacity with its variance
- Judge whether a benchmark is valid

Course map: Day 1 of 4, session 4 of 4

#### [day1#one-run-is-an-anecdote] At 8 users, the p90 TTFT of three runs spreads by 0.7 seconds

*Variance*

- **1.96 s** mean p90 TTFT of three runs
- **± 0.68 s** standard deviation between them

Near the knee, small changes in which requests arrive together decide who waits. A single run could have said 1.3 s or 2.6 s.

#### [day1#baseline-curve] The baseline's goodput peaks near 6 users and collapses by 12

*Lab 1.4 · task 4*

Figure: Mean of three runs per point, error bars one standard deviation. Synthetic: the course simulator.

#### [day1#the-knee] Seven points, three runs each, raw rows kept

*Lab 1.4 · task 2*

| Users | Goodput | ± sd | Throughput | TTFT p90 (s) | TPOT p90 (ms) |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.079 | 0.003 | 0.080 | 1.41 | 75 |
| 2 | 0.120 | 0.010 | 0.146 | 1.39 | 84 |
| 4 | 0.149 | 0.020 | 0.255 | 1.42 | 99 |
| 6 | 0.161 | 0.021 | 0.345 | 1.42 | 110 |
| 8 | 0.116 | 0.032 | 0.399 | 1.96 | 122 |
| 12 | 0.020 | 0.012 | 0.441 | 11.42 | 128 |
| 16 | 0.006 | 0.009 | 0.443 | 20.81 | 132 |

#### [day1#benchmark-validity] A curve is evidence only if someone else can rerun it

*Benchmark validity*

- The same trace, or a named sample of it, with its seed.
- Warm-up dropped: the first 10% of each run here.
- Enough requests per point to fill the engine many times.
- Three or more repeats, and the spread reported.

- The raw per-request rows kept beside the plot.
- The configuration and the engine version recorded.
- The objectives written on the plot.
- Closed or open loop stated.

#### [day1#closed-loop-hides-the-queue] Replayed at real arrival times, the peak queues for minutes

*Lab 1.4 · stretch*

- **Closed loop, 16 users.** 0.44 requests per second, p90 TTFT 21 s. The users waited for each other.
- **Open loop, two minutes of the peak.** 0.45 requests per second served while 2.13 arrive; p90 TTFT 372 s and growing.

> **What goes wrong.** A closed-loop test at "high concurrency" can look survivable while real arrivals would grow the queue without bound.

#### [day1#capacity-claim] A capacity claim names the point, its spread and the objectives

*Lab 1.4 · task 5*

> **Claim.** The baseline serves at most 0.16 ± 0.02 good requests per second (mean ± sd of 3 runs) at 6 concurrent users, under TTFT ≤ 2.0 s, TPOT ≤ 150 ms and no stall over 1.0 s; beyond it goodput falls while throughput keeps rising.

The evening peak brings 2.13 requests per second: thirteen times this.

#### [day1#checkpoint-4] Is the new setting better?

*Checkpoint*

**Question:** At 8 users, one run with a new engine setting gives a p90 TTFT of 1.5 s against the baseline's 1.96 s mean (sd 0.68 over three runs). What do you conclude?

- A. Nothing yet: the gap is inside the baseline's spread; run three repeats
- B. The setting cuts TTFT by a quarter
- C. It is better because throughput did not drop
- D. The setting is worse: the result is noisy

#### [day1#lab-1-4] A seven-point goodput curve

Lab 1.4 · 25 min

Combine supplied runs at six concurrency levels with three repeats of your own at a seventh, plot the curve with its spread and state the capacity.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-401/blob/main/labs/D1_4_build_seven_point.ipynb)

- [ ] Load the supplied runs and their raw rows (3 min)
- [ ] Aggregate each point with mean and spread (6 min)
- [ ] Add your own point with three repeats (6 min)
- [ ] Plot goodput and p90 latencies over concurrency (5 min)
- [ ] Find the knee and write the capacity claim (5 min)
- [ ] ✱ Stretch: Compare closed-loop users with open-loop arrivals at the same rate

#### [day1#day-1-recap] Predict first, measure with spread, judge by goodput

*Day 1 · three things to keep*

- **Two phases.** Prefill waits on arithmetic, decode on memory. Two lines of arithmetic predict both.
- **The cache decides.** 3.6 GB of cache holds about 12 conversations of 2,000 tokens: that, not compute, limits the baseline.
- **Curves with spread.** Goodput over concurrency, three runs a point, raw rows kept: 0.16 at the knee.

#### [day1#tomorrow-inside-the-engine] Tomorrow: three broken deployments, and the settings that fix them

*Next*

- Keep your sizing sheet and your curve: Day 2 starts from them.
- Read the vLLM page on chunked prefill and preemption (in the sources) before the session.
- Think of one prompt you know whose beginning changes on every request.

## Day 2: Scheduling, adapters and constrained decoding in the engine

Three seeded faults, then what tenant adapters and JSON grammars cost each step

#### [day2#title] Scheduling, adapters and constrained decoding in the engine

*SDAIA Academy · Inference Performance and Cost Engineering*

Day 2: Three seeded faults, then what tenant adapters and JSON grammars cost each step

AI Engineering Track · 4 teaching days + capstone day · 4 sessions · 4 labs · AE-401

#### [day2#yesterday-in-one-slide] The baseline serves 0.16 good requests per second; the peak brings 2.13

*Where Day 1 left us*

- **0.16** good requests per second at the knee, 6 users
- **~12** conversations of 2,000 tokens the cache holds
- **18%** of requests freeze over 1 s already at 2 users

Today: the scheduler and the cache, setting by setting, each change judged by a rerun against the objective.

#### [day2#review-checkpoint] Yesterday's claim, read again

*Review*

**Question:** The finance analyst reads the Day 1 curve and says: "throughput keeps rising to 16 users, so the engine has headroom; let us admit more visitors." What is wrong with the argument?

- A. The curve has too few runs to say anything
- B. A closed loop cannot measure throughput
- C. Throughput counts requests finished, met or not; past 6 users goodput falls
- D. Throughput only counts at the evening peak

#### [day2#three-faults] The platform engineer hands over three deployments, each broken in one setting

*The day's case*

| Deployment | What the visitors see | Lab |
| --- | --- | --- |
| Fault 1 | Long waits before the first word, even at 6 visitors | 2.1 |
| Fault 2 | Waits and answers that restart, the card's memory full | 2.1 |
| Fault 3 | Answers that freeze mid-sentence on document evenings | 2.2 |

The outcome asks for three diagnoses, each with its evidence and a rerun that meets the objective.

#### [day2#agenda] Scheduling, adapters and constrained decoding in the engine

*Today*

- **Session 1 · Continuous batching and admission**: How the scheduler admits sequences, and how queueing and preemption look in the metrics.
- **Session 2 · Long prompts slow short ones**: A long prefill stalls every decode in the batch unless it is cut into chunks.
- **Session 3 · Many adapters on one base model**: One base model can serve every tenant's adapter, if the slots fit the tenants and the ranks.
- **Session 4 · Structured output in the decoder**: Valid JSON is cheap only when the mask stays off the critical path and the grammar is compiled once.

### Session 1: Continuous batching and admission

#### [day2#s1] Continuous batching and admission

*Session 1*

- Explain iteration-level scheduling and the sequence cap
- Tell queueing from preemption by their metrics
- Choose a concurrency cap from a tail-latency and throughput plot

Course map: Day 2 of 4, session 1 of 4

#### [day2#iteration-level-scheduling] The engine rebuilds the batch at every step, not every request

*Continuous batching*

1. **Step** one forward pass
2. **Finished?** leave the batch at once
3. **Room?** waiting requests join
4. **Next step** a new batch

- A short answer does not wait for the longest answer in its batch to finish.
- Two limits decide who joins: the **sequence cap** (`max_num_seqs`) and the **token budget** per step (`max_num_batched_tokens`).
- A third limit is not a setting: free cache blocks.

#### [day2#engine-gauges] Four gauges tell you what the scheduler is doing

*Reading an engine*

| Gauge | vLLM metric | Reads as |
| --- | --- | --- |
| Running | `vllm:num_requests_running` | Sequences in the batch now |
| Waiting | `vllm:num_requests_waiting` | Requests not yet admitted |
| Cache usage | `vllm:kv_cache_usage_perc` | Share of blocks in use |
| Preemptions | `vllm:num_preemptions_total` | Sequences evicted and recomputed so far |

#### [day2#queueing-signature] Fault 1 runs at its cap with a queue and an empty cache

*Lab 2.1 · task 1*

- **1.93** running, mean (cap 2)
- **3.83** waiting, mean
- **19%** cache in use

> **Queueing.** The engine refuses work it has room for: the cap is the limit, not the card.

#### [day2#cap-sweep] Raising the cap from 2 to 6 takes the TTFT tail from 35 s to 1.5 s

*Lab 2.1 · tasks 2 and 3*

| Cap | Throughput (req/s) | p90 TTFT (s) | Attainment |
| --- | --- | --- | --- |
| 2 | 0.15 | 35.2 | 0% |
| 4 | 0.26 | 11.7 | 0% |
| 6 | 0.35 | 1.5 | 96% |
| 8 | 0.35 | 1.5 | 96% |
| 12 | 0.35 | 1.5 | 96% |

Past the number of users, a closed loop never fills a larger cap. Synthetic: the course simulator.

#### [day2#preemption-signature] Fault 2 admits everyone, fills the cache and throws work away

*Lab 2.1 · task 4*

- **712** cache blocks at 82% utilisation
- **87%** cache in use, mean
- **10.7** preemptions per 100 requests

A preempted sequence loses its cache and is recomputed from the start when room returns.

#### [day2#two-faults-opposite-fixes] Same symptom, opposite fixes: read the cache before you touch the cap

*Lab 2.1 · task 5*

- **Queueing.** Running at the cap, a queue, cache with room. **Raise the cap.**
- **Preemption.** Cache nearly full, preemptions rising. **Lower the cap or give the cache more memory.**

> **The rerun.** Cap 8 and 90% utilisation: 96% of requests meet the objective at 6 users.

#### [day2#admission-by-tokens] The engine admits a request when its next chunk fits, not its whole answer

*Admission*

- Admission checks the blocks for the prompt, or the next chunk of it, plus a small reserve.
- The answer's growth is not reserved: that is why the cache can run out mid-answer.
- A cap sized from Lab 1.2's arithmetic keeps answers from outgrowing the cache.

#### [day2#checkpoint-1] Which fault is it?

*Checkpoint*

**Question:** A deployment misses the objective at 10 visitors. Its gauges: 10 running, 6 waiting, cache 97% in use, preemptions climbing. The platform engineer wants to double the sequence cap. What do you tell him?

- A. Do not raise the cap: the cache is the limit; lower the cap or free memory for the cache
- B. Raise it: six requests are waiting
- C. Keep the cap and halve the token budget
- D. Rerun with a different load generator first

#### [day2#lab-2-1] The concurrency cap

Lab 2.1 · 25 min

Diagnose two seeded deployments, one queueing and one preempting under cache pressure, by varying the sequence cap and plotting tail latency against throughput.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-401/blob/main/labs/D2_1_vary_concurrency_cap.ipynb)

- [ ] Run the queueing deployment and read its metrics (5 min)
- [ ] Vary the sequence cap over five values (6 min)
- [ ] Plot p90 TTFT against throughput (5 min)
- [ ] Push into cache pressure and count preemptions (5 min)
- [ ] Choose the cap and write both diagnoses (4 min)
- [ ] ✱ Stretch: Admit by a token budget instead of a sequence count

### Session 2: Long prompts slow short ones

#### [day2#s2] Long prompts slow short ones

*Session 2*

- Recognise prefill interference in time per output token
- Tune chunked prefill with a token budget
- Confirm a fix with a rerun against the objective

Course map: Day 2 of 4, session 2 of 4

#### [day2#one-step-many-requests] A long prompt processed whole stops every answer in the batch

*Interference*

- Prefill and decode share each step. A 5,000-token prefill makes one step last over a second.
- Every running answer waits for that step before its next token: a **stall**.
- Averaged over 150 tokens, a one-second stall barely moves TPOT. The visitor sees the whole second.

#### [day2#chunked-prefill] Decode first, then fill the step's token budget with pieces of prompts

*Chunked prefill*

1. **Decodes** one token per running answer
2. **Budget left?** max_num_batched_tokens
3. **Prompt chunk** the next piece that fits

Every step stays short, so no answer stalls. The price: a long prompt needs several steps to its first token.

#### [day2#interference-measured] With chunking off, a quarter of requests meet the objective

*Lab 2.2 · task 2*

- **27%** attainment, 5 users, 35% documents
- **2.2 s** p90 of the chat answers' longest stall
- **114 ms** p90 chat TPOT: within its objective

TPOT alone says nothing is wrong. The stall says every chat answer froze.

#### [day2#budget-trade-off] A smaller budget protects chat and makes documents wait

*Lab 2.2 · tasks 3 and 4*

| Token budget | Attainment | Chat stall p90 (s) | Document TTFT p90 (s) |
| --- | --- | --- | --- |
| Off, 8,192 | 27% | 2.21 | 2.12 |
| 512 | 93% | 0.18 | 2.47 |
| 1,024 | 96% | 0.35 | 2.20 |
| 2,048 | 96% | 0.68 | 2.09 |

Synthetic: the course simulator, one run per budget. The rerun at 1,024 meets the objective.

#### [day2#third-diagnosis] A diagnosis is a symptom, a metric, a change and a rerun

*Lab 2.2 · task 5*

> **Fault 3.** Chat answers froze for 2.2 s at p90 while documents were prefilled whole (chunked prefill off). With chunked prefill and a budget of 1,024 tokens, the stall p90 is 0.35 s and 96% of requests meet the objective.

The same four parts for Faults 1 and 2 make the three diagnoses of the outcome.

#### [day2#chat-first] A priority for chat moves the wait, it does not remove it

*Stretch*

- A chat-first policy lets waiting chat requests go ahead of waiting documents.
- Chat TTFT falls; document TTFT rises. The sum of the work is the same.
- vLLM exposes a priority policy (`--scheduling-policy priority`) with a priority per request.

#### [day2#checkpoint-2] Where did the freeze come from?

*Checkpoint*

**Question:** The evaluation lead reports that English chat answers freeze for about a second, several times an evening, while TPOT p90 stays at 110 ms. Chunked prefill is on with a budget of 8,192 tokens. What is the most likely cause?

- A. Decoding is too slow for English
- B. The cache is full and answers are preempted
- C. The sequence cap is too low
- D. The budget is so large that a whole long prompt still fits in one step

#### [day2#lab-2-2] Long documents and chat, chunked or not

Lab 2.2 · 25 min

Mix long-document and chat traffic, measure chat TPOT with chunked prefill off and with three token budgets, and confirm the fix.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-401/blob/main/labs/D2_2_mix_long_document.ipynb)

- [ ] Load the mixed trace (3 min)
- [ ] Chunked prefill off: chat TPOT and document TTFT (6 min)
- [ ] Chunked prefill on at three token budgets (7 min)
- [ ] Plot both latencies over the budget (5 min)
- [ ] Write the diagnosis and rerun to the objective (4 min)
- [ ] ✱ Stretch: Give chat requests priority over documents

### Session 3: Many adapters on one base model

#### [day2#s3] Many adapters on one base model

*Session 3*

- Size the memory that adapter slots take from the cache
- Set the adapters per batch and the slot rank for the tenants served
- Prove that adapters keep each tenant's cache blocks apart

Course map: Day 2 of 4, session 3 of 4

#### [day2#three-organisers-one-card] Three organisers want their own model behaviour; the node has one card for the assistant

*The request of the morning*

| Design | What runs on the card | Cards |
| --- | --- | --- |
| Rules in the prompt (today) | One model; 448 to 576 tokens of tenant rules per prompt | 1 |
| Three merged models | Each adapter merged into its own 16 GB copy | 3 |
| One base, three adapters | One model, a low-rank adapter per request | 1 |

The prompt already uses AE-312's stable-first layout and a salt per tenant: about 55% of blocks are reused.

#### [day2#lora-in-one-slide] An adapter adds two thin matrices beside a frozen projection

*Recap: low-rank adapters (taught in full in the elective AE-310)*

- A projection din → dout gains A (din × r) and B (r × dout); the output adds x·A·B.
- The base weights never change and are read once per step for every tenant.

> **Per layer of Qwen3-8B:** query, key, value, output, gate, up and down projections give r × 75,776 parameters; over 36 layers, r × 2,727,936.

#### [day2#slots-before-cache] Adapter slots are reserved before the cache, each at the largest rank allowed

*Lab 2.3 · task 1*

| Slots × rank | Adapter memory | Cache blocks | Blocks lost |
| --- | --- | --- | --- |
| None | 0 | 1,525 | 0 |
| 1 × 64 | 349 MB | 1,377 | 148 |
| 3 × 16 | 262 MB | 1,414 | 111 |
| 3 × 64 | 1,048 MB | 1,081 | 444 |

16-bit adapters; a 16-token block is 2.36 MB; rank 16 is 87 MB per adapter.

#### [day2#lora-engine-settings] Two settings decide the cost: adapters per batch and the size of a slot

*The engine's settings*

```bash
vllm serve Qwen/Qwen3-8B --enable-lora \
  --lora-modules arts_festival=./adapters/arts_festival \
    concerts=./adapters/concerts heritage_week=./adapters/heritage_week \
  --max-loras 3 --max-lora-rank 16 --max-cpu-loras 3
```

- `--max-loras`: distinct adapters in one batch (default 1).
- `--max-lora-rank`: every slot is sized for it; an adapter above it cannot be loaded.
- A request names its adapter as the model: `"model": "concerts"`.

#### [day2#one-slot-serialises] With one slot, the engine serves one tenant at a time

*Lab 2.3 · task 2*

- **33%** of requests meet the objective, 8 users
- **59.5 s** time to first token, p90
- **79 ms** time per output token, p50: the steps are fast

A request whose adapter is not in the batch waits until the running tenant's requests finish.

#### [day2#largest-rank-sets-slots] One rank-64 adapter makes every slot rank 64; at rank 16, all three tenants meet the objective

*Lab 2.3 · tasks 3 and 4*

| Setting | Attainment | Heritage week | TTFT p90 | Cache blocks |
| --- | --- | --- | --- | --- |
| No adapters | 98.9% | 100% | 1.12 s | 1,525 |
| 1 slot, rank 64 | 33.3% | 12.5% | 59.5 s | 1,377 |
| 3 slots, rank 64 | 91.5% | 83.3% | 1.44 s | 1,081 |
| 3 slots, rank 16 | 98.9% | 100% | 1.10 s | 1,414 |

Synthetic: course simulator, 8 users, 300 requests. The heritage-week adapter, retrained at rank 16, passed its organiser's evaluation.

#### [day2#adapter-step-cost] Each distinct adapter in a step adds a small product per projection

*What a mixed batch costs*

- The base multiply runs once per batch; each request adds x·A·B with its own adapter.
- Punica: one kernel for mixed adapters, about 2 ms more per token.
- S-LoRA: adapters paged from host memory, up to 4 times naive throughput.

> **Simulator (synthetic):** 0.8 ms per step with any adapter, 0.6 ms per distinct adapter, plus the adapter's bytes.

#### [day2#adapter-in-hash] The adapter is part of every block's hash, so tenants never share a block

*Lab 2.3 · task 4*

- **8,880** blocks reused across tenants, no adapters, no salt
- **0** across tenants, adapters, no salt
- **pass** isolation test on every request

vLLM adds the adapter's identity, like a cache salt, to the extra keys of each block's hash.

#### [day2#shorter-not-cheaper] Adapters remove 500 prompt tokens, and prefill hardly changes

*Lab 2.3 · task 4*

| Setting | Prompt tokens | Computed after reuse |
| --- | --- | --- |
| Rules in the prompt | 2,032 | 834 |
| Rules in the adapters | 1,530 | 839 |

The tenant rules were already reused from the prefix cache: adapters buy behaviour per tenant on one card, not prefill time.

#### [day2#adapters-or-merged] One card with three adapters costs a third of three merged models

*Lab 2.3 · task 5*

- **One base, three adapters: 4.10 SAR per hour.** Rank-16 slots, three per batch. Revisit for a fourth tenant or a larger rank.
- **Three merged models: 12.30 SAR per hour.** No adapter cost per step; a failure stops one tenant only.

Fictional leases: 3.20 SAR per L4 hour plus 0.90 for the node's share (data/prices.json).

#### [day2#checkpoint-3] A fourth tenant arrives

*Checkpoint*

**Question:** A fourth organiser joins with a rank-32 adapter. The engine runs with three slots of rank 16 and meets the objective. What is the right first change?

- A. Raise the slots to four and keep rank 16
- B. Four slots sized for rank 32, priced in cache blocks and rerun at the peak
- C. Add a cache salt for the new tenant
- D. Merge all four adapters into separate cards at once

#### [day2#lab-2-3] Three tenant adapters on one base model

Lab 2.3 · 25 min

Size the adapter slots by hand, find the setting that serialises the tenants and the adapter that enlarges every slot, then check isolation and price one card against three merged models.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-401/blob/main/labs/D2_3_serve_tenant_adapters.ipynb)

- [ ] Adapter memory by hand (5 min)
- [ ] One adapter slot (5 min)
- [ ] Three slots at rank 64 (5 min)
- [ ] Retrained at rank 16, and the isolation test (5 min)
- [ ] Adapters or three merged models (5 min)
- [ ] ✱ Stretch: Two slots for three tenants

### Session 4: Structured output in the decoder

#### [day2#s4] Structured output in the decoder

*Session 4*

- Explain how a grammar becomes a token mask at every step
- Measure the cost of the mask, the grammar compile and the output format
- Choose constrained-decoding settings that keep actions valid and on time

Course map: Day 2 of 4, session 4 of 4

#### [day2#json-actions] When a concert moves, eight in ten chat requests end in a JSON action

*A rescheduled evening*

```json
{"action":"change_booking","booking":"B-20417","to_day":"2027-03-12","seats":2}
```

- The booking system reads the object as it is: an answer that does not parse is a change the visitor must ask for again.
- With the format asked for in the prompt only, **8.2%** of actions failed to parse or were cut.

#### [day2#grammar-to-mask] A grammar becomes a mask over 151,936 tokens before every token

*Recap from AE-202 and AE-203: constrained decoding*

1. **Schema** JSON schema of the action
2. **Compile** a grammar, once per schema
3. **Mask** valid next tokens, every step
4. **Sample** only among valid tokens

- Outlines indexes the grammar's states over the vocabulary ahead of time.
- XGrammar precomputes the tokens whose validity does not depend on the stack and checks only the rest at run time.

#### [day2#structured-request] The schema travels with the request; the engine picks the grammar backend

*The request*

```python
client.chat.completions.create(
    model="Qwen/Qwen3-8B", messages=messages, max_tokens=96,
    extra_body={"structured_outputs": {"json": BOOKING_ACTION_SCHEMA}})
```

- vLLM accepts a choice list, a regular expression, a JSON schema or a grammar; backends include XGrammar and guidance.
- The same request with the OpenAI-compatible `response_format` and a `json_schema` works too.

#### [day2#serial-mask] A mask walked on the critical path adds a third to every step

*Lab 2.4 · task 2*

| Setting | TPOT p50 | Attainment | Actions valid |
| --- | --- | --- | --- |
| Format in the prompt only | 98 ms | 93.5% | 91.8% |
| Grammar, mask walked after each step | 131 ms | 82.9% | 98.5% |

12 ms of processor time per constrained sequence per step (synthetic); about 2.7 constrained sequences per step at a cap of 8.

#### [day2#overlap-or-precompute] Overlap hides the mask while it is shorter than the step; precomputing removes it

*Lab 2.4 · task 3*

| Mask | TPOT p50 | Attainment |
| --- | --- | --- |
| Walked, after the step | 131 ms | 82.9% |
| Walked, during the step | 98 ms | 93.5% |
| Precomputed index, during the step | 98 ms | 93.5% |

> **The limit:** a 95 ms step hides at most 7 walked masks of 12 ms. Tomorrow the cap rises to 32, and only the precomputed mask stays hidden.

#### [day2#compile-queue] A schema built per request compiles every time, and actions queue for the compiler

*Lab 2.4 · task 4*

- **150** grammars compiled, against 3 with one schema per tenant
- **5.0 s** time to first token of actions, p90
- **57.9%** attainment, from 93.5%

The integration listed each visitor's booking numbers in an `enum`, so no two schemas matched and the grammar cache never hit.

#### [day2#format-tokens] Indented JSON spends a third more tokens and is cut at the answer cap

*Lab 2.4 · task 5*

| Output style | Tokens per action | Actions valid |
| --- | --- | --- |
| Compact | 47 | 98.5% |
| Indented | 62 | 37.8% |

Answer cap of 64 tokens. A grammar decides which tokens come next, not how many the request allows.

#### [day2#good-actions] Count good actions: parsed, complete and on time

*Lab 2.4 · the settings*

| Setting | Good actions | Attainment |
| --- | --- | --- |
| Format in the prompt only | 88.1% | 93.5% |
| Grammar, mask after the step | 78.4% | 82.9% |
| Schema per request | 37.0% | 57.9% |
| Precomputed mask in overlap, schema per tenant, compact | 94.0% | 93.5% |

Synthetic: the course simulator, 8 users, 240 requests on a rescheduled evening.

#### [day2#checkpoint-4] Faster after the grammar, but not every action

*Checkpoint*

**Question:** After the changes, actions are fast and on time, yet about 2 in 100 still fail to parse. The mask is precomputed and the schema is cached. What should the platform engineer check first?

- A. Switch to another grammar backend
- B. Whether those actions stopped at the answer cap before the object closed
- C. Add a cache salt for the booking actions
- D. Turn the mask overlap off and on again

#### [day2#lab-2-4] What a JSON constraint costs the decoder

Lab 2.4 · 25 min

On a rescheduled evening, measure invalid JSON actions without a grammar, then price the mask on the critical path, the grammar compile queue and the output style.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-401/blob/main/labs/D2_4_price_json_constraints.ipynb)

- [ ] The format asked for in the prompt only (4 min)
- [ ] A grammar with the mask on the critical path (5 min)
- [ ] Overlap the mask, or precompute it (5 min)
- [ ] A schema per request: the compile queue (5 min)
- [ ] Pretty or compact, and the answer cap (6 min)
- [ ] ✱ Stretch: The same settings on a usual evening

#### [day2#day-2-recap] Read the gauges, keep steps short, price what each request adds to a step

*Day 2 · three things to keep*

- **Gauges before settings.** Queueing and preemption look alike in latency and need opposite fixes.
- **Short steps.** Chunked prefill at 1,024 tokens: from 27% to 96% of requests meeting the objective.
- **Slots and masks.** Three rank-16 adapter slots serve three tenants on one card; a precomputed mask and a cached schema make valid JSON almost free.

#### [day2#tomorrow-precision-and-models] Tomorrow: fewer bits, a draft model and the card itself, each against a quality floor

*Next*

- Keep the three diagnoses and the isolation test: the capstone report starts from them.
- Read the abstract of AWQ or LLM.int8() (in the sources).
- Compare the L40S and the L4 in data/accelerators.json: memory, bandwidth and operations per second.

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

## Day 4: Across replicas and cards

Disaggregation, routing, the waiting queue and one model on two cards

#### [day4#title] Across replicas and cards

*SDAIA Academy · Inference Performance and Cost Engineering*

Day 4: Disaggregation, routing, the waiting queue and one model on two cards

AI Engineering Track · 4 teaching days + capstone day · 4 sessions · 4 labs · AE-401

#### [day4#where-day-3-left-us] One card in 8 bits meets the objective in the first minutes of the peak

*Where Day 3 left us*

- **100%** attainment, 8-bit weights and cache, first five minutes of the peak
- **2.5** good requests per second one replica sustains
- **3 + 1** L4 cards in 8 bits for next season's peak, with one spare

Today: a festival's closing night, several cards, the waiting queue and the tail.

#### [day4#review-checkpoint] Yesterday's trade, read again

*Review*

**Question:** A new 3-bit format frees 1.2 GB more than 4-bit and scores 0.845 in English. Nobody has scored it in Arabic yet. What do you tell the platform engineer?

- A. Ship it: English is above its floor, so Arabic will be too
- B. Ship it: the extra cache is worth any small loss
- C. Never use formats under 8 bits
- D. Score it in Arabic against the floor before any decision

#### [day4#agenda] Across replicas and cards

*Today*

- **Session 1 · Disaggregated prefill and decode**: Separate pools stop prefills from stalling decodes, at the price of moving the cache.
- **Session 2 · Routing across replicas**: Where a request lands decides whether its prefix is already cached.
- **Session 3 · Queueing, answer length and the tail**: Near the knee, the order of the queue decides who waits, and aging bounds the worst wait.
- **Session 4 · One model on two cards**: Splitting a model that fits on one card pays only on a fast link, and makes one failure domain.

### Session 1: Disaggregated prefill and decode

#### [day4#s1] Disaggregated prefill and decode

*Session 1*

- Predict the load on separate prefill and decode pools
- Compute the cost of moving the cache between them
- State when disaggregation pays for a traffic mix

Course map: Day 4 of 4, session 1 of 4

#### [day4#split-the-phases] Prefill on one pool, decode on another, the cache moved between them

*Disaggregation*

1. **Prefill pool** computes the prompt
2. **Transfer** the prompt's cache, over the link
3. **Decode pool** steps never carry a prompt

- Each pool can be sized and configured for its phase.
- The price: the transfer, and two pools to keep busy.

#### [day4#predict-pools] One prefill card would be busy 38% of the time; the transfer costs 12 ms

*Lab 4.1 · tasks 1 and 2*

- **38%** busy share of one prefill card, 2.7 requests a second, half with documents
- **34** sequences decoding at once, by Little's law
- **12 ms** cache transfer for the mean prompt; 37 ms for 10,000 tokens

#### [day4#predict-steps] The prediction matches the supplied runs: shorter stalls when split, but no gain

*Lab 4.1 · tasks 3 and 4*

| Two cards | Predicted longest step | Stall p90 | TPOT p50 | Document TTFT p90 | Attainment |
| --- | --- | --- | --- | --- | --- |
| Together, chunked at 1,024 | 0.168 s | 0.18 s | 63 ms | 0.88 s | 96.5% |
| Split, one prefill and one decode | 0.074 s | 0.13 s | 74 ms | 1.14 s | 93.9% |

32 users, 50% documents, 8-bit weights and cache. Supplied runs of the course simulator.

#### [day4#when-it-pays] With a 150 ms stall limit, only the split meets the objective

*Lab 4.1 · task 5*

| Item | Value |
| --- | --- |
| Together, stall limit 1.0 s | 96.5% |
| Split, stall limit 1.0 s | 93.9% |
| Together, stall limit 0.15 s | 13.0% |
| Split, stall limit 0.15 s | 92.2% |

> **Condition.** Disaggregation pays when the pause limit is shorter than a step that carries a prompt chunk.

#### [day4#checkpoint-1] Split the cards?

*Checkpoint*

**Question:** Another authority's assistant answers short questions with 3,000-token answers, under a 100 ms TPOT limit and a 1 s stall limit. Chunked prefill keeps its stall at 0.2 s. It has two cards. Should it disaggregate?

- A. Yes: disaggregation always lowers TPOT
- B. Not on this evidence: the stall already meets its limit and prompts are short
- C. No: the cache transfer would break the TTFT objective
- D. Yes: long answers need a dedicated prefill card

#### [day4#lab-4-1] When disaggregation pays

Lab 4.1 · 25 min

Predict when splitting prefill and decode pays on long prompts, then check the prediction against a supplied run.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-401/blob/main/labs/D4_1_predict_when_disaggregation.ipynb)

- [ ] Predict prefill and decode pool load (6 min)
- [ ] Cache transfer time per request (4 min)
- [ ] Predicted TTFT and TPOT, together and split (5 min)
- [ ] Compare with the supplied run (6 min)
- [ ] State the condition when it pays (4 min)
- [ ] ✱ Stretch: Change the share of long prompts and predict again

### Session 2: Routing across replicas

#### [day4#s2] Routing across replicas

*Session 2*

- Compare round-robin and prefix-aware routing on cache hits and latency
- Write a prefix-aware router with a load limit
- Detect a hot spot and correct it

Course map: Day 4 of 4, session 2 of 4

#### [day4#block-hash-recall] A replica reuses a block only if every token before it, and its salt or adapter, match

*Recall: the engine's prefix cache*

- Each full block of 16 tokens is hashed with the hash of the block before it and extra keys: the cache salt, the adapter.
- The stable-first layout (AE-312) puts the shared instructions in the first blocks; a conversation's history follows.
- Each replica holds its own blocks: a history computed on one is a miss on another.

#### [day4#where-it-lands] Round robin sends a conversation's next turn to a replica that has not seen it

*Routing*

- Each replica has its own cache: history computed on one is not on another.
- A prefix-aware router sends each turn where its prefix is cached.
- Affinity piles bursts on one replica unless the router also watches load.

Recap from AE-307: inference-aware gateways. Here the question is narrower: what affinity does to one tenant's night and to the tail of the objective.

#### [day4#closing-night] Affinity with a load limit serves 99% on the closing night; round robin 94%

*Lab 4.2 · tasks 1 to 3*

| Router, 3 replicas | Hit rate | p90 TTFT | Attainment |
| --- | --- | --- | --- |
| Round robin | 77.3% | 1.55 s | 93.5% |
| By conversation, no limit | 80.8% | 3.77 s | 78.7% |
| By conversation, limit 24 | 77.9% | 0.78 s | 99.4% |

The evening peak played four times faster: about 8 requests per second. Synthetic: the course simulator.

#### [day4#hot-spot] Routing by tenant puts half the night on one replica

*Lab 4.2 · task 4*

| Item | Value |
| --- | --- |
| Replica 1, arts festival | 49% of requests |
| Replica 2, concert series | 33% |
| Replica 0, heritage week | 18% |

Attainment 52%: the arts festival's replica drowns while the heritage week's replica idles. Highest hit rate of all routers.

#### [day4#router-rule] Route by conversation, fall back to the least-loaded replica

*Lab 4.2 · task 5*

```python
def by_session(engines, r, state, limit=24):
    i = zlib.crc32(r.session.encode()) % len(engines)
    if load(engines[i]) > limit:
        i = min(range(len(engines)), key=lambda j: load(engines[j]))
    return engines[i]
```

A stable hash, so a turn finds its history; a limit, so no replica takes a burst alone.

#### [day4#checkpoint-2] Read the replica metrics

*Checkpoint*

**Question:** On three replicas, one shows 30 requests waiting and the cache 95% full; the other two show nothing waiting and the cache 20% full. The router hashes the tenant. What is the fix?

- A. Add a fourth replica
- B. Raise the sequence cap on the busy replica
- C. Route by conversation with a load limit, so the busy tenant spreads over all replicas
- D. Remove the cache salt so the replicas can share blocks

#### [day4#lab-4-2] Round robin or prefix-aware

Lab 4.2 · 25 min

Replay a multi-turn trace on three replicas, round robin against a prefix-aware router you write, and compare hits, latency and balance.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-401/blob/main/labs/D4_2_compare_round_robin.ipynb)

- [ ] Replay round robin on three replicas (5 min)
- [ ] Write a prefix-aware router (7 min)
- [ ] Compare hit rate, TTFT and balance (6 min)
- [ ] Find the hot spot of one tenant (4 min)
- [ ] Choose, with a fallback rule (3 min)
- [ ] ✱ Stretch: Session affinity with a load cap

### Session 3: Queueing, answer length and the tail

#### [day4#s3] Queueing, answer length and the tail

*Session 3*

- Check engine logs against Little's law
- Find the knee where waiting leaves the objective
- Choose a queue order and bound the worst wait

Course map: Day 4 of 4, session 3 of 4

#### [day4#littles-law] Little's law: requests inside equal arrival rate times time inside

*Queueing*

- L = λW holds for any stable system, whatever the order of service. AE-307 used it to size replicas; here it checks the instruments.
- The engine log gives L: running plus waiting, averaged over time.
- The client table gives λ and W: arrivals per second, and each request's end-to-end time.

> **Lab 4.3 · task 1:** L = 21.2 from the engine log; λW = 20.4 from the client. One L4 in 8 bits, cap 32, the peak at 1.15 times its speed.

#### [day4#the-knee] Waiting stays near zero, then 13% more load multiplies it by ten

*Lab 4.3 · task 2*

[Image: Waiting before admission and time to first token at the 90th percentile against the arrival rate on one L4 with a cap of 32: both stay low until about 2.1 requests per second, then rise steeply past the 2 s objective.]

The knee of AE-205's load test, on one card: two minutes of the evening peak replayed at 0.8 to 1.3 times its speed. Synthetic: the course simulator.

#### [day4#why-the-knee] Waiting grows with utilisation over its remainder, and with the spread of service times

*Why the curve bends*

> **Kingman's approximation, one server:** wait ≈ ρ / (1 − ρ) × (ca² + cs²) / 2 × mean service time

- At ρ = 0.8 the first factor is 4; at 0.9 it is 9; at 0.95 it is 19.
- The assistant's answers run from 19 to 520 tokens: the service times vary widely, so cs is large.
- A batching engine is many servers sharing one step, so the formula gives the shape, not the number.

#### [day4#head-of-line] A 500-token answer admitted first makes the short ones behind it wait

*First come, first served*

- With the cap reached, a new request waits until a running one finishes.
- First come, first served admits the next arrival, however long its answer will be.
- Serving the shortest job first minimises the mean wait of jobs whose lengths are known (a classic scheduling result); answer lengths are not known in advance.

> **In vLLM:** `--scheduling-policy priority` orders the waiting queue by a `priority` sent with each request, lower first, then by arrival.

#### [day4#shortest-first] Shortest answer first lifts attainment from 84% to 94%, and long answers pay

*Lab 4.3 · task 3*

| Order of the queue | Attainment | TTFT p90 | TTFT p99 | Worst wait |
| --- | --- | --- | --- | --- |
| First come, first served | 84.0% | 2.23 s | 2.64 s | 2.73 s |
| Shortest first, exact lengths | 93.6% | 1.30 s | 5.63 s | 8.94 s |

The peak at 1.3 times its speed on one L4, cap 32. Synthetic: the course simulator.

#### [day4#who-pays] Short answers wait a quarter as long; long answers wait twice as long

*Lab 4.3 · task 3*

| Answer length | Mean wait, first come | Mean wait, shortest first |
| --- | --- | --- |
| Under 100 tokens | 0.80 s | 0.18 s |
| 100 to 299 tokens | 0.61 s | 0.48 s |
| 300 tokens and over | 0.83 s | 1.69 s |

Long answers are event terms and access rules: often the visitors with the hardest questions.

#### [day4#noisy-predictions] With real predictions most of the gain remains

*Lab 4.3 · task 4*

| Predicted length | Attainment | TTFT p90 | TTFT p99 |
| --- | --- | --- | --- |
| Exact | 93.6% | 1.30 s | 5.63 s |
| Error spread 0.5 (within about 1.6 times) | 92.0% | 1.46 s | 7.67 s |
| Error spread 1.0 (within about 2.7 times) | 90.4% | 1.86 s | 7.64 s |

First come, first served: 84.0%. The error is log-normal on the true length.

#### [day4#aging] Aging bounds the worst wait at 4.4 s for two points of attainment

*Lab 4.3 · task 5*

| Policy (error spread 0.5) | Attainment | TTFT p99 | Worst wait |
| --- | --- | --- | --- |
| Shortest first | 92.0% | 7.67 s | 8.61 s |
| Shortest first, aging at 4 s | 89.6% | 4.21 s | 4.36 s |

Aging: a request that has waited more than 4 s goes to the front. In the simulator the engine applies it; vLLM's priority is fixed at arrival, so a gateway must apply it.

#### [day4#checkpoint-3] The log and the client disagree

*Checkpoint*

**Question:** At the peak, the engine log averages 18 requests inside the engine. The load generator reports 2.0 arrivals per second and a mean end-to-end time of 15 s. What should the platform engineer suspect first?

- A. The scheduling policy breaks Little's law
- B. Requests wait about 6 s somewhere outside the engine, such as a gateway queue
- C. The cap hides waiting requests from the log
- D. Preemptions remove requests from the count

#### [day4#lab-4-3] Queueing, answer length and the tail

Lab 4.3 · 25 min

Check the engine log against Little's law, find the knee of one card, then order the queue by predicted answer length with noisy predictions and an aging rule.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-401/blob/main/labs/D4_3_queue_tail_policy.ipynb)

- [ ] Little's law on the engine log (5 min)
- [ ] Load and the knee (6 min)
- [ ] Shortest predicted answer first (5 min)
- [ ] Predictions are noisy (4 min)
- [ ] Aging, and the policy you would ship (5 min)
- [ ] ✱ Stretch: Aging at 2 s and at 8 s

### Session 4: One model on two cards

#### [day4#s4] One model on two cards

*Session 4*

- Compute the cache and the all-reduce cost of tensor parallelism
- Compare tensor parallelism with two replicas on a busy evening
- State the link time and failure domain a topology rests on

Course map: Day 4 of 4, session 4 of 4

#### [day4#second-card] Two cards can be two replicas, or one engine that splits every layer

*A second L4 in the node*

- **Two replicas.** Each card holds the whole model and its own cache; a router chooses (Session 2). A failure stops half.
- **Tensor parallel over two cards.** Each card holds half of every weight matrix and half of the cache; the halves are added after each block. A failure stops both.

The two L4s talk over PCIe, with no NVLink between them.

#### [day4#tp-cache] Stored once over two cards, the weights leave a third more cache

*Lab 4.4 · task 1*

- **20,004** blocks: two replicas of 10,002
- **26,957** blocks: one engine over two cards

8-bit weights (8.2 GB) and cache, memory use 0.90, a runtime reserve of 1.6 GB per card.

#### [day4#allreduce-bill] Each step pays 72 all-reduces, and reads half the weights per card

*Lab 4.4 · task 2*

| Decode step | Sequences | Step | All-reduce | Tokens/s on two cards |
| --- | --- | --- | --- | --- |
| Two replicas | 32 each | 61.2 ms | 0 | 1,046 |
| Tensor parallel | 64 | 49.8 ms | 4.0 ms | 1,286 |

Two all-reduces per layer (after attention and after the feed-forward block), 36 layers. Simulator's link: about 30 µs per all-reduce plus 20 GB/s.

#### [day4#replay-busy] At three times the peak, the split engine meets the objective and the replicas do not

*Lab 4.4 · task 3*

| Two L4s, 8-bit | Attainment | TTFT p90 | TPOT p50 |
| --- | --- | --- | --- |
| Two replicas, round robin, cap 32 each | 81.1% | 2.72 s | 67 ms |
| Tensor parallel, cap 64 | 100% | 0.54 s | 51 ms |

90 s of the evening peak at three times its speed: 6.8 requests per second. Synthetic: the course simulator.

#### [day4#link-sensitivity] At 300 µs per all-reduce, the split engine falls to half

*Lab 4.4 · task 4*

| All-reduce time | Attainment | TTFT p90 | TPOT p50 |
| --- | --- | --- | --- |
| 30 µs (simulator's assumption) | 100% | 0.54 s | 51 ms |
| 100 µs | 100% | 1.26 s | 59 ms |
| 300 µs | 49.7% | 5.63 s | 75 ms |

Two replicas: 81.1% at any link speed. Measure the node's all-reduce time before choosing, for example with the NCCL tests.

#### [day4#pipeline-stages] Pipeline stages send one small transfer per step, and do not shorten a token

*Lab 4.4 · task 5*

- **524 kB** activations between two stages, 64 sequences, about 56 µs
- **4.0 ms** of all-reduce per step with tensor parallelism

Each card holds 18 of the 36 layers. A token passes both stages one after the other; throughput comes from a different batch in each stage.

#### [day4#topology-decision] Split the model only when you have measured the link and accepted one failure domain

*The decision*

| Question | Two replicas | Tensor parallel |
| --- | --- | --- |
| Cache and time per token | Less cache, slower tokens | More cache, faster tokens |
| Depends on the link | No | Yes: measure the all-reduce |
| One card fails | Half the capacity remains | Both stop |
| Router of Session 2 | Chooses between two | One target |

#### [day4#capstone-plan] The capstone starts from the deployment of Monday morning

*The capstone*

- **You get.** The baseline configuration, the trace, the evaluation outcomes, the prices, the simulator and the stand-in endpoint.
- **You submit.** A public repository: raw benchmark files, engine logs, quality by language, a design document and the commit history.

Defence: 12 minutes of talk and 8 of questions, in front of a panel playing the head of visitor digital services, the data protection officer and the finance analyst.

#### [day4#checkpoint-4] The second card on a slow link

*Checkpoint*

**Question:** On the authority's node the measured all-reduce between the two L4s takes 280 µs. The service must hold the objective at twice today's peak, and one card failure must not stop the service. Which design fits?

- A. Tensor parallel over the two cards
- B. One prefill card and one decode card
- C. Pipeline stages over the two cards
- D. Two replicas behind the router with a load limit, sized at 80% of one card's capacity each

#### [day4#lab-4-4] One model on two cards: tensor parallel or two replicas

Lab 4.4 · 25 min

Compute the cache and the all-reduce bill of tensor parallelism over two L4s, replay three times the peak against two replicas, test the decision against a slower link and place pipeline stages by hand.

[Open in Colab](https://colab.research.google.com/github/SDAIAAcademy/ae-401/blob/main/labs/D4_4_tensor_parallel_or_replicas.ipynb)

- [ ] Cache on two cards, by hand (5 min)
- [ ] The all-reduce bill of one step (5 min)
- [ ] Replay three times the peak (5 min)
- [ ] How slow a link turns the answer (5 min)
- [ ] Pipeline stages by hand, and the decision (5 min)
- [ ] ✱ Stretch: The same comparison in 16 bits

#### [day4#course-recap] Predict, measure with spread, change one thing, re-evaluate in both languages, then arrange the cards

*Four days · what to keep*

- **From 0.16 to 2.5.** Good requests per second on one L4: scheduling, the prompt, 8-bit weights and cache.
- **Quality held.** Every change scored against the floors per language, with intervals and paired differences.
- **The topology from measurements.** The card and its spare, replicas or a split model, the router's limit and the queue's order: each with the run that supports it.

#### [day4#next-capstone] Capstone: tune Monday's deployment and defend it

*Next*

- Start from `labs/capstone/`, your serving table and your card plan.
- Commit as you go: the history is part of the evidence.
- Bring the one decision you want the Director to take.

## Capstone: Capstone project presentations

Twelve minutes of evidence and eight of questions, with one traffic change predicted and rerun

#### [capstone#title] Capstone project presentations

*SDAIA Academy · Inference Performance and Cost Engineering*

Capstone: Twelve minutes of evidence and eight of questions, with one traffic change predicted and rerun

AI Engineering Track · 4 teaching days + capstone day · 12 min talk and demo · 8 min Q&A · AE-401

#### [capstone#agenda] How the presentations run

*Capstone*

- **Expectations and final prep**: the rubric, a last rehearsal, then the first presentations
- **Presentations**: each one timed, with questions after it
- **Review and closing**: peer feedback, the trainer's review, what next

#### [capstone#the-task] Monday's deployment, tuned to the objective at the lowest cost per successful request

*Capstone*

- **The brief from the head of visitor digital services.** 90% of peak requests within 2.0 s to the first token, 150 ms a token and no pause over 1.0 s; Arabic at least 0.73 and English 0.81; no cache block across tenants; valid JSON actions.
- **The evidence.** A public repository: raw benchmark rows, engine logs, quality by language, the isolation test, a design document with the topology and the cost per successful request, and the commit history.

#### [capstone#rubric] The rubric

*How presentations are scored*

| Item | Value |
| --- | --- |
| Cost model | 15% |
| Benchmark method | 25% |
| Optimisations with re-evaluation | 25% |
| Topology design | 20% |
| Reproducibility | 15% |

> **Three runs a point, raw rows in the repository.** A claim without a number is a plan, not a result.

#### [capstone#format] 12 minutes of talk, 8 minutes of questions

*Format*

- **1 · The baseline.** The curve of the provided deployment and the three diagnoses.
- **2 · What you changed.** Each change with goodput and quality per language; the topology.
- **3 · The decision.** Cost per successful request against the quote, and what the Director must accept.

> **In the questions.** The assessor changes the traffic mix; you predict the goodput effect, then rerun one point.

#### [capstone#running-order] Who presents when

*Running order*

| # | Presenter | Project |
| --- | --- | --- |
| 1 |  |  |
| 2 |  |  |
| 3 |  |  |
| 4 |  |  |
| 5 |  |  |
| 6 |  |  |
| 7 |  |  |
| 8 |  |  |

#### [capstone#final-prep] Final prep · 20 minutes

*Before the first presentation*

Rehearse once, record a backup, try the demo on this screen.

#### [capstone#now-presenting] Talk

*Now presenting*

##### Questions

#### [capstone#review] What the presentations showed

*Trainer review*

- **Strongest patterns.** What several projects got right.
- **Common gaps.** What most projects would fix next.
- **One surprise.** Something nobody expected.

#### [capstone#what-next] Keep going

*After the course*

- **Your project stays yours:** keep it reproducible and add the next improvement you named today
- **The follow-up task:** within a month, repeat the method on your own deployment or a public trace: baseline curve, one change with its re-evaluation, cost per successful request

#### [capstone#thanks] Thank you

*SDAIA Academy*

Inference Performance and Cost Engineering
