---
course: "Inference Performance and Cost Engineering"
code: "AE-401"
version: "2027.5.1"
deck: "day1"
day: 1
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ae-401/slides/day1.html"
---

# Inference Performance and Cost Engineering

## Day 1: Model the cost first

Prefill, decode, cache and goodput: predict before you measure

#### [day1#title] Model the cost first

*SDAIA Academy · Inference Performance and Cost Engineering*

Day 1: Prefill, decode, cache and goodput: predict before you measure

AI Engineering Track · 4 teaching days + capstone day · 4 sessions · 4 labs · AE-401

#### [day1#agenda] Model the cost first

*Today*

- **Session 1 · Prefill and decode are different problems**: What one token costs, in operations and in bytes, and how long that takes.
- **Session 2 · Key-value cache arithmetic**: How much memory each conversation holds, and how many fit on one card.
- **Session 3 · Goodput against an objective**: Requests per second that meet the whole latency objective, measured from a stream.
- **Session 4 · Curves, not single numbers**: A capacity is a point on a curve with an error bar, not a number from one run.

#### [day1#course-map] The course at a glance

*Inference Performance and Cost Engineering*

#### [day1#four-days-one-service] Four days on one service: predict, measure, fix, then design

*The course in one slide*

- **Day 1 · The cost model.** Predict speed and memory on paper, then measure them.
- **Day 2 · Inside the engine.** Repair three broken deployments, then price two new features.
- **Day 3 · Cheaper answers.** Fewer bits, guessed words, the choice of card, with quality scored each time.
- **Day 4 · Several cards.** Divide the work, route it, order the queue.

The capstone tunes the deployment you measure today.

#### [day1#course-assumes] Five ideas this course assumes

*Before we start*

- A token is a piece of text that the model reads or writes as one unit.
- A model's weights are the learned numbers it multiplies by. Its precision is the number of bits that store each one.
- An accelerator is the chip that runs the model, such as a GPU, with its own memory.
- An inference engine, such as vLLM, runs the model on many requests in steps. The requests in one step are the batch.
- The 90th percentile (p90) of a wait: nine requests in ten wait no longer. Likewise p50 and p99.

#### [day1#case-visitor-assistant] The visitor assistant is too slow at the evening peak and too costly

*The case study*

- **A national events authority** (fictional; the case organisation) answers visitors in Arabic and English with an assistant.
- Three organisers, its tenants, share it: an arts festival, a concert series, a heritage week.
- One leased L4 accelerator serves Qwen3-8B in 16 bits.
- 40,000 synthetic requests a day; 7,656 in the busiest hour; 55% Arabic; 18% ask about long event terms.

- **The complaint.** Visitors wait, answers crawl and the lease is expensive. The head of visitor digital services wants the objective met at a cost she can defend.

#### [day1#people-of-the-case] Five roles own a piece of the decision

*Who you work with*

| Role | Owns |
| --- | --- |
| Head of visitor digital services | the service objective and the budget |
| Platform engineer | the accelerator node and the engine settings |
| Evaluation lead | the Arabic and English evaluation sets and their pass marks |
| Data protection officer | what may be kept and shared between tenants |
| Finance analyst | the node lease and the hosted-API quote |

You are the inference engineer asked to fix it.

#### [day1#objective-of-the-service] The objective is per request, and it has three clocks

*What "fixed" means*

- **2.0 s** time to first token (TTFT), at most
- **150 ms** time per output token (TPOT), at most
- **1.0 s** longest pause between two tokens, the stall, at most
- **90%** of peak requests meet all three

> **Today's question.** How far is the deployment from that, and can we say so before we measure?

#### [day1#setup-check] A laptop processor or a Colab runtime is enough

*Before the first lab*

- Clone the repository, install `uv`, then run `uv sync` in `labs/`.
- Or open any lab in Colab from the course page.
- No model is downloaded, and no key is needed.

```bash
# file: labs/
uv sync
uv run prepare_data.py   # optional: same bytes
uv run jupyter lab
```

#### [day1#how-the-labs-run] The labs run a simulator of the engine; a notebook GPU can run the real one

*Two tiers*

- **Simulator (default).** A model of an inference engine, calibrated from the real model card and spec sheet. Its runs are marked synthetic.
- **Real engine (optional).** A small open-weight model on a free notebook GPU, under the same load generator. Nothing is downloaded to a laptop.

### Session 1: Prefill and decode are different problems

#### [day1#s1] Prefill and decode are different problems

*Session 1*

- Compute the operations and bytes of one token for a model card
- Place prefill and decode on the roofline of an accelerator
- Predict time to first token and time per output token from first principles

Course map: Day 1 of 4, session 1 of 4

#### [day1#two-phases] What happens between a question and the last word of its answer?

*One request, from start to end*

1. **1 · Prompt** 2,000 tokens arrive
2. **2 · Prefill** all 2,000 read in one pass
3. **3 · First token** the reply starts
4. **4 · Decode** one pass for every further token

> **Two phases, two clocks.** Prefill sets the time to first token; decode sets the time per output token.

#### [day1#two-operations-per-weight] What does the model do to produce one token?

*The bill of one token*

| Model | Operations per token | Bytes read per step (16-bit) | Operations per byte |
| --- | --- | --- | --- |
| Qwen3-8B (base) | 15.14 G | 16.40 GB | 0.92 |
| Qwen3-1.7B (smaller model) | 3.42 G | 3.40 GB | 1.01 |

Operations: a multiply and an add per weight, without the embedding, with the output head (hidden size × vocabulary).

Bytes: every weight, 2 bytes each.

#### [day1#roofline-for-serving] What sets how long a step takes?

*Two limits on every step*

- A step computes and reads at the same time: the slower sets its time. This model is the roofline.
- Arithmetic intensity = operations ÷ bytes moved.
- The ridge point is the intensity that keeps both busy. On the L4: 121 TFLOPS (trillion operations a second) at 45% over 300 GB/s at 80%, **227 operations per byte**.
- Below the ridge a step is memory-bound; above it, compute-bound.

> **What goes wrong.** The sheet prints 242 TFLOPS *with sparsity*; a dense model gets half.

#### [day1#prefill-is-compute-bound] 2,000 tokens in one pass: is the time arithmetic or reading?

*Reading a prompt*

| Item | Value |
| --- | --- |
| Compute time | 0.578 s |
| Weight reads | 0.068 s |

Compute-bound, eight times over: 2,000 tokens share one read of the weights. The prompt's length sets the time to first token.

#### [day1#decode-is-memory-bound] One answer alone on the card, one token per step. What does each step wait for?

*Writing an answer*

- **0.92** operations per byte for one answer Far below the ridge of 227: it waits for memory.
- **246** answers (sequences) decoded in one step to reach the ridge

> **Batching is free until the ridge.** Each extra sequence in a decode step reuses the same read of the weights.

#### [day1#predict-then-measure] How close does arithmetic on paper come to a run?

*The prediction, tested*

| One request alone | Predicted | Simulated run |
| --- | --- | --- |
| Time to first token, 2,000-token prompt | 0.578 s | 0.599 s |
| Time per output token | 68.3 ms | 73.6 ms |

Within 10%. The gap is a fixed overhead in each step, and reading the conversation so far.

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

#### [day1#keys-and-values] To write the next token, the model looks back at every earlier one

*Memory per conversation*

Recomputing them each time would be slow, so the engine keeps two vectors per token in every layer, a key and a value: the key-value cache.

```python
# file: one token of Qwen3-8B, 16-bit cache
kv_per_token = 2 * layers * kv_heads * head_dim * bytes
#            = 2 * 36     * 8        * 128      * 2
#            = 147,456 bytes = 144 KiB per token
```

A 2,000-token conversation holds 0.29 GB of cache while it is served.

#### [day1#grouped-query-attention] In grouped-query attention, several query heads share one key-value head

*Reading the model card*

- **32 query heads.** They ask what to look for, during the step.
- **8 key-value heads.** They hold what can be found, for every token.

Only the 8 key-value heads are stored, so the cache is a quarter of what 32 would need.

> **What goes wrong.** Sizing with `num_attention_heads` makes the cache four times too large.

#### [day1#memory-left-for-cache] A 24 GB card, 16.4 GB of weights. How much is left for conversations?

*Where the memory goes*

| Item | Value |
| --- | --- |
| Card | 24.0 GB |
| Engine may use (90%) | 21.6 GB |
| Weights, 16-bit | 16.4 GB |
| Reserve | 1.6 GB |
| Cache | 3.6 GB |

#### [day1#pages-not-slabs] The engine hands out the cache in blocks of 16 tokens

*The cache in pieces*

- A conversation takes blocks as it grows, not a slab for the longest possible answer.
- The assistant's engine reports **1,525 blocks = 24,400 tokens** at start.
- Requests that start with the same text can share blocks (Day 2).
- When no block is free, a running sequence is preempted: it loses its blocks and is recomputed later.

#### [day1#three-limits] Does the prediction hold at three context lengths?

*Prediction and engine*

| Tokens per conversation | Predicted to fit | Engine held at most | Preemptions |
| --- | --- | --- | --- |
| 2,000 | 12.2 | 14 | 24 |
| 4,000 | 6.1 | 7 | 25 |
| 8,000 | 3.0 | 3 | 0 |

All within 25%. The engine lets a conversation in at its prompt's length, then preempts as answers grow.

#### [day1#answers-grow-the-cache] The cache is full and an answer needs one more block. Who gives way?

*When the cache fills*

- Every 16 tokens, each growing answer asks for a new block.
- None free: the engine takes the blocks of the newest sequence and recomputes it later.
- The visitor sees a sudden stall, and the work is done twice.

> **Tomorrow** you meet a deployment that does this all evening.

#### [day1#eight-bit-weights-teaser] What if each weight took 8 bits instead of 16?

*A look ahead*

- **24,400** tokens of cache, 16-bit weights
- **80,016** tokens of cache, 8-bit weights

More than three times as many: half the weights is 8.2 GB, all of it for conversations. Whether quality holds is Day 3's question.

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

- **TTFT.** Any upload, then queue, then prefill.
- **TPOT.** Per token after the first: the reading pace.
- **Longest stall.** The largest single gap: the freeze that an average hides.
- **End to end.** The whole answer. Long answers rightly take longer.

#### [day1#goodput-defined] Goodput counts only the requests that met the whole objective

*The measure of this course*

```python
met = (df.ttft_s <= 2.0) & (df.tpot_s <= 0.150) & (df.stall_s <= 1.0)
goodput = met.sum() / (df.end.max() - df.start.min())
attainment = met.mean()
```

- Throughput: every finished request, per second.
- Goodput: those that met all three limits, per second.
- Attainment: the share that met them.

#### [day1#measure-from-the-stream] A client measures from the stream it receives

*On the client's side*

```python
# file: what arrives
data: {"choices": [{"index": 0, "text": "tok "}]}
data: {"choices": [{"index": 0, "text": "tok "}]}
data: [DONE]
```

```python
# file: what the client computes
ttft = (times[0] - t0) / scale
tpot = (times[-1] - times[0]) / (len(times) - 1) / scale
```

#### [day1#closed-loop-users] Concurrency is the number of visitors waiting for an answer at once

*Load*

- In a closed loop each test user sends the next request when the last answer ends.
- The load is a number of users, not a rate: easy to control and repeat.
- Kinder than reality: when the engine slows, the users slow too.

#### [day1#throughput-rose-goodput-fell] Twelve times the users: what happens to throughput, and to goodput?

*The baseline as deployed*

| Users | Throughput (req/s) | Goodput (req/s) | Attainment |
| --- | --- | --- | --- |
| 2 | 0.17 | 0.17 | 100% |
| 8 | 0.39 | 0.19 | 50% |
| 24 | 0.39 | 0.00 | 0% |

Throughput more than doubled while goodput fell to zero: an engine can be fully busy and serve nobody well.

#### [day1#where-the-time-went] At 24 users no request meets the objective. Where do the seconds go?

*Splitting the time*

| Users | Queue (s) | Prefill (s) | Decode (s) |
| --- | --- | --- | --- |
| 2 | 0.00 | 0.62 | 12.55 |
| 8 | 0.14 | 1.20 | 17.43 |
| 24 | **29.23** | 3.18 | 18.81 |

Mean seconds per request, from the simulator's own times.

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

#### [day1#one-run-is-an-anecdote] Three runs of one test at 8 users. How far apart are they?

*The same test, repeated*

- **1.96 s** mean p90 TTFT of three runs
- **± 0.68 s** standard deviation between them

Which requests happen to arrive together decides who waits. One run could have said 1.3 s or 2.6 s.

#### [day1#baseline-curve] You have goodput at 2, 8 and 24 users. What lies between?

*The baseline, 1 to 16 users*

Figure: Mean of three runs per point, error bars one standard deviation. Synthetic.

Goodput peaks near 6 users and collapses by 12. The peak is the knee: past it, more load means fewer visitors served well.

#### [day1#the-knee] Seven points, three runs each, raw rows kept

*The curve as a table*

| Users | Goodput | ± sd | Throughput | TTFT p90 (s) | TPOT p90 (ms) |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.079 | 0.003 | 0.080 | 1.41 | 75 |
| 2 | 0.120 | 0.010 | 0.146 | 1.39 | 84 |
| 4 | 0.149 | 0.020 | 0.255 | 1.42 | 99 |
| 6 | 0.161 | 0.021 | 0.345 | 1.42 | 110 |
| 8 | 0.116 | 0.032 | 0.399 | 1.96 | 122 |
| 12 | 0.020 | 0.012 | 0.441 | 11.42 | 128 |
| 16 | 0.006 | 0.009 | 0.443 | 20.81 | 132 |

The stall breaks first: at 2 users, 18% of requests already freeze for over a second.

#### [day1#benchmark-validity] A curve is evidence only if someone else can rerun it

*Can it be trusted?*

- The same trace or sample, with its seed.
- Warm-up dropped: the first 10% of each run here.
- Enough requests to fill the engine many times.
- Three or more repeats, and the spread reported.

- The raw per-request rows kept beside the plot.
- The configuration and the engine version recorded.
- The objectives written on the plot.
- How load was generated, such as a closed loop.

#### [day1#closed-loop-hides-the-queue] What would the same engine do with visitors who do not wait for each other?

*Two ways to send load*

- **Closed loop, 16 users.** 0.44 requests per second, p90 TTFT 21 s. The users waited for each other.
- **Two minutes of the peak.** In an open loop requests arrive at their own times, whatever the engine does: 2.31 per second here. 0.45 per second served; p90 TTFT 372 s and growing.

> **What goes wrong.** A closed loop never shows a queue that grows without bound.

#### [day1#capacity-claim] A capacity claim names the point, its spread and the objectives

*Writing it down*

> **Claim.** The baseline serves at most 0.16 ± 0.02 good requests per second (mean ± sd of 3 runs) at 6 concurrent users, under TTFT ≤ 2.0 s, TPOT ≤ 150 ms and no stall over 1.0 s; beyond it goodput falls while throughput keeps rising.

The evening peak brings 2.13 a second: thirteen times this.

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

- **Two phases.** Prefill waits on arithmetic, decode on memory.
- **The cache decides.** 3.6 GB of cache holds about 12 conversations of 2,000 tokens: that, not compute, limits the baseline.
- **Curves with spread.** Goodput over concurrency, three runs a point, raw rows kept: 0.16 at the knee.

#### [day1#tomorrow-inside-the-engine] Tomorrow: three broken deployments, and the settings that fix them

*Next*

- Keep your sizing sheet and your curve: Day 2 starts from them.
- Read vLLM's page on optimisation and tuning (in the sources).
- Think of a service where several customers share one model but each wants its own behaviour.
