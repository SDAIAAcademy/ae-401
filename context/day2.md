---
course: "Inference Performance and Cost Engineering"
code: "AE-401"
version: "2027.5.0"
deck: "day2"
day: 2
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ae-401/slides/day2.html"
---

# Inference Performance and Cost Engineering

## Day 2: Scheduling, adapters and constrained decoding in the engine

Three seeded faults, then what tenant adapters and JSON grammars cost each step

#### [day2#title] Scheduling, adapters and constrained decoding in the engine

*SDAIA Academy · Inference Performance and Cost Engineering*

Day 2: Three seeded faults, then what tenant adapters and JSON grammars cost each step

AI Engineering Track · 4 teaching days + capstone day · 4 sessions · 4 labs · AE-401

#### [day2#yesterday-in-one-slide] The baseline, in three numbers

*Where Day 1 left us*

- **0.16** good requests per second at the knee, 6 users; the peak brings 2.13
- **~12** conversations of 2,000 tokens the cache holds
- **18%** of requests freeze over 1 s already at 2 users

Today: the scheduler and the cache, one setting at a time, each change judged by a rerun.

#### [day2#review-checkpoint] Yesterday's claim, read again

*Review*

**Question:** The finance analyst reads the Day 1 curve and says: "throughput keeps rising to 16 users, so the engine has headroom; let us admit more visitors." What is wrong with the argument?

- A. The curve has too few runs to say anything
- B. A closed loop cannot measure throughput
- C. Throughput counts requests finished, met or not; past 6 users goodput falls
- D. Throughput only counts at the evening peak

#### [day2#three-faults] The platform engineer hands over three deployments, each broken in one setting

*The day's case*

| Deployment | What the visitors see |
| --- | --- |
| Fault 1 | Long waits before the first word, even at 6 visitors |
| Fault 2 | Long waits, and answers that stop and start again |
| Fault 3 | Answers that freeze mid-sentence on document evenings |

A diagnosis has four parts: the symptom, the metric that names the cause, the change, and a rerun that meets the objective.

#### [day2#agenda] Scheduling, adapters and constrained decoding in the engine

*Today*

- **Session 1 · Continuous batching and admission**: How the scheduler admits sequences, and how queueing and preemption look in the metrics.
- **Session 2 · Long prompts slow short ones**: What a long prompt does to the other answers in the batch, and how to limit it.
- **Session 3 · Many adapters on one base model**: What it costs the engine to serve each tenant's own adapter from one base model.
- **Session 4 · Structured output in the decoder**: What it costs the engine to make every booking action valid JSON.

### Session 1: Continuous batching and admission

#### [day2#s1] Continuous batching and admission

*Session 1*

- Explain iteration-level scheduling and the sequence cap
- Tell queueing from preemption by their metrics
- Choose a concurrency cap from a tail-latency and throughput plot

Course map: Day 2 of 4, session 1 of 4

#### [day2#iteration-level-scheduling] A short answer shares a batch with a long one. When can it leave?

*Who is in the batch?*

1. **Step** one forward pass
2. **Finished?** leave the batch at once
3. **Room?** waiting requests join
4. **Next step** a new batch

- The engine rebuilds the batch at every step, not every request: continuous batching.
- Two settings decide who joins: the sequence cap (`max_num_seqs`) and the token budget per step (`max_num_batched_tokens`).
- A third limit is not a setting: free cache blocks.

#### [day2#engine-gauges] Four gauges tell you what the scheduler is doing

*Reading an engine*

| Gauge | vLLM metric | Reads as |
| --- | --- | --- |
| Running | `vllm:num_requests_running` | Sequences in the batch now |
| Waiting | `vllm:num_requests_waiting` | Requests not yet admitted |
| Cache usage | `vllm:kv_cache_usage_perc` | Share of blocks in use |
| Preemptions | `vllm:num_preemptions_total` | Sequences evicted and recomputed so far |

#### [day2#queueing-signature] Six visitors, and long waits. What limits this engine?

*Fault 1, three gauges*

- **1.95** running, mean (cap 2)
- **3.92** waiting, mean
- **20%** cache in use

> **Queueing.** The engine refuses work it has room for: the cap is the limit, not the card.

#### [day2#cap-sweep] Raise the cap from 2 to 12. How far does the wait fall?

*Fault 1, five runs*

| Cap | Throughput (req/s) | p90 TTFT (s) | Attainment |
| --- | --- | --- | --- |
| 2 | 0.15 | 36.4 | 0% |
| 4 | 0.27 | 12.0 | 0% |
| 6 | 0.36 | 1.5 | 97% |
| 8 | 0.36 | 1.5 | 97% |
| 12 | 0.36 | 1.5 | 97% |

A closed loop of six users never fills a larger cap.

#### [day2#preemption-signature] Long waits again, and answers that stop. What limits this engine?

*Fault 2, three gauges*

- **712** cache blocks, with 82% of the card's memory
- **89.5%** cache in use, mean
- **11.2** preemptions per 100 requests

The engine admits everyone, fills the cache and throws work away.

#### [day2#two-faults-opposite-fixes] Which way do you move the cap?

*One symptom, two causes*

- **Queueing.** Running at the cap, a queue, cache with room. **Raise the cap.**
- **Preemption.** Cache nearly full, preemptions rising. **Lower the cap, or give the cache more memory.**

> **The rerun of Fault 2.** Cap 8 and 90% of the memory: 97% of requests meet the objective at 6 users.

#### [day2#admission-by-tokens] The engine admits a request as soon as its prompt fits

*Letting a request in*

- It checks for the prompt's blocks, plus a small reserve.
- It does not reserve the answer's growth, so the cache can run out mid-answer.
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

*One long prompt, many answers*

- Prefill and decode share each step. A 5,000-token prefill makes one step last over a second.
- Every running answer waits for that step: a stall. This is prefill interference.
- Averaged over 150 tokens, a one-second stall barely moves TPOT. The visitor sees the whole second.

#### [day2#chunked-prefill] Decode first, then fill the step's token budget with pieces of prompts

*Sharing the step fairly*

1. **Decodes** one token per running answer
2. **Budget left?** max_num_batched_tokens
3. **Prompt chunk** the next piece that fits

This is chunked prefill. Every step stays short, so no answer stalls.

The price: a long prompt needs several steps to its first token.

#### [day2#interference-measured] TPOT is inside its limit. How many requests meet the objective?

*Fault 3: chunked prefill off*

- **113 ms** p90 chat TPOT, limit 150 ms
- **24%** attainment, 5 users, 35% documents
- **2.2 s** p90 of the chat answers' longest stall

TPOT alone says nothing is wrong. The stall names the fault.

#### [day2#budget-trade-off] Which token budget would you run?

*Choosing the budget*

| Token budget | Chat stall p90 (s) | Document TTFT p90 (s) | Attainment |
| --- | --- | --- | --- |
| Off, 8,192 | 2.21 | 2.24 | 24% |
| 512 | 0.18 | 2.50 | 91% |
| 1,024 | 0.36 | 2.29 | 94% |
| 2,048 | 0.68 | 2.18 | 95% |

1,024: it meets the objective with a wide margin on the stall.

#### [day2#third-diagnosis] A diagnosis is a symptom, a metric, a change and a rerun

*Writing it down*

> **Fault 3.** Chat answers froze mid-sentence. Their stall p90 was 2.2 s while documents were prefilled whole. With chunked prefill and a budget of 1,024 tokens it is 0.36 s, and 94% of requests meet the objective.

The same four parts for Faults 1 and 2 make your three diagnoses.

#### [day2#chat-first] What if chat always went first?

*Priority*

- vLLM can order the waiting queue: `--scheduling-policy priority`, with a priority per request.
- Chat TTFT falls and document TTFT rises. The wait moves; the work is the same.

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

#### [day2#three-organisers-one-card] Three organisers each want their own model behaviour

*The request of the morning*

| Design | What runs | Cards |
| --- | --- | --- |
| Rules in the prompt (today) | One model; 448 to 576 tokens of tenant rules per prompt | 1 |
| Three models | A full copy per tenant, 16 GB each | 3 |
| One model, three small additions | The tenant's own extra weights, chosen per request | 1 |

#### [day2#lora-in-one-slide] A low-rank adapter adds two thin matrices beside a frozen one

*Small additions to a large model*

- A projection din → dout gains A (din × r) and B (r × dout); the output adds x·A·B. The width r is the rank.
- The base weights never change and are read once per step for every tenant.

> **In Qwen3-8B:** seven projections per layer give r × 75,776 parameters; 36 layers give r × 2,727,936.

#### [day2#slots-before-cache] Room for adapters is reserved before the cache is sized

*Memory for adapters*

An adapter slot holds one loaded adapter; every slot is sized for the largest rank allowed.

| Slots × rank | Adapter memory | Cache blocks | Blocks lost |
| --- | --- | --- | --- |
| None | 0 | 1,525 | 0 |
| 1 × 64 | 349 MB | 1,377 | 148 |
| 3 × 16 | 262 MB | 1,414 | 111 |
| 3 × 64 | 1,048 MB | 1,081 | 444 |

16-bit adapters; a block of 16 tokens is 2.36 MB.

#### [day2#lora-engine-settings] Two settings decide the cost: adapters per batch and the size of a slot

*The engine's settings*

```bash
vllm serve Qwen/Qwen3-8B --enable-lora \
  --lora-modules arts_festival=./adapters/arts_festival \
    concerts=./adapters/concerts heritage_week=./adapters/heritage_week \
  --max-loras 3 --max-lora-rank 16 --max-cpu-loras 3
```

- `--max-loras`: distinct adapters in one batch (default 1).
- `--max-lora-rank`: the size of every slot; a larger adapter cannot be loaded.
- A request names its adapter as the model: `"model": "concerts"`.

#### [day2#one-slot-serialises] The default allows one adapter per batch. What do visitors see?

*Three tenants, one slot*

- **79 ms** time per output token, p50
- **59.5 s** time to first token, p90
- **33%** of requests meet the objective, 8 users

The engine serves one tenant at a time: a request waits until the running tenant's requests finish.

#### [day2#largest-rank-sets-slots] Give each tenant a slot. Does the objective hold again?

*A slot for every tenant*

| Setting | Attainment | Heritage week | TTFT p90 | Cache blocks |
| --- | --- | --- | --- | --- |
| No adapters | 98.9% | 100% | 1.12 s | 1,525 |
| 1 slot, rank 64 | 33.3% | 12.5% | 59.5 s | 1,377 |
| 3 slots, rank 64 | 91.5% | 83.3% | 1.44 s | 1,081 |
| 3 slots, rank 16 | 98.9% | 100% | 1.10 s | 1,414 |

Only the heritage week's adapter has rank 64; the other two have 16.

Retrained at rank 16, it passed its organiser's evaluation.

#### [day2#adapter-step-cost] Each distinct adapter in a step adds a small product per projection

*What a mixed batch costs*

- The base multiply runs once per batch; each request adds its own x·A·B.
- Research systems keep this cheap: Punica runs mixed adapters in one kernel, about 2 ms more per token; S-LoRA pages adapters in from host memory.
- In the simulator: 0.8 ms per step with any adapter, 0.6 ms per distinct one, plus the adapter's bytes.

#### [day2#adapter-in-hash] Two tenants' prompts start with the same words. Do they share cache blocks?

*Isolation between tenants*

> **Recap.** A prefix cache reuses the blocks of prompts that start alike, found by a hash of their tokens. A cache salt, added to the hash, keeps reuse inside one tenant.

- **8,880** blocks reused across tenants, no adapters, no salt
- **0** across tenants, adapters, no salt

The adapter's identity is part of every block's hash, as a salt is. The isolation test passes on every request.

#### [day2#shorter-not-cheaper] The adapters remove 500 prompt tokens. How much prefill do they save?

*The rules leave the prompt*

| Setting | Prompt tokens | Computed after reuse |
| --- | --- | --- |
| Rules in the prompt | 2,032 | 834 |
| Rules in the adapters | 1,530 | 839 |

None: the prefix cache already reused the rules. Adapters buy behaviour per tenant on one card, not prefill time.

#### [day2#adapters-or-merged] One card with adapters, or three merged models?

*The decision*

Merged: the adapter is added into its own full copy of the model. An L4 costs 4.10 SAR per hour with its share of the node (fictional).

- **One base, three adapters.** 4.10 SAR per hour Revisit for a fourth tenant or a larger rank.
- **Three merged models.** 12.30 SAR per hour No adapter cost per step; a failure stops one tenant only.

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

- The booking system reads the object as it is: if it does not parse, the visitor must ask again.
- With the format asked for in the prompt only, **8.2%** of actions failed to parse or were cut.

#### [day2#grammar-to-mask] A grammar, the rules of valid text, becomes a mask: which of 151,936 tokens may come next

*From a schema to the next token*

1. **Schema** the fields of the action
2. **Compile** into a grammar
3. **Mask** the valid next tokens
4. **Sample** only among those

This is constrained decoding: the model cannot write an invalid token.

Two costs on the processor: a compile before the first token, and a mask at every step.

#### [day2#structured-request] The schema travels with the request; the engine picks the grammar backend

*The request*

```python
client.chat.completions.create(
    model="Qwen/Qwen3-8B", messages=messages, max_tokens=96,
    extra_body={"structured_outputs": {"json": BOOKING_ACTION_SCHEMA}})
```

- vLLM accepts a choice list, a regular expression, a JSON schema or a grammar.
- The backend, such as XGrammar or guidance, compiles it and builds the masks.

#### [day2#serial-mask] The step waits for the mask. What does each token now cost?

*Where the mask runs*

| Setting | TPOT p50 | Attainment | Actions valid |
| --- | --- | --- | --- |
| Format in the prompt only | 98 ms | 93.5% | 91.8% |
| Grammar, mask built after each step | 131 ms | 82.9% | 98.5% |

A mask takes 12 ms of processor time; about 2.7 sequences in a step need one.

The mask is on the critical path: every request in the batch waits for it.

#### [day2#overlap-or-precompute] Can the engine keep the mask and lose the wait?

*Off the critical path*

| Mask | TPOT p50 | Attainment |
| --- | --- | --- |
| Built after the step | 131 ms | 82.9% |
| Built during the step (overlap) | 98 ms | 93.5% |
| Worked out ahead of time, read during the step | 98 ms | 93.5% |

> **The limit.** A 95 ms step hides at most 7 masks of 12 ms. Tomorrow the cap rises to 32, and only the precomputed mask stays hidden.

#### [day2#compile-queue] The schema lists each visitor's own booking numbers. What does that cost?

*The other cost*

- **150** grammars compiled, against 3 with one schema per tenant
- **5.0 s** time to first token of actions, p90
- **57.9%** attainment, from 93.5%

No two schemas match, so no compiled grammar is reused and actions queue for the compiler.

#### [day2#format-tokens] The same action, compact or indented: does the engine care?

*The output style*

| Output style | Tokens per action | Actions valid |
| --- | --- | --- |
| Compact | 47 | 98.5% |
| Indented | 62 | 37.8% |

Answer cap: 64 tokens.

A grammar decides which tokens come next, not how many the request allows.

#### [day2#good-actions] Count good actions: parsed, complete and on time

*The measure for actions*

| Setting | Attainment | Good actions |
| --- | --- | --- |
| Format in the prompt only | 93.5% | 88.1% |
| Grammar, mask after the step | 82.9% | 78.4% |
| Schema per request | 57.9% | 37.0% |
| Precomputed mask, schema per tenant, compact | 93.5% | 94.0% |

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
- **Short steps.** Chunked prefill at 1,024 tokens: from 24% to 94% of requests meeting the objective.
- **Slots and masks.** Three rank-16 slots serve three tenants on one card; a precomputed mask and a cached schema make valid JSON almost free.

#### [day2#tomorrow-precision-and-models] Tomorrow: fewer bits per number, guessed tokens, and the choice of card

*Next*

- Keep the three diagnoses and the isolation test: the capstone report starts from them.
- Read the abstract of AWQ or LLM.int8() (in the sources).
- Compare the L40S and the L4 in `data/accelerators.json`: memory, bandwidth, operations per second.
