---
course: "Inference Performance and Cost Engineering"
code: "AE-401"
version: "2027.3.0"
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
