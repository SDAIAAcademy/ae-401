---
course: "Inference Performance and Cost Engineering"
code: "AE-401"
version: "2027.3.0"
deck: "day4"
day: 4
language: "en"
view: "trainee"
source: "https://sdaiaacademy.github.io/ae-401/slides/day4.html"
---

# Inference Performance and Cost Engineering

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
