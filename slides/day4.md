---
course: "Inference Performance and Cost Engineering"
code: "AE-401"
version: "2027.5.1"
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
- **2.5** good requests per second one replica, a full copy of the engine and model, sustains
- **3 + 1** L4 cards in 8 bits for next season's peak, with one spare

Today: a festival's closing night, several cards and the waiting queue.

#### [day4#review-checkpoint] Yesterday's trade, read again

*Review*

**Question:** A new 3-bit format frees 1.2 GB more than 4-bit and scores 0.845 in English. Nobody has scored it in Arabic yet. What do you tell the platform engineer?

- A. Ship it: English is above its floor, so Arabic will be too
- B. Ship it: the extra cache is worth any small loss
- C. Never use formats under 8 bits
- D. Score it in Arabic against the floor before any decision

#### [day4#agenda] Across replicas and cards

*Today*

- **Session 1 · Disaggregated prefill and decode**: When it pays to run the two phases on separate cards.
- **Session 2 · Routing across replicas**: Which replica should get a request, and what to watch.
- **Session 3 · Queueing, answer length and the tail**: What waiting does near full load, and who should wait.
- **Session 4 · One model on two cards**: One model split over two cards, or two copies of it.

### Session 1: Disaggregated prefill and decode

#### [day4#s1] Disaggregated prefill and decode

*Session 1*

- Predict the load on separate prefill and decode pools
- Compute the cost of moving the cache between them
- State when disaggregation pays for a traffic mix

Course map: Day 4 of 4, session 1 of 4

#### [day4#split-the-phases] Disaggregation runs prefill on one pool of cards and decode on another

*Two phases, two cards*

1. **Prefill pool** computes the prompt
2. **Transfer** the prompt's cache, over the link
3. **Decode pool** steps never carry a prompt

- Each pool can be sized and configured for its phase.
- The price: the transfer, and two pools to keep busy.

#### [day4#predict-pools] Two cards, one for each phase. How busy is each, and what does the move cost?

*Sizing two pools*

- **38%** of the time the prefill card is busy
- **34** answers decoding at once on the other card
- **12 ms** cache transfer for the mean prompt; 37 ms for 10,000 tokens

2.7 requests per second, half of them with documents.

#### [day4#predict-steps] Split the cards or keep both phases together?

*Prediction and run*

| Two cards | Predicted longest step | Stall p90 | TPOT p50 | Document TTFT p90 | Attainment |
| --- | --- | --- | --- | --- | --- |
| Together, chunked at 1,024 | 0.168 s | 0.18 s | 63 ms | 0.88 s | 96.5% |
| Split, one prefill and one decode | 0.074 s | 0.13 s | 74 ms | 1.14 s | 93.9% |

32 users, 50% documents, 8-bit weights and cache. Supplied runs of the course simulator.

The split shortens the stall, as predicted, but the objective allows 1.0 s: nothing is gained.

#### [day4#when-it-pays] A voice channel would allow a pause of only 0.15 s. Who meets it?

*Another channel*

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

#### [day4#block-hash-recall] A replica reuses a block only if every token before it matches

*What a copy remembers*

- Each block's hash includes the block before it, and the tenant's salt or adapter.
- The shared instructions come first in the prompt, then the conversation's history.
- Each replica holds only the blocks it computed itself.

#### [day4#where-it-lands] The visitor asks a second question. Which replica should answer?

*Three replicas, one conversation*

- Round robin takes the replicas in turn, so the next turn usually lands where its history is not cached.
- A prefix-aware router sends it where its history is.
- The risk: one replica collects a burst, unless the router also watches load.

#### [day4#closing-night] Which router serves the closing night best?

*The closing night*

| Router, 3 replicas | Hit rate | p90 TTFT | Attainment |
| --- | --- | --- | --- |
| Round robin | 77.3% | 1.55 s | 93.5% |
| By conversation, no limit | 80.8% | 3.77 s | 78.7% |
| By conversation, at most 24 requests | 77.9% | 0.78 s | 99.4% |

Hit rate: the share of prompt tokens found in the cache. The evening peak played four times faster, about 8 requests per second. Synthetic.

#### [day4#hot-spot] Give each tenant its own replica, with its rules always cached. Attainment?

*Another design*

| Item | Value |
| --- | --- |
| Replica 1, arts festival | 49% of requests |
| Replica 2, concert series | 33% |
| Replica 0, heritage week | 18% |

**52%.** The arts festival's replica is a hot spot: it drowns while another idles. The hit rate is the highest of all routers.

#### [day4#router-rule] Route by conversation, fall back to the least-loaded replica

*The rule in code*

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

#### [day4#littles-law] Little's law: requests inside = arrival rate × time inside

*Checking the instruments*

- L = λW holds for any stable system, whatever the order of service.
- The engine log gives L: running plus waiting, averaged over time.
- The client gives λ and W: arrivals per second, and end-to-end time.

> **They agree:** L = 21.2 from the engine log, λW = 20.4 from the client. One L4 in 8 bits, cap 32, the peak at 1.15 times its speed.

#### [day4#the-knee] Raise the arrival rate step by step. What does the wait do?

*One card, rising load*

Figure: Waiting before admission and time to first token at the 90th percentile against the arrival rate on one L4 with a cap of 32: both stay low until about 2.5 requests per second, then rise steeply past the 2 s objective.

From 1.15 to 1.3 times the peak, 13% more load multiplies the wait by ten.

Two minutes of the evening peak replayed at 0.8 to 1.3 times its speed. Synthetic.

#### [day4#why-the-knee] Why does a little more load cost so much waiting?

*The shape of a queue*

> **One server, approximately:** wait ≈ ρ / (1 − ρ) × (ca² + cs²) / 2 × mean service time

- ρ is the utilisation, the share of time the server is busy. ca and cs measure how much arrivals and service times vary.
- The first factor is 4 at ρ = 0.8, 9 at 0.9 and 19 at 0.95.
- Answers run from 19 to 520 tokens, so cs is large.
- A batching engine is many servers sharing one step: use the formula for the shape, not the number.

#### [day4#head-of-line] A long answer admitted first makes the short ones behind it wait

*First come, first served*

- This is head-of-line blocking: at the cap, a new request waits until a running one finishes.
- Shortest first admits the request with the shortest answer. It gives the lowest mean wait.
- The catch: nobody knows an answer's length in advance. It must be predicted.

In vLLM, `--scheduling-policy priority` orders the queue by a `priority` sent with each request, lower first.

#### [day4#shortest-first] Serve the shortest answer first. What happens to the waits?

*The same queue, reordered*

| Order of the queue | Attainment | TTFT p90 | TTFT p99 | Worst wait |
| --- | --- | --- | --- | --- |
| First come, first served | 84.0% | 2.23 s | 2.64 s | 2.73 s |
| Shortest first, exact lengths | 93.6% | 1.30 s | 5.63 s | 8.94 s |

The peak at 1.3 times its speed on one L4, cap 32. Synthetic.

#### [day4#who-pays] How much longer do the long answers wait?

*Fairness*

| Answer length | Mean wait, first come | Mean wait, shortest first |
| --- | --- | --- |
| Under 100 tokens | 0.80 s | 0.18 s |
| 100 to 299 tokens | 0.61 s | 0.48 s |
| 300 tokens and over | 0.83 s | 1.69 s |

Nearly half of the long answers go to questions about event terms, which are only 18% of all requests.

#### [day4#noisy-predictions] The predicted lengths are often wrong. How much of the gain is left?

*Predicted, not known*

| Predicted length | Attainment | TTFT p90 | TTFT p99 |
| --- | --- | --- | --- |
| Exact | 93.6% | 1.30 s | 5.63 s |
| Mostly within 1.6 times (error spread 0.5) | 92.0% | 1.46 s | 7.67 s |
| Mostly within 2.7 times (error spread 1.0) | 90.4% | 1.86 s | 7.64 s |

First come, first served: 84.0%.

#### [day4#aging] Aging moves a request to the front once it has waited too long

*Bounding the worst wait*

| Policy (error spread 0.5) | Attainment | TTFT p99 | Worst wait |
| --- | --- | --- | --- |
| Shortest first | 92.0% | 7.67 s | 8.61 s |
| Shortest first, aging at 4 s | 89.6% | 4.21 s | 4.36 s |

vLLM's priority is fixed at arrival, so the gateway must apply the aging.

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

- **Two replicas.** Each card holds the whole model and its own cache; a router chooses.
- **Tensor parallelism.** Each card holds half of every weight matrix and half of the cache; their partial results are added in every layer.

What fails together is a failure domain: one card each on the left, both cards on the right.

The two L4s talk over PCIe, the slots of the node's board. They have no NVLink, a faster link from card to card.

#### [day4#tp-cache] Two replicas hold 20,004 blocks. How many does the split engine hold?

*The cache of two cards*

- **20,004** blocks: two replicas of 10,002
- **26,957** blocks: one engine over two cards

A third more: the 8.2 GB of weights is stored once, not twice.

#### [day4#allreduce-bill] The cards must add their partial results in every layer. Is a step still shorter?

*What the split costs*

Each addition is an all-reduce, over the link: two per layer, 72 per step.

| Decode step | Sequences | All-reduce | Whole step | Tokens/s on two cards |
| --- | --- | --- | --- | --- |
| Two replicas | 32 each | 0 | 61.2 ms | 1,046 |
| Tensor parallel | 64 | 4.0 ms | 49.8 ms | 1,286 |

Each card reads half the weights for 64 sequences, instead of all of them for 32.

#### [day4#replay-busy] Two replicas reach 81.1% at three times the peak. And the split engine?

*Both designs under load*

| Two L4s, 8-bit | Attainment | TTFT p90 | TPOT p50 |
| --- | --- | --- | --- |
| Two replicas, round robin, cap 32 each | 81.1% | 2.72 s | 67 ms |
| Tensor parallel, cap 64 | 100% | 0.54 s | 51 ms |

90 s of the evening peak at three times its speed: 6.8 requests per second. Synthetic.

Shorter steps, shorter stays, fewer requests inside, so fewer wait at the cap.

#### [day4#link-sensitivity] The 30 µs per all-reduce is an assumption. What if the link is slower?

*The number nobody measured*

| All-reduce time | Attainment | TTFT p90 | TPOT p50 |
| --- | --- | --- | --- |
| 30 µs (simulator's assumption) | 100% | 0.54 s | 51 ms |
| 100 µs | 100% | 1.26 s | 59 ms |
| 300 µs | 49.7% | 5.63 s | 75 ms |

Two replicas: 81.1% at any link speed.

Measure the node's all-reduce time before choosing, for example with the NCCL tests.

#### [day4#pipeline-stages] In pipeline parallelism each card holds half of the layers

*A third way to split*

- **4.0 ms** on the link per step, tensor parallelism
- **0.056 ms** on the link per step, two pipeline stages: 524 kB for 64 sequences

A token still passes all 36 layers, one card after the other: no token comes sooner. The gain is a second batch in flight.

#### [day4#topology-decision] Two replicas or one split engine?

*The decision*

| Question | Two replicas | Tensor parallel |
| --- | --- | --- |
| Cache and time per token? | Less cache, slower tokens | More cache, faster tokens |
| Does it depend on the link? | No | Yes: measure the all-reduce |
| What is left if one card fails? | Half the capacity remains | Both stop |
| What does the router do? | Chooses between two | One target |

**Split the model only when you have measured the link and accepted one failure domain.**

#### [day4#capstone-plan] The capstone starts from the deployment of Day 1

*The capstone*

- **You get.** The baseline configuration, the trace, the evaluation outcomes, the prices, the simulator and the stand-in endpoint.
- **You submit.** A public repository: raw benchmark files, engine logs, quality by language, a design document and the commit history.

Its price is a cost per successful request: the bill divided by the requests that succeeded.

Defence: 12 minutes of talk and 8 of questions, before a panel playing the head of visitor digital services, the data protection officer and the finance analyst.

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

#### [day4#next-capstone] Capstone: tune the Day 1 deployment and defend it

*Next*

- Start from `labs/capstone/`, your serving table and your card plan.
- Commit as you go: the history is part of the evidence.
- Bring the one decision you want the head of visitor digital services to take.
