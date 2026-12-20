# Capstone: what a strong submission finds (for trainers)

The capstone is open: several answers are defensible. These are the results of the course's reference path,
run with the simulator and the recorded outcomes, so a trainer can tell a sound result from an error. All
numbers are synthetic.

## The three diagnoses in the provided deployment

| Symptom | Evidence | Fix | Rerun |
|---|---|---|---|
| Answers freeze mid-sentence | Stall p90 over 2 s with chunked prefill off | Chunked prefill, budget 1,024 | Stall p90 about 0.36 s (Lab 2.2) |
| First tokens late from 8 users | Cache full, preemptions; 1,525 blocks in 16 bits | 8-bit weights, then an 8-bit cache | 5,001 then 10,002 blocks (Labs 3.1, 3.2) |
| No reuse at all | Hit rate 0: the header comes first | Stable parts first (AE-312's layout), salt per tenant or adapters | Hit rate about 55%, TTFT p50 432 to 90 ms (simulator, layout `stable_first`) |

The cap of 48 is not a fault once the cache is large enough; with 16-bit weights it causes preemption at high
load. A submission that lowers the cap without fixing memory gets a smaller tail and a smaller goodput.

## The reference path

| Step | Goodput or attainment | Quality |
|---|---|---|
| Provided deployment | About 0.16 good requests per second at its knee | Arabic 0.763, English 0.843 |
| Day 2 settings (cap 8, chunked 1,024, layout, salt) | About 0.49 at 8 users | Unchanged |
| 8-bit weights | 82% of the first five minutes of the peak | 0.757, 0.837 |
| 8-bit weights and cache | 100% of the same; about 2.5 good requests per second per card | 0.740, 0.833; long Arabic −4.85 points (paired interval −9.7 to −1.0) |
| Three rank-16 adapters, three slots (if the tenants' adapters are served) | 98.9% at 8 users against 33% with one slot (Lab 2.3) | The organisers' own evaluations |
| JSON actions: precomputed mask in overlap, schema per tenant, compact | 94% good actions on a rescheduled evening, against 37% with a schema per request (Lab 2.4) | Unchanged |

Errors to look for: 4-bit weights served (fails the Arabic floor); speculation on at the peak (attainment falls);
one adapter slot for three tenants; a JSON schema built per request; tensor parallelism chosen without a measured
all-reduce time; shortest-first ordering without aging; the floors judged on an average of both languages; a
single run per point.

## Topology and cost

- No disaggregation under the chat objective: two cards together serve 96.5% against 93.9% split; split pays only
  with a stall limit near 150 ms (Lab 4.1).
- Router by conversation with a load limit: 99.4% on the closing night against 93.5% for round robin; by tenant,
  52% (Lab 4.2).
- Card: one L4 in 8 bits is predicted at 3.31 chat requests per second; the objective holds at 3.0 (91% of
  it) and fails at 5.6 (170%). Next season (6.4 per second), planned at 80% of the prediction: three L4s plus a
  spare, 16.40 SAR per hour, against 19.00 for two L40S; without a spare one L40S (9.50) is cheapest (Lab 3.4).
- Second card: tensor parallelism over two L4s meets three times the peak (100% against 81% for two replicas) at the
  simulator's 30 µs all-reduce, and falls to 50% at 300 µs; a strong submission states the link time it assumes and
  the failure domain (Lab 4.4).
- Queue order at 1.3 times the peak: first come, first served 84%; shortest predicted answer first with an error
  spread of 0.5 and aging at 4 s, 89.6% with the worst wait bounded at 4.4 s (Lab 4.3).
- Cost per successful request on a usual day: one L4 all day is 98.40 SAR for 40,000 requests, 2.46 SAR per 1,000
  if all succeed, against 1.05 for the hosted quote (mean 2,004 input and 157 output tokens). AE-312's method adds
  hourly leasing and the break-even.

A strong defence says plainly that at the authority's volume the hosted quote is cheaper per request, and names what the
quote does not price (where the data is processed, dependence on a provider) as the Director's decision.

## Questions for the panel

- Head of visitor digital services: "Which single number would you put on my dashboard, and what value would make you act?"
- Data protection officer: "Show me the test that proves no tenant reuses another's cache, and when it runs."
- Finance analyst: "The L40S is cheaper per request in your table. Why do you lease L4s?"
- Evaluation lead: "What does the 8-bit cache cost an Arabic visitor who pastes the event terms?"
