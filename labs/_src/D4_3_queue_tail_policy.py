# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas>=2.2", "matplotlib>=3.9"]
# ///
# %% [markdown]
# # Lab 4.3 · Queueing, answer length and the tail
#
# Day 4 · Session 3 (Queueing, answer length and the tail) · 25 min.
#
# One card with the Day 3 configuration holds today's peak. You check the engine's log against Little's law, find
# where waiting time leaves the objective as load grows, then change the order of the waiting queue: shortest
# predicted answer first, with real (noisy) predictions, and with an aging rule so that no long answer waits forever.
#
# **AI tutor allowed**: it may explain queueing formulas; it does not choose the policy.
#
# **Starts from** `data/deployments/tuned_day2.json` with 8-bit weights and cache and a cap of 32 (the end of Day 3),
# and the evening peak replayed faster or slower.
#
# **Tasks**
# - [ ] 1 · Little's law on the engine log (5 min)
# - [ ] 2 · Load and the knee (6 min)
# - [ ] 3 · Shortest predicted answer first (5 min)
# - [ ] 4 · Predictions are noisy (4 min)
# - [ ] 5 · Aging, and the policy you would ship (5 min)
# - [ ] ✱ Stretch · Aging at 2 s and at 8 s

# %%
import os, sys, subprocess
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    REPO_URL = "https://github.com/SDAIAAcademy/ae-401.git"
    if not Path("/content/ae-401").exists():
        subprocess.run(["git", "clone", "-q", REPO_URL, "/content/ae-401"], check=True)
    os.chdir("/content/ae-401/labs")
else:
    while not Path("_tools").exists() and Path.cwd() != Path.cwd().parent:
        os.chdir("..")  # solutions/ notebooks run from labs/
sys.path.insert(0, os.getcwd())

import pandas as pd
import servelab as S

cfg = S.Config.load("tuned_day2").but(weight_dtype="fp8", kv_cache_dtype="fp8", max_num_seqs=32)
SECONDS = 120


def replay(c, speed):
    run = S.run_open(c, S.peak_slice(SECONDS, speed=speed), seed=1)
    s, t = run.summary(), pd.DataFrame(run.table())
    return run, t, {"attainment": s["attainment"], "ttft_p50": s["ttft_p50"], "ttft_p90": s["ttft_p90"],
                    "ttft_p99": s["ttft_p99"], "queue_p90": round(float(t.queue_s.quantile(.9)), 2),
                    "queue_max": round(float(t.queue_s.max()), 2),
                    "long_queue_p90": round(float(t[t.out_tokens >= 300].queue_s.quantile(.9)), 2)}

# %% [markdown]
# ## 1 · Little's law on the engine log (5 min)
#
# In any stable system, the average number of requests inside (L) equals the arrival rate (λ) times the average time
# each spends inside (W): L = λW (Little, 1961). The engine log samples running and waiting requests at every step;
# the client table gives each request's end-to-end time. If the two disagree, one of them is wrong: a load generator
# that cannot keep up, lost requests, or a log that misses a queue in front of the engine.
#
# ✏️ **Exercise** · Write `littles_check(run, t)`: L as the **time-weighted** mean of running plus waiting over the
# measured window, and λW from the table. Return both.

# %%
def littles_check(run, t):
    # BEGIN SOLUTION
    log = pd.DataFrame(run.engine_log())
    log = log[(log.t >= run.t0) & (log.t <= run.t1)]
    dt = log.t.diff().shift(-1).fillna(0)
    L = float(((log.running + log.waiting) * dt).sum() / dt.sum())
    lam = len(t) / (run.t1 - run.t0)
    return L, lam * float(t.e2e_s.mean())
    # END SOLUTION


run1, t1, at115 = replay(cfg, 1.15)
try:
    L, lamW = littles_check(run1, t1)
except NotImplementedError:
    L, lamW = S.reference("d4_3")["littles"]
print(f"L from the engine log {L:.2f}; lambda x W from the client table {lamW:.2f}")
S.check(abs(L - lamW) / lamW < 0.10, "the log and the client agree within 10%")

# %% [markdown]
# 🔍 **Look at** L against the cap of 32: when L nears the cap, new requests start to wait for a free sequence slot.
#
# ## 2 · Load and the knee (6 min)
#
# Replay the same two minutes of the peak at 0.8, 1.0, 1.15 and 1.3 times their speed.

# %%
rows, tabs = {1.15: at115}, {1.15: t1}
for sp in (0.8, 1.0, 1.3):
    _, tabs[sp], rows[sp] = replay(cfg, sp)
rows = dict(sorted(rows.items()))
load = pd.DataFrame(rows).T
load.index.name = "speed"
print(load.to_string())
S.save_rows([{"speed": i, **r} for i, r in load.iterrows()], "D4_3", "load_sweep")
ax = load[["queue_p90", "ttft_p90"]].plot(marker="o")
ax.axhline(S.objectives()["ttft_s"], ls="--", c="grey")
ax.set_xlabel("replay speed"); ax.set_ylabel("seconds")

# %% [markdown]
# ✏️ **Exercise** · From 1.15 to 1.3 the load rises by 13%. By what factor does the 90th percentile of waiting rise?
# Write it in `GROWTH`.

# %%
try:
    # BEGIN SOLUTION
    GROWTH = load.loc[1.3, "queue_p90"] / load.loc[1.15, "queue_p90"]
    # END SOLUTION
except NotImplementedError:
    GROWTH = load.loc[1.3, "queue_p90"] / load.loc[1.15, "queue_p90"]
print(f"13% more load, {GROWTH:.1f} times the waiting")
S.check(GROWTH > 5, "near the knee, waiting grows far faster than load")

# %% [markdown]
# 🔍 **Look at** the shape: waiting stays near zero, then rises steeply. Kingman's approximation for one server says
# waiting grows with ρ / (1 − ρ) and with the variability of service times; answers from 19 to 520 tokens make that
# variability large.
#
# ## 3 · Shortest predicted answer first (5 min)
#
# First come, first served lets a 500-token answer hold a slot while short ones wait behind it. vLLM can order the
# waiting queue by a priority given with each request (`--scheduling-policy priority`, lower value first); a gateway
# sets it from a predicted answer length (Fu et al., 2024 rank requests by predicted length).
# Start with a perfect prediction.

# %%
run3, t3, oracle = replay(cfg.but(scheduling_policy="short_first"), 1.3)
comp = pd.DataFrame({"first come, first served": load.loc[1.3], "shortest first, exact": oracle}).T
print(comp.to_string())
S.check(oracle["attainment"] > load.loc[1.3, "attainment"] + 0.05, "short answers stop waiting behind long ones")
S.check(oracle["long_queue_p90"] > load.loc[1.3, "long_queue_p90"], "long answers now wait longer")

# %% [markdown]
# ✏️ **Exercise** · From `t3` and the FCFS table at 1.3, compute the mean waiting by answer length: under 100 tokens,
# 100 to 299, 300 and over. Who pays for the better attainment?

# %%
t_fcfs = tabs[1.3]
try:
    # BEGIN SOLUTION
    bins = [0, 100, 300, 10_000]
    labels = ["under 100", "100 to 299", "300 and over"]
    by_len = pd.DataFrame({
        "fcfs": t_fcfs.groupby(pd.cut(t_fcfs.out_tokens, bins, right=False, labels=labels), observed=True).queue_s.mean(),
        "shortest first": t3.groupby(pd.cut(t3.out_tokens, bins, right=False, labels=labels), observed=True).queue_s.mean()})
    # END SOLUTION
except NotImplementedError:
    by_len = pd.DataFrame(S.reference("d4_3")["by_len"])
print(by_len.round(2).to_string())

# %% [markdown]
# ## 4 · Predictions are noisy (4 min)
#
# A real predictor errs. `length_error` is the spread of its error on a log scale: 0.5 means a typical answer is
# predicted within a factor of about 1.6.

# %%
for err in (0.5, 1.0):
    comp.loc[f"shortest first, error {err}"] = replay(cfg.but(scheduling_policy="short_first", length_error=err), 1.3)[2]
print(comp.to_string())
S.check(comp.loc["shortest first, error 1.0", "attainment"] < oracle["attainment"], "worse predictions keep less of the gain")

# %% [markdown]
# ## 5 · Aging, and the policy you would ship (5 min)
#
# With shortest-first, a long answer can wait as long as short ones keep arriving: starvation. An **aging** rule
# sends any request that has waited more than `aging_s` seconds to the front. This rule is the simulator's: vLLM's
# priority policy orders by the value given at arrival, so aging needs a change in the scheduler or a gateway queue
# that releases requests in order.

# %%
comp.loc["shortest first, error 0.5, aging 4 s"] = replay(
    cfg.but(scheduling_policy="short_first", length_error=0.5, aging_s=4), 1.3)[2]
print(comp.to_string())
S.save_rows([{"policy": i, **r} for i, r in comp.iterrows()], "D4_3", "policies")
S.check(comp.loc["shortest first, error 0.5, aging 4 s", "queue_max"] < comp.loc["shortest first, error 0.5", "queue_max"],
        "aging caps the worst wait")

# %% [markdown]
# ✏️ **Exercise** · Fill `POLICY` with what you would ship for the closing night and the condition under which you
# would go back to first come, first served.

# %%
try:
    # BEGIN SOLUTION
    POLICY = {"order": "shortest predicted answer first", "aging_s": 4,
              "why": "keeps attainment near 0.9 at 30% over today's peak while no request waits more than about 4.5 s",
              "back_to_fcfs_when": "load stays well below the knee, where the queue is empty and order does not matter, "
                                   "or when the predictor's error grows beyond what the gain survives"}
    # END SOLUTION
except NotImplementedError:
    POLICY = S.reference("d4_3")["policy"]
print(POLICY)
S.check(POLICY["aging_s"] > 0, "the shipped policy has an aging rule")

# %% [markdown]
# ✱ **Stretch** · Rerun task 5 with `aging_s` of 2 and of 8. Plot attainment against the worst wait.

# %%
for a in (2, 8):
    print(a, replay(cfg.but(scheduling_policy="short_first", length_error=0.5, aging_s=a), 1.3)[2])

# %% [markdown]
# ## Check yourself
#
# 1. The engine log gives L = 21 and the client table gives λW = 30. What do you suspect?
#    <details><summary>Answer</summary>Requests spend time somewhere the engine does not see: a gateway or client queue, or the load generator itself is late. Little's law holds for whatever system you draw; the two must agree for the same boundary.</details>
# 2. Why did a 13% rise in load multiply waiting by ten?
#    <details><summary>Answer</summary>Near saturation waiting grows like ρ / (1 − ρ), and widely varying answer lengths make it grow faster.</details>
# 3. Why ship shortest-first with aging instead of exact shortest-first?
#    <details><summary>Answer</summary>Predictions are noisy, and without aging the longest answers can wait without limit; aging trades a little attainment for a bounded worst case.</details>
#
# **Carry forward** · In the capstone, report the 99th percentile and the worst wait next to attainment whenever you
# change the order of the queue.
