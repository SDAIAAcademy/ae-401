# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas>=2.2", "matplotlib>=3.9"]
# ///
# %% [markdown]
# # Lab 3.4 · Choose the accelerator for the workload
#
# Day 3 · Session 4 (Choosing the accelerator for the workload) · 25 min.
#
# Next season a national events authority (the case organisation) expects three times today's evening peak, and it can lease three kinds of card: the T4
# it already has in a back office, more L4s, or the L40S. You check which formats fit on each card, compute each
# card's capacity at the objective from the step model of Day 1, price it, confirm the prediction with the
# simulator, and choose the cards and their count.
#
# **AI tutor allowed**: it may explain the specification sheets; it does not choose the card.
#
# **Starts from** `data/accelerators.json` (the three sheets), `data/prices.json` (fictional leases in SAR) and the
# Day 3 configuration: `tuned_day2` with 8-bit weights and cache.
#
# **Tasks**
# - [ ] 1 · What fits on each card (4 min)
# - [ ] 2 · Decode capacity at the objective (6 min)
# - [ ] 3 · Requests per second and SAR per 1,000 requests, by workload (5 min)
# - [ ] 4 · Bracket one prediction with the simulator (6 min)
# - [ ] 5 · Cards for next season (4 min)
# - [ ] ✱ Stretch · The same decision for 16-bit weights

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

import json
import math
import pandas as pd
import servelab as S

ACC = S.accelerators()
PRICES = json.loads(Path("data/prices.json").read_text(encoding="utf-8"))
HOUR = {"T4": PRICES["t4_hour"], "L4": PRICES["l4_hour"], "L40S": PRICES["l40s_hour"]}
SAR_H = {k: v + PRICES["node_overhead_hour"] for k, v in HOUR.items()}
M = S.models()["qwen3-8b"]
base = S.Config.load("tuned_day2")
for k, a in ACC.items():
    print(f"{k:5} {a['memory_gb']:>3} GB  {a['bandwidth_gbs']:>4} GB/s  {a['fp16_dense_tflops']:>6} TFLOPS 16-bit  "
          f"FP8 {a['fp8_dense_tflops']}  {SAR_H[k]:.2f} SAR per hour with the node share")

# %% [markdown]
# ## 1 · What fits on each card (4 min)
#
# The T4 has no FP8 or BF16 tensor cores (its sheet), so on it the cache stays in 16 bits and the 8-bit weight path
# is not available. `S.cache_blocks(cfg)` returns 0 when the weights do not fit.
#
# ✏️ **Exercise** · For each card and weight format, fill `fit` with the weights in GB and the cache blocks, then name
# the formats that both fit and pass both quality floors (Lab 3.1). Write them in `SERVABLE`.

# %%
OPTIONS = [("T4", "bf16", "bf16"), ("T4", "int4", "bf16"), ("L4", "bf16", "bf16"), ("L4", "fp8", "fp8"),
           ("L40S", "bf16", "bf16"), ("L40S", "fp8", "fp8")]
rows = []
for card, w, kv in OPTIONS:
    cfg = base.but(accelerator=card, weight_dtype=w, kv_cache_dtype=kv)
    rows.append({"card": card, "weights": w, "cache": kv, "weights_gb": round(S.weight_bytes(M, w) / 1e9, 1),
                 "cache_blocks": S.cache_blocks(cfg)})
fit = pd.DataFrame(rows)
print(fit.to_string(index=False))
out, fl = S.eval_outcomes(), S.floors()
quality = {v: {lang: sum(c for i, c in out[v].items() if i.startswith(lang.upper())) / 300 for lang in ("ar", "en")}
           for v in ("base_bf16", "w_fp8", "w_int4")}
print("floors", {k: fl[k] for k in ("ar", "en")}, "| quality", {v: {k: round(x, 3) for k, x in q.items()} for v, q in quality.items()})
try:
    # BEGIN SOLUTION
    VARIANT = {"bf16": "base_bf16", "fp8": "w_fp8", "int4": "w_int4"}
    SERVABLE = [(r.card, r.weights) for r in fit.itertuples()
                if r.cache_blocks > 0 and all(quality[VARIANT[r.weights]][lang] >= fl[lang] for lang in ("ar", "en"))]
    # END SOLUTION
except NotImplementedError:
    SERVABLE = [tuple(x) for x in S.reference("d3_4")["servable"]]
print("servable:", SERVABLE)
S.check(not any(c == "T4" for c, _ in SERVABLE), "on the T4 only 4-bit weights fit, and they fail the Arabic floor")

# %% [markdown]
# ## 2 · Decode capacity at the objective (6 min)
#
# A decode step reads the weights once for the whole batch, and each sequence's cache. The objective allows 150 ms per
# output token; keep the step at **100 ms** to leave room for the prefill chunks that share it. The batch is also
# limited by the cache: a chat sequence holds about 2,180 tokens of context.
#
# ✏️ **Exercise** · Write `decode_capacity(cfg, ctx, step_limit)`: the largest batch that fits in the cache and keeps
# `S.step_time(cfg, 0, 0, batch * ctx, batch)` at or under the limit. Return the batch, the step time and the output
# tokens per second.

# %%
CTX_CHAT = 2180


def decode_capacity(cfg, ctx=CTX_CHAT, step_limit=0.10):
    # BEGIN SOLUTION
    max_seqs = S.cache_blocks(cfg) // math.ceil(ctx / cfg.block_size)
    best = (0, 0.0, 0.0)
    for b in range(1, max_seqs + 1):
        st = S.step_time(cfg, 0, 0, b * ctx, b)
        if st > step_limit:
            break
        best = (b, st, b / st)
    return best
    # END SOLUTION


cap_rows = []
for card, w in SERVABLE:
    cfg = base.but(accelerator=card, weight_dtype=w, kv_cache_dtype=w)
    try:
        b, st, tok_s = decode_capacity(cfg)
    except NotImplementedError:
        b, st, tok_s = S.reference("d3_4")["decode"][f"{card} {w}"]
    pf = 2048 / S.step_time(cfg, 2048, 2048 * 1024, 0, 0)
    cap_rows.append({"card": card, "weights": w, "batch": b, "step_s": round(st, 4), "decode_tok_s": round(tok_s),
                     "prefill_tok_s": round(pf), "sar_per_hour": SAR_H[card],
                     "decode_tok_s_per_sar_h": round(tok_s / SAR_H[card])})
cap = pd.DataFrame(cap_rows)
print(cap.to_string(index=False))
S.check(cap.set_index(["card", "weights"]).loc[("L40S", "fp8"), "batch"] > 150, "the L40S cache holds a far larger batch")

# %% [markdown]
# 🔍 **Look at** the batch column: in 16 bits the L4 cache holds few chat sequences, so its weights are read for a
# small batch. The larger card wins per SAR only when traffic fills its batch.
#
# ## 3 · Requests per second and SAR per 1,000 requests, by workload (5 min)
#
# Two workloads. **Chat** (today's trace): about 680 prompt tokens computed after cache reuse, 163 output tokens.
# **Summaries** (a planned service): an uploaded programme of 6,000 tokens, never reused, and a 250-token summary.
# One request costs its prefill time plus its decode time on the card's share.
#
# ✏️ **Exercise** · Write `requests_per_s(row, computed, out)` from the prefill and decode rates, then
# `sar_per_1000(row, rps)` at full use.

# %%
WORK = {"chat": (680, 163), "summaries": (6000, 250)}


def requests_per_s(row, computed, out):
    # BEGIN SOLUTION
    return 1 / (computed / row["prefill_tok_s"] + out / row["decode_tok_s"])
    # END SOLUTION


def sar_per_1000(row, rps):
    # BEGIN SOLUTION
    return row["sar_per_hour"] / (rps * 3600) * 1000
    # END SOLUTION


res = []
for row in cap.to_dict("records"):
    for wname, (comp, out_t) in WORK.items():
        try:
            rps = requests_per_s(row, comp, out_t)
            cost = sar_per_1000(row, rps)
        except NotImplementedError:
            rps = 1 / (comp / row["prefill_tok_s"] + out_t / row["decode_tok_s"])
            cost = row["sar_per_hour"] / (rps * 3.6)
        res.append({"card": row["card"], "weights": row["weights"], "workload": wname, "rps": round(rps, 2),
                    "sar_per_1000": round(cost, 3)})
by_work = pd.DataFrame(res).pivot_table(index=["card", "weights"], columns="workload", values=["rps", "sar_per_1000"])
print(by_work.to_string())
S.save_rows(res, "D3_4", "capacity_by_card")

# %% [markdown]
# ## 4 · Bracket one prediction with the simulator (6 min)
#
# A prediction is a claim until a run supports it. Replay two minutes of the evening peak on one L4 with 8-bit weights,
# a little below its predicted chat capacity, with the cap set to the batch of task 2, and check the attainment.
#
# The factor 0.8 in the code aims at 80% of the prediction from the ten-minute average of the peak. These two minutes
# are busier than that average, so 3.0 requests/s arrive: 91% of the predicted 3.31.

# %%
pred = next(r for r in res if r["card"] == "L4" and r["weights"] == "fp8" and r["workload"] == "chat")["rps"]
l4 = cap.set_index(["card", "weights"]).loc[("L4", "fp8")]
cfg = base.but(weight_dtype="fp8", kv_cache_dtype="fp8", max_num_seqs=int(l4["batch"]))
peak_rps = len(S.peak_slice(600)) / 600
speed = 0.8 * pred / peak_rps
reqs = S.peak_slice(120, speed=speed)
s = S.run_open(cfg, reqs, seed=1).summary()
print(f"predicted capacity {pred:.2f} requests/s; replayed {len(reqs) / reqs[-1].t:.2f} requests/s (speed {speed:.2f})")
print({k: s[k] for k in ("attainment", "goodput_rps", "ttft_p90", "tpot_p90")})
S.check(s["attainment"] >= 0.9, "at 3.0 requests/s, 91% of the predicted capacity, the objective holds")

# %% [markdown]
# ✏️ **Exercise** · Rerun with the factor 1.5 in place of 0.8 and record whether the objective still holds. Now 5.6
# requests/s arrive, 170% of the prediction. A capacity prediction is useful when the knee is close to it: the
# objective holds below, and fails well above.

# %%
try:
    # BEGIN SOLUTION
    over = S.run_open(cfg, S.peak_slice(120, speed=1.5 * pred / peak_rps), seed=1).summary()
    # END SOLUTION
except NotImplementedError:
    over = S.run_open(cfg, S.peak_slice(120, speed=1.5 * pred / peak_rps), seed=1).summary()
print("at 5.6 requests/s:", {k: over[k] for k in ("attainment", "goodput_rps", "ttft_p90", "tpot_p90")})
S.check(over["attainment"] < 0.9, "at 5.6 requests/s, 170% of the prediction, the objective fails")

# %% [markdown]
# 🔍 **Look at** the gap: the knee lies between your two runs, at 91% and 170% of the prediction; they do not say
# where. The prediction is cautious: the 100 ms step limit keeps a margin and prefix reuse shortens some prefills.
# Plan at 80% of it; the rest is room for a bad evening.

# %% [markdown]
# ## 5 · Cards for next season (4 min)
#
# Next season's peak is three times today's busiest hour (7,656 requests). Plan each card at 80% of its predicted chat
# capacity. The head of visitor digital services also asks what one card failure at the peak would do.
#
# ✏️ **Exercise** · Fill `PLAN` with the cards needed of each servable type, with and without one spare card, and the
# SAR per hour of each; then fill `DECISION`.

# %%
need = 3 * 7656 / 3600
try:
    # BEGIN SOLUTION
    PLAN = {}
    for row in res:
        if row["workload"] != "chat":
            continue
        n = math.ceil(need / (0.8 * row["rps"]))
        key = f"{row['card']} {row['weights']}"
        PLAN[key] = {"cards": n, "sar_h": round(n * SAR_H[row["card"]], 2),
                     "cards_with_spare": n + 1, "sar_h_with_spare": round((n + 1) * SAR_H[row["card"]], 2)}
    DECISION = {"card": "L4", "weights": "fp8", "cards": PLAN["L4 fp8"]["cards_with_spare"],
                "why": "with one spare card, L4s cost less per hour than two L40S; without a spare, one L40S is cheapest"}
    # END SOLUTION
except NotImplementedError:
    PLAN = S.reference("d3_4")["plan"]
    DECISION = S.reference("d3_4")["decision"]
print(pd.DataFrame(PLAN).T.to_string())
print(DECISION)
S.check(PLAN["L40S fp8"]["sar_h"] < PLAN["L4 fp8"]["sar_h"], "without a spare, the large card is cheaper")
S.check(PLAN["L4 fp8"]["sar_h_with_spare"] < PLAN["L40S fp8"]["sar_h_with_spare"], "with a spare, the small cards are cheaper")

# %% [markdown]
# ✱ **Stretch** · Rerun tasks 2 and 3 with 16-bit weights only (as if the 8-bit variant failed a new evaluation).
# Which card's ranking changes most, and why?

# %%
print(cap[cap.weights == "bf16"].to_string(index=False))

# %% [markdown]
# ## Check yourself
#
# 1. Why is the T4 out before any speed is measured?
#    <details><summary>Answer</summary>16-bit weights do not fit in its 16 GB, and the 4-bit weights that fit fail the Arabic floor; it has no FP8 path.</details>
# 2. The L40S costs 2.3 times the L4 per hour. Why can it cost less per request?
#    <details><summary>Answer</summary>Its cache holds a batch about three times larger, so each read of the weights serves more sequences, and its bandwidth and operations are about three times the L4's.</details>
# 3. Why does the spare card change the decision?
#    <details><summary>Answer</summary>The spare is a whole card: one more L4 adds 4.10 SAR per hour, one more L40S adds 9.50, so fine-grained cards cost less to protect.</details>
#
# **Carry forward** · State the card, its count and the spare policy in your capstone topology, with the capacity
# prediction and the run that confirmed it.
