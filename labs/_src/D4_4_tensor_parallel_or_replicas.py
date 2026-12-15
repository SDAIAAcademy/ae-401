# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas>=2.2", "matplotlib>=3.9"]
# ///
# %% [markdown]
# # Lab 4.4 · One model on two cards: tensor parallel or two replicas
#
# Day 4 · Session 4 (One model on two cards) · 25 min.
#
# A national events authority (the case organisation) can add a second L4 to the node of its visitor assistant. Two designs use it: two independent replicas behind a router, or
# one engine that splits every layer across both cards (tensor parallelism, TP). The two L4s talk over PCIe, with no
# NVLink. You compute what each design gives the cache and the step, replay a busy evening at three times the peak,
# and test how the answer depends on the one number you did not measure: the time of an all-reduce between the cards.
#
# **AI tutor allowed**: it may explain all-reduce and pipeline stages; it does not choose the design.
#
# **Starts from** `data/deployments/tuned_day2.json` with 8-bit weights and cache and a cap of 32 per card (the end of
# Day 3), and the simulator's synthetic link: about 30 µs per all-reduce plus 20 GB/s.
#
# **Tasks**
# - [ ] 1 · Cache on two cards, by hand (5 min)
# - [ ] 2 · The all-reduce bill of one step (5 min)
# - [ ] 3 · Replay three times the peak (5 min)
# - [ ] 4 · How slow a link turns the answer (5 min)
# - [ ] 5 · Pipeline stages by hand, and the decision (5 min)
# - [ ] ✱ Stretch · The same comparison in 16 bits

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

M = S.models()["qwen3-8b"]
L4 = S.accelerators()["L4"]
one = S.Config.load("tuned_day2").but(weight_dtype="fp8", kv_cache_dtype="fp8", max_num_seqs=32)
tp2 = one.but(tensor_parallel_size=2, max_num_seqs=64)
busy = S.peak_slice(S.pick(90, 60), speed=3.0)
print(f"{len(busy)} requests at {len(busy) / busy[-1].t:.1f} per second")

# %% [markdown]
# ## 1 · Cache on two cards, by hand (5 min)
#
# With TP over two cards, each card holds half of every weight matrix and half of every layer's key-value heads, and
# each keeps its own runtime reserve (1.6 GB here). Two replicas each hold the whole model.
#
# ✏️ **Exercise** · Write `blocks(tp)`: cache blocks of one engine spread over `tp` cards (memory use 0.90, 8-bit
# weights and cache, 16 tokens a block). Compare one TP engine on two cards with two single-card replicas.

# %%
def blocks(tp):
    # BEGIN SOLUTION
    budget = tp * L4["memory_gb"] * 1e9 * one.gpu_memory_utilization
    used = S.weight_bytes(M, "fp8") + tp * S.CAL["reserve_gb"] * 1e9
    return int((budget - used) // (S.kv_bytes_per_token(M, "fp8") * 16))
    # END SOLUTION


try:
    b1, b2 = blocks(1), blocks(2)
except NotImplementedError:
    b1, b2 = S.cache_blocks(one), S.cache_blocks(tp2)
print(f"two replicas: 2 x {b1:,} = {2 * b1:,} blocks; one engine on two cards: {b2:,} blocks")
S.check(b1 == S.cache_blocks(one) and b2 == S.cache_blocks(tp2), "matches the engine's count")
S.check(b2 > 2 * b1, "the weights are stored once, so TP leaves more cache")

# %% [markdown]
# ## 2 · The all-reduce bill of one step (5 min)
#
# After the attention block and after the feed-forward block of every layer, the two halves must be added: two
# all-reduces per layer (Shoeybi et al., 2019). Each moves the step's activations: tokens × hidden size × 2 bytes. A
# ring all-reduce over 2 cards sends about that many bytes per card, after a fixed latency.
#
# ✏️ **Exercise** · Write `allreduce_s(tokens, latency=30e-6, link_gbs=20)` for the whole step, then compare one
# card's decode step at 32 sequences with the TP step at 64 (same 32 per card).

# %%
def allreduce_s(tokens, latency=30e-6, link_gbs=20):
    # BEGIN SOLUTION
    per = latency + tokens * M["hidden_size"] * 2 * 2 * (2 - 1) / 2 / (link_gbs * 1e9)
    return 2 * M["num_hidden_layers"] * per
    # END SOLUTION


ctx = 2180
step1 = S.step_time(one, 0, 0, 32 * ctx, 32)
step2 = S.step_time(tp2, 0, 0, 64 * ctx, 64)
try:
    comm = allreduce_s(64)
except NotImplementedError:
    comm = 2 * M["num_hidden_layers"] * (30e-6 + 64 * M["hidden_size"] * 2 / 20e9)
print(f"one card, 32 sequences: {step1 * 1000:.1f} ms; TP on two cards, 64 sequences: {step2 * 1000:.1f} ms, "
      f"of which all-reduce {comm * 1000:.1f} ms")
print(f"tokens per second: two replicas {2 * 32 / step1:.0f}; TP {64 / step2:.0f}")
S.check(abs(comm - (2 * 36 * 30e-6 + 2 * 36 * 64 * 4096 * 2 / 20e9)) < 1e-4, "72 all-reduces per step")

# %% [markdown]
# 🔍 **Look at** why TP is faster here: each card reads half the weights for 64 sequences, instead of all the weights
# for 32. The 72 fixed latencies are the price.
#
# ## 3 · Replay three times the peak (5 min)

# %%
def replay(cfg, **kw):
    s = S.run_open(cfg, busy, seed=1, **kw).summary()
    return {k: s[k] for k in ("attainment", "goodput_rps", "ttft_p90", "tpot_p50", "tpot_p90", "cache_blocks")}


comp = pd.DataFrame({"two replicas, round robin": replay(one, replicas=2), "TP over two cards": replay(tp2)}).T
print(comp.to_string())
S.check(comp.loc["TP over two cards", "attainment"] > comp.loc["two replicas, round robin", "attainment"],
        "on this link TP serves the busy evening better")

# %% [markdown]
# ## 4 · How slow a link turns the answer (5 min)
#
# The 30 µs all-reduce is the simulator's assumption for two cards over PCIe, not a measurement. Test the decision
# against it: rerun TP with 100 µs and 300 µs.
#
# ✏️ **Exercise** · Set `S.CAL["allreduce_latency_s"]` for each value, replay, and restore it afterwards (use
# `try` and `finally`).

# %%
saved = S.CAL["allreduce_latency_s"]
try:
    # BEGIN SOLUTION
    for lat in (100e-6, 300e-6):
        S.CAL["allreduce_latency_s"] = lat
        comp.loc[f"TP, all-reduce {lat * 1e6:.0f} µs"] = replay(tp2)
    # END SOLUTION
except NotImplementedError:
    for lat in (100e-6, 300e-6):
        S.CAL["allreduce_latency_s"] = lat
        comp.loc[f"TP, all-reduce {lat * 1e6:.0f} µs"] = replay(tp2)
finally:
    S.CAL["allreduce_latency_s"] = saved
print(comp.to_string())
S.save_rows([{"design": i, **r} for i, r in comp.iterrows()], "D4_4", "tp_or_replicas")
S.check(comp.loc["TP, all-reduce 300 µs", "attainment"] < comp.loc["two replicas, round robin", "attainment"],
        "on a slow enough link, two replicas win")

# %% [markdown]
# 🔍 **Look at** the 300 µs row: 72 all-reduces of 0.3 ms add about 22 ms to every step. Measure the node's all-reduce
# time (for example with the NCCL tests) before choosing TP on cards without NVLink; vLLM's documentation recommends
# pipeline parallelism over tensor parallelism on such nodes.
#
# ## 5 · Pipeline stages by hand, and the decision (5 min)
#
# Pipeline parallelism (PP) gives each card 18 of the 36 layers. Between the stages, one transfer of activations per
# step replaces the 72 all-reduces. But a token must pass both stages one after the other, so time per output token is
# not cut; throughput comes from keeping a different batch in each stage.
#
# ✏️ **Exercise** · Compute the bytes one PP step sends between the stages at 64 sequences, and its time at 20 GB/s
# plus one 30 µs latency. Then fill `DECISION`.

# %%
try:
    # BEGIN SOLUTION
    pp_bytes = 64 * M["hidden_size"] * 2
    pp_s = 30e-6 + pp_bytes / 20e9
    DECISION = {"design": "TP over two cards",
                "measured_condition": "the node's all-reduce time stays near 30 µs; above about 100 µs, two replicas or PP",
                "costs": "one engine: a card failure stops both; the router of Lab 4.2 has one target",
                "why": "more cache and half the weight reads per card for the same batch: lower TPOT, and the busy evening meets the objective"}
    # END SOLUTION
except NotImplementedError:
    pp_bytes = 64 * M["hidden_size"] * 2
    pp_s = 30e-6 + pp_bytes / 20e9
    DECISION = S.reference("d4_4")["decision"]
print(f"PP: {pp_bytes / 1e3:.0f} kB per step, {pp_s * 1e6:.0f} µs, against {comm * 1e3:.1f} ms of all-reduce for TP")
print(DECISION)
S.check(pp_s < comm / 50, "PP sends far less than TP per step")

# %% [markdown]
# ✱ **Stretch** · Repeat task 3 with 16-bit weights and cache (`weight_dtype="bf16", kv_cache_dtype="bf16"`, cap 8 per
# card and 16 for TP) at the normal peak speed. Where is the cache the binding resource?

# %%
b16 = S.Config.load("tuned_day2")
normal = S.peak_slice(S.pick(90, 60))
for name, c, kw in (("two replicas", b16, {"replicas": 2}), ("TP", b16.but(tensor_parallel_size=2, max_num_seqs=16), {})):
    s = S.run_open(c, normal, seed=1, **kw).summary()
    print(name, {k: s[k] for k in ("attainment", "ttft_p90", "tpot_p50", "cache_blocks")})

# %% [markdown]
# ## Check yourself
#
# 1. Why does TP on two cards leave more cache than two replicas?
#    <details><summary>Answer</summary>The weights are stored once across both cards instead of once per card; only the runtime reserve is paid twice.</details>
# 2. What did the 300 µs run change, and what would you measure before deciding?
#    <details><summary>Answer</summary>Every step paid 72 slow all-reduces, so TP lost its advantage; measure the node's all-reduce time between the two cards.</details>
# 3. Why does PP not lower the time per output token?
#    <details><summary>Answer</summary>Each token goes through both stages one after the other; PP adds throughput by keeping both stages busy with different batches.</details>
#
# **Carry forward** · In the capstone topology, state whether the second card is a replica or a TP partner, with the
# all-reduce time your decision assumes.
