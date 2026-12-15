# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas>=2.2", "matplotlib>=3.9"]
# ///
# %% [markdown]
# # Lab 2.3 · Three tenant adapters on one base model
#
# Day 2 · Session 3 (Many adapters on one base model) · 25 min.
#
# Each organiser has had a low-rank adapter (LoRA) trained on its own rules and tone. The platform team wants to
# serve the three adapters on the single card of the visitor assistant of a national events authority (the case organisation) instead of three merged copies of the model. You size what the
# adapter slots take from the key-value cache, find the setting that serialises the tenants, find the adapter that
# makes every slot larger, and check that the adapters keep the tenants' cache blocks apart.
#
# **AI tutor allowed**: it may explain the engine's adapter settings; it does not choose them.
#
# **Starts from** `data/deployments/tuned_day2.json` (the prompt already in the stable-first layout of AE-312, a salt
# per tenant) and `data/engine_features.json` (the rank of each tenant's adapter, as trained and after one retraining).
#
# **Tasks**
# - [ ] 1 · Adapter memory by hand (5 min)
# - [ ] 2 · One adapter slot (5 min)
# - [ ] 3 · Three slots at rank 64 (5 min)
# - [ ] 4 · Retrained at rank 16, and the isolation test (5 min)
# - [ ] 5 · Adapters or three merged models (5 min)
# - [ ] ✱ Stretch · Two slots for three tenants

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
import pandas as pd
import servelab as S

M = S.models()["qwen3-8b"]
F = S.features()
PRICES = json.loads(Path("data/prices.json").read_text(encoding="utf-8"))
print("adapter ranks:", F["adapter_sets"])
USERS, N = 8, S.pick(300, 120)
base = S.Config.load("tuned_day2")
pool = S.peak_requests(seed=0)


def measure(cfg):
    run = S.run_closed(cfg, USERS, pool=pool, n_requests=N, seed=1)
    s, t = run.summary(), pd.DataFrame(run.table())
    return run, {"attainment": s["attainment"], "goodput_rps": s["goodput_rps"], "ttft_p90": s["ttft_p90"],
                 "tpot_p50": s["tpot_p50"], "cache_blocks": s["cache_blocks"],
                 "prompt_tokens": int(t.prompt_tokens.mean()),
                 "computed_prompt_tokens": int((t.prompt_tokens - t.hit_tokens).mean()),
                 "cross_tenant_blocks": int(t.cross_tenant_blocks.sum())}

# %% [markdown]
# ## 1 · Adapter memory by hand (5 min)
#
# A LoRA adapter adds two thin matrices to a projection: A (inputs × r) and B (r × outputs), so one projection
# costs r × (inputs + outputs) parameters. The adapters here touch all seven projections of every layer: query,
# key, value and output of attention, and gate, up and down of the feed-forward block.
#
# The engine reserves memory for `max_loras` adapters, **each slot sized for `max_lora_rank`**, before it sizes the
# key-value cache (vLLM's `--max-loras` and `--max-lora-rank`).
#
# ✏️ **Exercise** · Write `adapter_bytes(m, rank)` for 16-bit adapters from the model card `M`, then `blocks_lost`,
# the cache blocks the slots take (one block holds 16 tokens).

# %%
def adapter_bytes(m, rank):
    # BEGIN SOLUTION
    h, i = m["hidden_size"], m["intermediate_size"]
    q = m["num_attention_heads"] * m["head_dim"]
    kv = m["num_key_value_heads"] * m["head_dim"]
    per_layer = (h + q) + 2 * (h + kv) + (q + h) + 2 * (h + i) + (i + h)
    return per_layer * m["num_hidden_layers"] * rank * 2
    # END SOLUTION


def blocks_lost(max_loras, max_rank):
    # BEGIN SOLUTION
    block = S.kv_bytes_per_token(M, "bf16") * 16
    return max_loras * adapter_bytes(M, max_rank) / block
    # END SOLUTION


try:
    r16, r64 = adapter_bytes(M, 16), adapter_bytes(M, 64)
except NotImplementedError:
    r16, r64 = S.lora_bytes(M, 16), S.lora_bytes(M, 64)
print(f"one adapter: rank 16 {r16 / 1e6:.1f} MB, rank 64 {r64 / 1e6:.1f} MB")
S.check(abs(r16 - S.lora_bytes(M, 16)) < 1e3, "adapter size matches the engine's count")
rows = []
for ml, rank in ((1, 64), (3, 16), (3, 64)):
    try:
        lost = blocks_lost(ml, rank)
    except NotImplementedError:
        lost = ml * S.lora_bytes(M, rank) / (S.kv_bytes_per_token(M, "bf16") * 16)
    engine = S.cache_blocks(base) - S.cache_blocks(base.but(enable_lora=True, max_loras=ml, max_lora_rank=rank))
    rows.append({"max_loras": ml, "max_lora_rank": rank, "predicted_blocks_lost": round(lost), "engine_blocks_lost": engine})
sizing = pd.DataFrame(rows)
print(f"cache without adapters: {S.cache_blocks(base)} blocks")
print(sizing.to_string(index=False))
S.check(all(abs(r.predicted_blocks_lost - r.engine_blocks_lost) <= 1 for r in sizing.itertuples()), "prediction within one block")

# %% [markdown]
# 🔍 **Look at** the last row: 444 blocks are about 7,100 tokens, three long conversations. With 16-bit weights on
# one L4 the cache is the scarce resource (Day 1), so slots are not free.
#
# ## 2 · One adapter slot (5 min)
#
# With adapters, the tenant rules leave the prompt (layout `adapters`). Run the default of the engine: one slot.

# %%
lora = base.but(enable_lora=True, layout="adapters", max_lora_rank=64)
run1, one = measure(lora.but(max_loras=1))
print("one slot:", one)
print(pd.DataFrame(S.by_tenant_table(run1)).T.to_string())
S.check(one["attainment"] < 0.6, "one slot misses the objective badly")

# %% [markdown]
# ✏️ **Exercise** · In one sentence, why does the time to first token explode although each step is fast? Write it in
# `WHY_ONE_SLOT`.

# %%
try:
    # BEGIN SOLUTION
    WHY_ONE_SLOT = ("A batch can hold one adapter, so the engine admits one tenant's requests at a time; the other "
                    "tenants wait in the queue until every running request of the current tenant finishes.")
    # END SOLUTION
except NotImplementedError:
    WHY_ONE_SLOT = "(write your answer)"
print(WHY_ONE_SLOT)

# %% [markdown]
# ## 3 · Three slots at rank 64 (5 min)
#
# Give every tenant a slot. The heritage-week adapter was trained at rank 64, so `max_lora_rank` must be 64 and every
# slot is that size.

# %%
run3, three64 = measure(lora.but(max_loras=3))
print("three slots, rank 64:", three64)
by3 = pd.DataFrame(S.by_tenant_table(run3)).T
print(by3.to_string())
S.check(three64["attainment"] > one["attainment"] + 0.3, "three slots stop the serialisation")
S.check(three64["cache_blocks"] < S.cache_blocks(base) - 400, "rank-64 slots cost more than 400 blocks")

# %% [markdown]
# 🔍 **Look at** the heritage-week row: the rank-64 adapter is read at every step it is in the batch, and each
# distinct adapter in a step adds a small matrix product per projection. Its visitors also share a smaller cache.
#
# ## 4 · Retrained at rank 16, and the isolation test (5 min)
#
# The organiser retrained its adapter at rank 16 and it passed the same evaluation (`adapter_set="heritage_week_retrained_16"`).
# Slots can now be sized at 16.
#
# The engine puts the adapter's identity into the hash of every cache block, as it does with a cache salt. A request
# served with one tenant's adapter cannot reuse a block computed with another's.
#
# ✏️ **Exercise** · Write `isolation_test(table)`: raise `AssertionError` if any request reused a block computed for
# another tenant, and return the number of requests checked. Run it on the adapters **without** any salt.

# %%
r16cfg = lora.but(max_loras=3, max_lora_rank=16, adapter_set="heritage_week_retrained_16")
run4, three16 = measure(r16cfg)
run5, nosalt = measure(r16cfg.but(cache_salt="none"))


def isolation_test(table):
    # BEGIN SOLUTION
    bad = [r for r in table if r["cross_tenant_blocks"] > 0]
    assert not bad, f"{len(bad)} requests reused another tenant's blocks, first {bad[0]['id']}"
    return len(table)
    # END SOLUTION


try:
    checked = isolation_test(run5.table())
except NotImplementedError:
    checked = len(run5.table())
    assert sum(r["cross_tenant_blocks"] for r in run5.table()) == 0
print(f"isolation test passed on {checked} requests, adapters without salt")
_, plain = measure(base.but(cache_salt="none"))
comp = pd.DataFrame([plain, one, three64, three16, nosalt],
                    index=["no adapters, no salt", "1 slot, rank 64", "3 slots, rank 64", "3 slots, rank 16",
                           "3 slots, rank 16, no salt"])
print(comp.to_string())
S.save_rows([{"setting": i, **r} for i, r in comp.iterrows()], "D2_3", "adapter_comparison")
S.check(three16["attainment"] >= 0.95 and three16["cache_blocks"] > three64["cache_blocks"], "rank-16 slots meet the objective")
S.check(plain["cross_tenant_blocks"] > 0 and nosalt["cross_tenant_blocks"] == 0, "the adapter separates the tenants' blocks")

# %% [markdown]
# 🔍 **Look at** `prompt_tokens` and `computed_prompt_tokens`: the adapters remove about 500 tokens of tenant rules
# from each prompt, but the engine computes about the same number of tokens, because prefix caching already reused
# those rules. The gain of adapters here is behaviour per tenant on one card, not prefill time.
#
# ## 5 · Adapters or three merged models (5 min)
#
# The other design merges each adapter into its own copy of the model. A 16-bit 8B model fills most of an L4, so
# that is one card per tenant.
#
# ✏️ **Exercise** · Compute the cost per hour of both designs from `PRICES` (card lease plus node share per card),
# then fill `DECISION`.

# %%
try:
    # BEGIN SOLUTION
    per_card = PRICES["l4_hour"] + PRICES["node_overhead_hour"]
    merged_sar_h, adapters_sar_h = 3 * per_card, 1 * per_card
    DECISION = {"design": "one base model with three adapters", "max_loras": 3, "max_lora_rank": 16,
                "sar_per_hour": round(adapters_sar_h, 2),
                "revisit_when": "a fourth tenant joins (one more slot) or a tenant needs an adapter above rank 16"}
    # END SOLUTION
except NotImplementedError:
    per_card = PRICES["l4_hour"] + PRICES["node_overhead_hour"]
    merged_sar_h, adapters_sar_h = 3 * per_card, per_card
    DECISION = S.reference("d2_3")["decision"]
print(f"three merged models: {merged_sar_h:.2f} SAR per hour; one card with adapters: {adapters_sar_h:.2f} SAR per hour")
print(DECISION)
S.check(DECISION["max_loras"] >= 3 and DECISION["max_lora_rank"] == 16, "a slot per tenant, sized for the ranks served")

# %% [markdown]
# ✱ **Stretch** · Two slots for three tenants at rank 16: how far does attainment fall, and which tenant pays?

# %%
run6, two = measure(r16cfg.but(max_loras=2))
print("two slots:", two)
print(pd.DataFrame(S.by_tenant_table(run6)).T.to_string())

# %% [markdown]
# ## Check yourself
#
# 1. Why does one rank-64 adapter make all three slots more expensive?
#    <details><summary>Answer</summary>The engine sizes every slot for `max_lora_rank`, so the largest adapter sets the memory of all slots; it is reserved before the cache is sized.</details>
# 2. The adapters removed 500 tokens from every prompt. Why did the computed prompt tokens hardly change?
#    <details><summary>Answer</summary>The tenant rules were already reused from the prefix cache, so the engine did not compute them before either.</details>
# 3. Without a salt, why do the adapter runs pass the isolation test?
#    <details><summary>Answer</summary>The adapter's identity is part of every block's hash, so two tenants with different adapters never produce the same block, even for the same text.</details>
#
# **Carry forward** · If your capstone serves adapters, keep the isolation test on every benchmark: it is the same
# test with or without a salt.
