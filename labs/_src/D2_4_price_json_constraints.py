# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas>=2.2", "matplotlib>=3.9"]
# ///
# %% [markdown]
# # Lab 2.4 · What a JSON constraint costs the decoder
#
# Day 2 · Session 4 (Structured output in the decoder) · 25 min.
#
# When a visitor changes a booking, the visitor assistant of a national events authority (the case organisation) answers with a JSON action that the booking system reads. On the evening a
# concert is moved, eight in ten chat requests are such changes. You measure what goes wrong when the format is only
# asked for in the prompt, then price the grammar that guarantees it: the token mask at every step, the grammar
# compiled before the first token, and the tokens the format itself spends.
#
# **AI tutor allowed**: it may explain how a grammar becomes a token mask; it does not choose the settings.
#
# **Starts from** `data/deployments/tuned_day2.json` and `data/engine_features.json` (synthetic costs of the mask and
# of compiling, and the length of an action).
#
# **Tasks**
# - [ ] 1 · The format asked for in the prompt only (4 min)
# - [ ] 2 · A grammar with the mask on the critical path (5 min)
# - [ ] 3 · Overlap the mask, or precompute it (5 min)
# - [ ] 4 · A schema per request: the compile queue (5 min)
# - [ ] 5 · Pretty or compact, and the answer cap (6 min)
# - [ ] ✱ Stretch · The same settings on a usual evening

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

F = S.features()
print(F["json_actions"], F["mask_s_per_sequence"])
USERS, N, WAVE = 8, S.pick(240, 120), 0.8
base = S.Config.load("tuned_day2").but(action_share=WAVE)
pool = S.peak_requests(seed=0)


def measure(cfg):
    run = S.run_closed(cfg, USERS, pool=pool, n_requests=N, seed=1)
    s, t = run.summary(), pd.DataFrame(run.table())
    acts = [r for r in run.rows if r.constrained]
    ids = {r.id for r in acts}
    good = {r.id for r in acts if r.valid}
    met = dict(zip(t.id, t.met))
    a = t[t.id.isin(ids)]
    return run, {"attainment": s["attainment"], "tpot_p50": s["tpot_p50"], "ttft_p90": s["ttft_p90"],
                 "actions": len(acts), "valid_share": round(len(good) / max(1, len(acts)), 3),
                 "good_actions_share": round(sum(met[i] for i in good) / max(1, len(acts)), 3),
                 "action_ttft_p90": round(float(a.ttft_s.quantile(.9)), 3), "action_tokens": round(float(a.out_tokens.mean()), 1),
                 "grammar_compiles": sum(e.compiles for e in run.engines)}

# %% [markdown]
# ## 1 · The format asked for in the prompt only (4 min)
#
# `structured="prompted"`: the prompt asks for JSON and the model decodes freely. A good action is one that parses,
# is complete and meets the latency objective.

# %%
run1, prompted = measure(base.but(structured="prompted"))
print("prompted only:", prompted)
S.check(prompted["valid_share"] < 0.99, "some actions do not parse")

# %% [markdown]
# 🔍 **Look at** `valid_share`: every action that does not parse is a booking change the visitor must repeat.
#
# ## 2 · A grammar with the mask on the critical path (5 min)
#
# Under a grammar, the engine computes before each token which tokens of the 151,936-token vocabulary keep the output
# valid, and masks the rest. In `serial` mode that mask is computed on the processor **after** the accelerator's
# step, for every constrained sequence; `walk` checks the vocabulary token by token.
#
# ✏️ **Exercise** · Predict the added time per step for a batch with `k` constrained sequences, from `F`, then compare
# with the measured change of `tpot_p50`.

# %%
def mask_ms(k, backend="walk"):
    # BEGIN SOLUTION
    return 1000 * k * F["mask_s_per_sequence"][backend]
    # END SOLUTION


run2, serial = measure(base.but(structured="serial"))
print("grammar, serial mask:", serial)
try:
    per_seq = mask_ms(1)
except NotImplementedError:
    per_seq = 1000 * F["mask_s_per_sequence"]["walk"]
added = 1000 * (serial["tpot_p50"] - prompted["tpot_p50"])
print(f"{per_seq:.1f} ms per constrained sequence per step; tpot_p50 rose {added:.1f} ms, "
      f"about {added / per_seq:.1f} constrained sequences per step")
S.check(serial["valid_share"] > prompted["valid_share"], "the grammar removes the parse failures")
S.check(serial["attainment"] < prompted["attainment"] - 0.05, "the serial mask costs attainment")

# %% [markdown]
# ## 3 · Overlap the mask, or precompute it (5 min)
#
# Two engine techniques (Dong et al., 2024, the XGrammar paper): compute the mask on the processor **while** the
# accelerator runs the step (`overlap`), and precompute, per grammar state, the tokens whose validity does not depend
# on the stack (`mask_backend="precomputed"`), so little remains to check at run time.

# %%
rows = {"prompted only": prompted, "serial, walk": serial}
for name, kw in (("overlap, walk", dict(structured="overlap")),
                 ("serial, precomputed", dict(structured="serial", mask_backend="precomputed")),
                 ("overlap, precomputed", dict(structured="overlap", mask_backend="precomputed"))):
    rows[name] = measure(base.but(**kw))[1]
comp = pd.DataFrame(rows).T
print(comp[["attainment", "tpot_p50", "valid_share", "good_actions_share"]].to_string())
S.check(comp.loc["overlap, walk", "attainment"] > serial["attainment"], "overlap hides the mask behind the step")

# %% [markdown]
# ✏️ **Exercise** · Overlap hides the mask only while it is shorter than the accelerator's step. With `walk` at
# 12 ms per sequence and a step of about 95 ms, find the number of constrained sequences per step at which overlap
# stops hiding it. Write it in `K_LIMIT`.

# %%
try:
    # BEGIN SOLUTION
    K_LIMIT = int(0.095 / F["mask_s_per_sequence"]["walk"])
    # END SOLUTION
except NotImplementedError:
    K_LIMIT = S.reference("d2_4")["k_limit"]
print(f"overlap with the walking mask stops hiding it above {K_LIMIT} constrained sequences per step")
S.check(K_LIMIT == 7, "about 95 / 12")

# %% [markdown]
# 🔍 **Look at** `K_LIMIT` against the cap of 8: on Day 3 the cap rises to 32, and then only a precomputed mask keeps
# the cost hidden.
#
# ## 4 · A schema per request: the compile queue (5 min)
#
# A grammar is compiled from the JSON schema before the request's first token. The deployed integration builds the
# schema **per request**: it lists the visitor's own booking numbers as an `enum`, so no two schemas are equal and the
# grammar cache never hits. The alternative: one schema per tenant, with the booking number as a string pattern
# checked by the booking system.

# %%
fast = base.but(structured="overlap", mask_backend="precomputed")
run4, per_request = measure(fast.but(schema_mode="per_request"))
comp.loc["schema per request"] = per_request
print(comp[["attainment", "action_ttft_p90", "grammar_compiles", "good_actions_share"]].to_string())
S.check(per_request["grammar_compiles"] > 50 and per_request["action_ttft_p90"] > 2.0, "every action waits for a compile")

# %% [markdown]
# ✏️ **Exercise** · The compiler handles one schema at a time. With 1.6 s per compile, what is the most actions per
# second it can serve? Compare with the actions per second of this wave. Write both in `COMPILE`.

# %%
try:
    # BEGIN SOLUTION
    acts_per_s = per_request["actions"] / (run4.t1 - run4.t0)
    COMPILE = {"max_actions_per_s": 1 / F["json_actions"]["compile_s"]["per_request"], "wave_actions_per_s": round(acts_per_s, 2)}
    # END SOLUTION
except NotImplementedError:
    COMPILE = {"max_actions_per_s": 1 / F["json_actions"]["compile_s"]["per_request"],
               "wave_actions_per_s": round(per_request["actions"] / (run4.t1 - run4.t0), 2)}
print(COMPILE)
S.check(COMPILE["max_actions_per_s"] < 1, "the compiler alone caps actions below one per second")

# %% [markdown]
# ## 5 · Pretty or compact, and the answer cap (6 min)
#
# The booking system's examples show indented JSON. Indentation and new lines are tokens the model must decode. The
# actions run with `max_tokens` of 64: an action cut there never closes its braces, with or without a grammar.

# %%
run5, pretty = measure(fast.but(json_style="pretty"))
_, compact = measure(fast)
comp.loc["pretty"], comp.loc["compact"] = pretty, compact
print(comp.loc[["compact", "pretty"], ["action_tokens", "valid_share", "good_actions_share"]].to_string())
S.save_rows([{"setting": i, **r} for i, r in comp.iterrows()], "D2_4", "json_constraints")
S.check(pretty["valid_share"] < 0.6, "indented actions are cut at the cap")

# %% [markdown]
# ✏️ **Exercise** · Fill `SETTINGS`: the mask mode and backend, the schema design, the JSON style and an answer cap
# for actions. Size the cap from the compact action's length (median 46 tokens, spread about 15%).

# %%
try:
    # BEGIN SOLUTION
    SETTINGS = {"structured": "overlap", "mask_backend": "precomputed", "schema_mode": "per_tenant",
                "grammar_cache": True, "json_style": "compact", "action_max_tokens": 96}
    # END SOLUTION
except NotImplementedError:
    SETTINGS = S.reference("d2_4")["settings"]
print(SETTINGS)
S.check(SETTINGS["schema_mode"] == "per_tenant" and SETTINGS["json_style"] == "compact", "a cached schema, compact output")
S.check(SETTINGS["action_max_tokens"] >= 70, "the cap leaves room above the longest compact actions")

# %% [markdown]
# ✱ **Stretch** · Rerun the chosen settings with `action_share=0.25` (a usual evening). Which costs disappear and
# which remain?

# %%
print(measure(fast.but(action_share=0.25))[1])

# %% [markdown]
# ## Check yourself
#
# 1. Why does a grammar that guarantees valid JSON still produce invalid actions?
#    <details><summary>Answer</summary>The answer cap cuts the output before the grammar can close it; a grammar constrains which tokens come, not how many are allowed.</details>
# 2. Why did overlapping the mask cost nothing here, and when will it stop being free?
#    <details><summary>Answer</summary>The mask for a few sequences takes less time than the accelerator's step; with more constrained sequences per step (a larger cap) it becomes longer than the step.</details>
# 3. What made the compile queue, and what removes it?
#    <details><summary>Answer</summary>A schema built per request (booking numbers in an enum) makes every grammar new; one schema per tenant is compiled once and cached.</details>
#
# **Carry forward** · Record the share of good actions next to goodput in your capstone: a fast invalid action is not
# a success.
