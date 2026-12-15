"""Writes labs/data/reference/: the supplied runs and the reference results of the safety nets.

    uv run python _tools/make_reference.py [name ...]

Every supplied run comes from the course simulator (servelab) with a fixed seed and is marked synthetic.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

LABS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LABS))
import servelab as S  # noqa: E402

REF = LABS / "data" / "reference"
REF.mkdir(parents=True, exist_ok=True)
MAKERS = {}


def maker(fn):
    MAKERS[fn.__name__] = fn
    return fn


def put(name, obj):
    (REF / f"{name}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


def put_csv(name, rows):
    with open(REF / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


@maker
def d1_1():
    m = S.models()["qwen3-8b"]
    ridge = 121e12 * S.CAL["compute_eff"] / (300e9 * S.CAL["mem_eff"])
    ops, b = S.flops_per_token(m), S.weight_bytes(m)
    batch = 1
    while batch * ops / b < ridge:
        batch += 1
    put("d1_1", {"ridge": ridge, "batch_at_ridge": batch, "synthetic": False})


@maker
def d1_2():
    m = S.models()["qwen3-8b"]
    free = 24e9 * 0.90 - S.weight_bytes(m) - 1.5 * 2**30
    kvt = S.kv_bytes_per_token(m)
    put("d1_2", {"cache_bytes": free, "predicted": {L: free / (L * kvt) for L in (2000, 4000, 8000)}})


@maker
def d1_3():
    import pandas as pd
    cfg = S.Config.load("baseline")
    parts = []
    for users in (2, 8, 24):
        t = pd.DataFrame(S.run_closed(cfg, users, n_requests=200, seed=1).table())
        parts.append({"users": users, "queue_s": t.queue_s.mean(), "prefill_s": (t.ttft_s - t.queue_s).mean(),
                      "decode_s": (t.e2e_s - t.ttft_s).mean()})
    put("d1_3", {"parts": parts, "synthetic": True})


@maker
def curve_runs():
    """Lab 1.4: the baseline at six concurrency levels, three repeats each, raw rows (synthetic)."""
    cfg = S.Config.load("baseline")
    rows = []
    for users in (1, 2, 4, 8, 12, 16):
        for rep in (1, 2, 3):
            run = S.run_closed(cfg, users, n_requests=max(160, users * 14), seed=100 + rep)
            for x in run.table():
                rows.append({"users": users, "repeat": rep, **{k: x[k] for k in (
                    "id", "lang", "kind", "arrival", "prompt_tokens", "out_tokens", "queue_s", "ttft_s", "tpot_s", "e2e_s", "met")},
                    "end": round(x["arrival"] + x["e2e_s"], 3)})
    put_csv("curve_runs", rows)


@maker
def d1_4():
    cfg = S.Config.load("baseline")
    rows = []
    for rep in (1, 2, 3):
        run = S.run_closed(cfg, 6, n_requests=160, seed=200 + rep)  # as the supplied levels and the full-size lab
        for x in run.table():
            rows.append({"users": 6, "repeat": rep, **x, "end": x["arrival"] + x["e2e_s"]})
    put("d1_4", {"own_rows": rows, "synthetic": True})


@maker
def d2_1():
    q_cfg = S.Config.load("fault_queueing")
    rows = []
    for cap in (2, 4, 6, 8, 12):
        s = S.run_closed(q_cfg.but(max_num_seqs=cap), 6, n_requests=140, seed=1).summary()
        rows.append({"cap": cap, **{k: s[k] for k in ("throughput_rps", "goodput_rps", "attainment", "ttft_p90", "tpot_p90", "preemptions")}})
    put("d2_1", {"caps": rows, "synthetic": True})


@maker
def d2_2():
    import pandas as pd
    cfg = S.Config.load("fault_interference")
    pool = S.mixed_pool(share_docs=0.35, n=400, seed=1)
    rows = []
    for b in ("off", 512, 1024, 2048):
        c = cfg if b == "off" else cfg.but(enable_chunked_prefill=True, max_num_batched_tokens=b)
        run = S.run_closed(c, 5, pool=pool, n_requests=180, seed=1)
        t = pd.DataFrame(run.table())
        t["stall_s"] = [r.max_gap for r in run.rows]
        ch, d = t[t.kind == "chat"], t[t.kind == "doc"]
        rows.append({"budget": b, "attainment": run.summary()["attainment"], "chat_tpot_p90": round(ch.tpot_s.quantile(.9), 3),
                     "chat_stall_p90": round(ch.stall_s.quantile(.9), 3), "doc_ttft_p90": round(d.ttft_s.quantile(.9), 3)})
    put("d2_2", {"rows": rows, "synthetic": True})


@maker
def d2_3():
    put("d2_3", {"decision": {"design": "one base model with three adapters", "max_loras": 3, "max_lora_rank": 16,
                              "sar_per_hour": 4.10,
                              "revisit_when": "a fourth tenant joins (one more slot) or a tenant needs an adapter above rank 16"}})


@maker
def d2_4():
    put("d2_4", {"k_limit": 7, "settings": {"structured": "overlap", "mask_backend": "precomputed",
                                            "schema_mode": "per_tenant", "grammar_cache": True,
                                            "json_style": "compact", "action_max_tokens": 96}})


def _peak(seconds=300):
    start, _ = S.peak_window()
    return S.read_trace(start=start, end=start + seconds)


@maker
def d3_1():
    base, peak, runs = S.Config.load("tuned_day2").but(max_num_seqs=32), _peak(), []
    for wd in ("bf16", "fp8", "int4"):
        s = S.run_open(base.but(weight_dtype=wd), peak, seed=1).summary()
        runs.append({"weights": wd, **{k: s[k] for k in ("throughput_rps", "goodput_rps", "attainment", "ttft_p90", "tpot_p90")}})
    f8, i4 = base.but(weight_dtype="fp8"), base.but(weight_dtype="int4")
    crossover = next(n for n in range(1, 2049) if S.step_time(i4, n, n * n // 2, 0, 0) > S.step_time(f8, n, n * n // 2, 0, 0))
    put("d3_1", {"runs": runs, "crossover": crossover, "synthetic": True})


@maker
def d3_2():
    w8, peak, gain = S.Config.load("tuned_day2").but(weight_dtype="fp8", max_num_seqs=32), _peak(), []
    for kv in ("bf16", "fp8"):
        run = S.run_open(w8.but(kv_cache_dtype=kv), peak, seed=1)
        s, g = run.summary(), S.engine_signature(run)
        gain.append({"cache": kv, "running": g["running"], "waiting": g["waiting"], "kv_cache_usage": g["kv_cache_usage"],
                     "goodput_rps": s["goodput_rps"], "attainment": s["attainment"], "ttft_p90": s["ttft_p90"]})
    put("d3_2", {"gain": gain, "synthetic": True})


@maker
def d3_3():
    k = 3
    off = S.Config.load("tuned_day2").but(weight_dtype="fp8", kv_cache_dtype="fp8")
    pool = S.peak_requests(seed=0)
    run = S.simulate(off.but(max_num_seqs=8, speculative_model="qwen3-0.6b", num_speculative_tokens=k),
                     users=4, pool=pool, n_requests=120, seed=1)
    measured = {}
    for lang in ("ar", "en"):
        rs = [r for r in run.all if r.lang == lang]
        measured[lang] = round(1 + sum(r.spec_accepted for r in rs) / (sum(r.spec_proposed for r in rs) / k), 2)
    rows = []
    for users in (4, 64):
        for name, cfg in (("off", off), ("on", off.but(speculative_model="qwen3-0.6b", num_speculative_tokens=k))):
            cfg = cfg.but(max_num_seqs=max(8, users))
            s = S.simulate(cfg, users=users, pool=pool, n_requests=max(120, users * 5), seed=1).summary()
            rows.append({"users": users, "speculation": name, "tpot_p50": s["tpot_p50"], "tpot_p90": s["tpot_p90"],
                         "ttft_p90": s["ttft_p90"], "goodput_rps": s["goodput_rps"], "attainment": s["attainment"],
                         "cache_blocks": S.cache_blocks(cfg)})
    put("d3_3", {"measured": measured, "rows": rows, "synthetic": True})


@maker
def d3_4():
    import math
    import json as _json
    prices = _json.loads((LABS / "data" / "prices.json").read_text(encoding="utf-8"))
    sar_h = {"L4": prices["l4_hour"] + prices["node_overhead_hour"], "L40S": prices["l40s_hour"] + prices["node_overhead_hour"]}
    base = S.Config.load("tuned_day2")
    servable = [("L4", "bf16"), ("L4", "fp8"), ("L40S", "bf16"), ("L40S", "fp8")]
    decode, plan = {}, {}
    for card, w in servable:
        cfg = base.but(accelerator=card, weight_dtype=w, kv_cache_dtype=w)
        max_seqs = S.cache_blocks(cfg) // math.ceil(2180 / 16)
        best = (0, 0.0, 0.0)
        for b in range(1, max_seqs + 1):
            st = S.step_time(cfg, 0, 0, b * 2180, b)
            if st > 0.10:
                break
            best = (b, st, b / st)
        decode[f"{card} {w}"] = list(best)
        pf = 2048 / S.step_time(cfg, 2048, 2048 * 1024, 0, 0)
        rps = 1 / (680 / pf + 163 / best[2])
        n = math.ceil(3 * 7656 / 3600 / (0.8 * rps))
        plan[f"{card} {w}"] = {"cards": n, "sar_h": round(n * sar_h[card], 2), "cards_with_spare": n + 1,
                               "sar_h_with_spare": round((n + 1) * sar_h[card], 2)}
    put("d3_4", {"servable": servable, "decode": decode, "plan": plan,
                 "decision": {"card": "L4", "weights": "fp8", "cards": plan["L4 fp8"]["cards_with_spare"],
                              "why": "with one spare card, L4s cost less per hour than two L40S; without a spare, one L40S is cheapest"}})


@maker
def d4_3():
    import pandas as pd
    cfg = S.Config.load("tuned_day2").but(weight_dtype="fp8", kv_cache_dtype="fp8", max_num_seqs=32)

    def table(c, speed):
        run = S.run_open(c, S.peak_slice(120, speed=speed), seed=1)
        return run, pd.DataFrame(run.table())
    run, t = table(cfg, 1.15)
    log = pd.DataFrame(run.engine_log())
    log = log[(log.t >= run.t0) & (log.t <= run.t1)]
    dt = log.t.diff().shift(-1).fillna(0)
    L = float(((log.running + log.waiting) * dt).sum() / dt.sum())
    lam_w = len(t) / (run.t1 - run.t0) * float(t.e2e_s.mean())
    bins, labels = [0, 100, 300, 10_000], ["under 100", "100 to 299", "300 and over"]
    by_len = {}
    for name, c in (("fcfs", cfg), ("shortest first", cfg.but(scheduling_policy="short_first"))):
        _, tt = table(c, 1.3)
        g = tt.groupby(pd.cut(tt.out_tokens, bins, right=False, labels=labels), observed=True).queue_s.mean()
        by_len[name] = {str(k): round(float(v), 3) for k, v in g.items()}
    put("d4_3", {"littles": [round(L, 3), round(lam_w, 3)], "by_len": by_len, "synthetic": True,
                 "policy": {"order": "shortest predicted answer first", "aging_s": 4,
                            "why": "keeps attainment near 0.9 at 30% over today's peak while no request waits more than about 4.5 s",
                            "back_to_fcfs_when": "load stays well below the knee, where the queue is empty and order does not matter, "
                                                 "or when the predictor's error grows beyond what the gain survives"}})


@maker
def d4_4():
    put("d4_4", {"decision": {"design": "TP over two cards",
                              "measured_condition": "the node's all-reduce time stays near 30 µs; above about 100 µs, two replicas or PP",
                              "costs": "one engine: a card failure stops both; the router of Lab 4.2 has one target",
                              "why": "more cache and half the weight reads per card for the same batch: lower TPOT, and the busy evening meets the objective"}})


@maker
def d4_1():
    """The supplied runs of Lab 4.1: two cards together against one prefill and one decode card."""
    cfg = S.Config.load("tuned_day2").but(weight_dtype="fp8", kv_cache_dtype="fp8", max_num_seqs=32)
    pool = S.mixed_pool(share_docs=0.5, n=400, seed=1)
    for name, kw in (("together", dict(replicas=2)), ("split", dict(disagg=(1, 1)))):
        run = S.simulate(cfg, users=32, pool=pool, n_requests=256, seed=1, **kw)
        put_csv(f"d4_1_{name}", run.table())


if __name__ == "__main__":
    names = sys.argv[1:] or list(MAKERS)
    for n in names:
        MAKERS[n]()
        print("wrote", n)
