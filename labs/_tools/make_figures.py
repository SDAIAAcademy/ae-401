"""Draws the charts of the decks into assets/ from the supplied runs and the course simulator.

    uv run python _tools/make_figures.py [name ...]

Every chart is drawn from data in labs/data/ or from a simulator run with a fixed seed.
"""
from __future__ import annotations

import sys
from pathlib import Path

LABS = Path(__file__).resolve().parents[1]
ASSETS = LABS.parent / "assets"
sys.path.insert(0, str(LABS))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import servelab as S  # noqa: E402

plt.rcParams.update({"figure.figsize": (8, 4.2), "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .3, "font.size": 12, "svg.fonttype": "none",
                     "font.family": "sans-serif"})
TEAL, CORAL, NAVY, PURPLE = "#0f8b8d", "#e4572e", "#1d2b53", "#7d5ba6"
FIGS = {}


def fig(fn):
    FIGS[fn.__name__] = fn
    return fn


def save(f, name):
    ASSETS.mkdir(exist_ok=True)
    f.savefig(ASSETS / f"{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(f)
    print("wrote", name)


def per_run(df):
    out = []
    for (u, rep), x in df.groupby(["users", "repeat"]):
        dur = x.end.max() - x.arrival.min()
        out.append({"users": u, "repeat": rep, "goodput": x.met.sum() / dur, "throughput": len(x) / dur})
    return pd.DataFrame(out).groupby("users").agg(["mean", "std"])


@fig
def d1_baseline_curve():
    sup = pd.read_csv(LABS / "data" / "reference" / "curve_runs.csv")
    own = pd.DataFrame(S.reference("d1_4")["own_rows"])
    allr = pd.concat([sup, own[sup.columns.intersection(own.columns)]])
    lv = per_run(allr)
    f, ax = plt.subplots()
    ax.errorbar(lv.index, lv[("throughput", "mean")], yerr=lv[("throughput", "std")], marker="o", c=NAVY, capsize=3, label="throughput")
    ax.errorbar(lv.index, lv[("goodput", "mean")], yerr=lv[("goodput", "std")], marker="o", c=CORAL, capsize=3, label="goodput")
    ax.set(xlabel="concurrent users", ylabel="requests per second")
    ax.legend(frameon=False)
    save(f, "d1-baseline-curve")


@fig
def d4_queue_knee():
    cfg = S.Config.load("tuned_day2").but(weight_dtype="fp8", kv_cache_dtype="fp8", max_num_seqs=32)
    speeds, q90, t90 = [0.8, 0.9, 1.0, 1.1, 1.15, 1.2, 1.25, 1.3], [], []
    for sp in speeds:
        run = S.run_open(cfg, S.peak_slice(120, speed=sp), seed=1)
        t = pd.DataFrame(run.table())
        q90.append(t.queue_s.quantile(.9))
        t90.append(t.ttft_s.quantile(.9))
    base_rps = len(S.peak_slice(120)) / 120  # the two minutes that are replayed
    xs = [sp * base_rps for sp in speeds]
    f, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(xs, q90, marker="o", c=NAVY, label="waiting before admission, 90th percentile")
    ax.plot(xs, t90, marker="s", c=TEAL, label="time to first token, 90th percentile")
    ax.axhline(S.objectives()["ttft_s"], c=CORAL, ls="--", lw=1.2, label="objective: 2.0 s")
    ax.set(xlabel="arrival rate, requests per second (one L4, cap 32)", ylabel="seconds")
    ax.legend(frameon=False, loc="upper left")
    save(f, "d4-queue-knee")


if __name__ == "__main__":
    for n in sys.argv[1:] or list(FIGS):
        FIGS[n.replace("-", "_")]()
