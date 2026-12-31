"""
Analysis/rl_positive_control_analysis.py — scores the memory-gap positive control.
==================================================================================
Reads results/csv/claim_grade/rl_memory_control_passive.csv, prints IQM + 95% stratified
bootstrap CIs, checks predictions P1-P4 of docs/RL_POSITIVE_CONTROL_PREREGISTRATION.md
and writes figures/rl_memory_control.png.

    python -m Analysis.rl_positive_control_analysis
    python -m Analysis.rl_positive_control_analysis --csv <gate csv> --gate   # no figure
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

AGENTS = {"mc_lstm": "LSTM", "mc_ff_k8": "Feedforward, 8 frames", "mc_ff_k4": "Feedforward, 4 frames"}
WINDOW = {"mc_ff_k4": 4, "mc_ff_k8": 8}
RUNGS = (0, 2, 4, 6, 8, 10)
N_SEEDS = 10
LEARNED, CHANCE, FLAT = 0.95, 0.5, 0.05          # thresholds from the pre-registration
REPS = int(os.environ.get("ARCH_ABLATIONS_REPS", "50000"))
BOOTSTRAP_SEED = int(os.environ.get("ARCH_ABLATIONS_BOOTSTRAP_SEED", "20260817"))


def load(path: str | Path, gate: bool = False) -> pd.DataFrame:
    df = pd.read_csv(path)
    if gate:
        return df
    if set(df.stage) != {"claim"}:
        raise ValueError(f"{path} contains non-claim rows; gate runs are never evidence")
    want = {(a, d, s) for a in AGENTS for d in RUNGS for s in range(N_SEEDS)}
    have = list(zip(df.agent, df.gap, df.seed))
    if len(have) != len(set(have)) or set(have) != want:
        raise ValueError(f"incomplete or duplicated: {len(want - set(have))} runs missing, "
                         f"{len(have) - len(set(have))} duplicated")
    return df


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    from rliable import library as rly, metrics
    cells = {(a, d): g.success_rate.to_numpy(float)[:, None] for (a, d), g in df.groupby(["agent", "gap"])}
    np.random.seed(BOOTSTRAP_SEED)
    iqm, ci = rly.get_interval_estimates(cells, lambda x: np.array([metrics.aggregate_iqm(x)]), reps=REPS)
    return pd.DataFrame([dict(agent=k[0], gap=k[1], iqm=iqm[k][0], lo=ci[k][0, 0], hi=ci[k][1, 0],
                              solved=int((v == 1).sum()), n=len(v)) for k, v in cells.items()])


def check_predictions(t: pd.DataFrame) -> dict[str, bool]:
    v = t.set_index(["agent", "gap"]).iqm

    def feedforward(agent: str) -> bool:
        return all(v[agent, d] >= LEARNED if d <= WINDOW[agent] - 1 else v[agent, d] == CHANCE
                   for d in RUNGS)

    p3 = all(v["mc_lstm", d] >= LEARNED for d in RUNGS) and abs(v["mc_lstm", 10] - v["mc_lstm", 0]) < FLAT
    return {"P1 (k=4 breaks between d=2 and d=4)": feedforward("mc_ff_k4"),
            "P2 (k=8 breaks between d=6 and d=8)": feedforward("mc_ff_k8"),
            "P3 (LSTM flat: attribution guard)": bool(p3)}


def verdicts(t: pd.DataFrame) -> dict[tuple[str, int], str]:
    """The pre-registered verdict rule (section 4), applied without discretion."""
    c = t.set_index(["agent", "gap"])
    if any(c.iqm["mc_lstm", d] < LEARNED for d in RUNGS if d >= max(WINDOW.values())):
        return {(a, d): "implementation not capable" for a in WINDOW for d in RUNGS}
    flat = check_predictions(t)["P3 (LSTM flat: attribution guard)"]
    out = {}
    for a, k in WINDOW.items():
        for d in RUNGS:
            if c.iqm[a, d] >= LEARNED:
                v = "cannot test A"
            elif d <= k - 1 or c.iqm["mc_lstm", d] < LEARNED or not flat:
                v = "disqualified"
            else:
                v = "can test A" if c.lo["mc_lstm", d] > c.hi[a, d] else "unresolved"
            out[a, d] = v
    return out


def expected_verdicts() -> dict[tuple[str, int], str]:
    return {(a, d): "cannot test A" if d <= k - 1 else "can test A"
            for a, k in WINDOW.items() for d in RUNGS}


def leaks(df: pd.DataFrame) -> pd.DataFrame:
    """Any seed off 0.5 where the cue is outside the window means the task is broken."""
    ff = df[df.agent.isin(WINDOW)]
    return ff[(ff.gap >= ff.agent.map(WINDOW)) & (ff.success_rate != CHANCE)]


def plot(t: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for (agent, label), color, marker in zip(AGENTS.items(), ("#1f77b4", "#ff7f0e", "#2ca02c"), "osD"):
        g = t[t.agent == agent].sort_values("gap")
        ax.plot(g.gap, g.iqm, color=color, marker=marker, label=label)
        ax.fill_between(g.gap, g.lo, g.hi, color=color, alpha=0.18, lw=0)
    ax.axhline(CHANCE, color="0.5", ls=":", lw=1)
    ax.set(xlabel="Recall gap d (steps between last cue and decision)",
           ylabel="Success rate (IQM, 95% CI)", ylim=(0.4, 1.04), xticks=RUNGS)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1), ncol=3, fontsize=8)
    fig.savefig(out, dpi=300, bbox_inches="tight")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default="results/csv/claim_grade/rl_memory_control_passive.csv")
    p.add_argument("--gate", action="store_true", help="print raw gate rows only; no CIs, no figure")
    p.add_argument("--fig", default="figures/rl_memory_control.png")
    a = p.parse_args()
    df = load(a.csv, a.gate)
    if a.gate:
        print("GATE RUNS: calibration only, never evidence")
        print(df.pivot_table(index="agent", columns="gap", values="success_rate").to_string())
        return
    bad = leaks(df)
    if len(bad):
        raise SystemExit(f"CUE LEAK: feedforward off 0.5 where it cannot know the cue\n{bad}")
    t = aggregate(df)
    print(t.round(3).to_string(index=False))
    for name, ok in check_predictions(t).items():
        print(f"{'HELD  ' if ok else 'MISSED'} {name}")
    got = verdicts(t)
    print(f"{'HELD  ' if got == expected_verdicts() else 'MISSED'} P4 (verdicts)")
    for agent, k in WINDOW.items():
        print(f"  k={k}: " + "; ".join(f"d={d} {got[agent, d]}" for d in RUNGS))
    plot(t, Path(a.fig))


if __name__ == "__main__":
    main()
