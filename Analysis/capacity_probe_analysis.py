"""
Analysis/capacity_probe_analysis.py — scores the capacity probe.
================================================================
Reads results/csv/claim_grade/capacity_probe.csv, finds the smallest sufficient width per
teacher, checks predictions C1-C3 of docs/CAPACITY_PROBE_PREREGISTRATION.md, prints the
verdict for each cell and writes figures/capacity_probe.png.

    python -m Analysis.capacity_probe_analysis
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from Training.capacity_probe import CONFIG
from Training.trainer_common import parse_config_file

PC = parse_config_file(CONFIG)
LABEL = {"ppo_exp1": "Full observation", "p2_strict_sym": "No position or distance",
         "p2_alias_sym": "Also no region", "p2_proxnoise_sym": "Noisy sensors",
         "p2_flicker07_sym": "Flicker p = 0.7"}
N_SEEDS = 10
NEVER = np.inf


def load(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if set(df.stage) != {"claim"}:
        raise ValueError(f"{path} contains non-claim rows; gate runs are never evidence")
    want = {(c, s, t, w) for c in PC["cells"] for s in range(N_SEEDS)
            for t in ("policy", "value", "shuffled") for w in PC["widths"]}
    have = list(zip(df.cell, df.seed, df.target, df.width))
    if len(have) != len(set(have)) or set(have) != want:
        raise ValueError(f"incomplete or duplicated: {len(want - set(have)) // 30} teachers missing")
    return df


def smallest_width(g: pd.DataFrame, target: str) -> float:
    """Smallest width from which EVERY larger width also passes (no lucky single width)."""
    g = g[g.target == target].sort_values("width", ascending=False)
    if target == "policy":
        ok = g.success >= PC["success_ratio"] * g.teacher_success
    else:
        ok = g.score >= PC["fit_threshold"]
    best = NEVER
    for w, good in zip(g.width, ok):
        if not good:
            break
        best = float(w)
    return best


def widths(df: pd.DataFrame) -> pd.DataFrame:
    rows = [dict(cell=c, seed=s, teacher=g.teacher_success.iloc[0],
                 **{t: smallest_width(g, t) for t in ("policy", "value", "shuffled")})
            for (c, s), g in df.groupby(["cell", "seed"], sort=False)]
    return pd.DataFrame(rows)


def verdict(g: pd.DataFrame) -> str:
    """Pre-registered rule (section 4) for one cell, one row per seed."""
    if not (g.shuffled > PC["easy_width"]).all():
        return "probe not calibrated"
    if (g.policy <= PC["easy_width"]).sum() >= 9:
        return "policy easy: S absent"
    if (g.policy > PC["hard_width"]).sum() >= 9:
        return "policy hard: S present"
    return "intermediate"


def fmt(w: float) -> str:
    return "never" if np.isinf(w) else str(int(w))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default="results/csv/claim_grade/capacity_probe.csv")
    p.add_argument("--fig", default="figures/capacity_probe.png")
    a = p.parse_args()
    df = load(a.csv)
    w = widths(df)
    print("Smallest sufficient width, median [min, max] over seeds (0 = linear)")
    for c, g in w.groupby("cell", sort=False):
        cols = "  ".join(f"{t}: {fmt(np.median(g[t]))} [{fmt(g[t].min())}, {fmt(g[t].max())}]"
                         for t in ("policy", "value", "shuffled"))
        print(f"{LABEL[c]:26s} {cols}  -> {verdict(g)}")
    for name, ok in check(w).items():
        print(f"{'HELD  ' if ok else 'MISSED'} {name}")
    plot(df, Path(a.fig))


def check(w: pd.DataFrame) -> dict[str, bool]:
    by = [g for _, g in w.groupby("cell")]
    return {"C1 (policy easy in every cell)": all(verdict(g) == "policy easy: S absent" for g in by),
            "C2 (policy needs no more width than value, deterministic cells)":
                all((g.policy <= g.value).sum() >= 9 for c, g in w.groupby("cell")
                    if c in PC["ordering_cells"]),
            "C3 (probe calibrated: shuffled target needs > easy width)":
                bool((w.shuffled > PC["easy_width"]).all())}


def plot(df: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cells = PC["cells"]
    fig, axes = plt.subplots(1, len(cells), figsize=(12.5, 2.9), sharey=True)
    x = np.arange(len(PC["widths"]))
    styles = {"policy": ("#1f77b4", "o", "Policy (action agreement)"),
              "value": ("#ff7f0e", "s", "Value (R²)"),
              "shuffled": ("0.5", "D", "Shuffled actions")}
    for ax, c in zip(axes, cells):
        for t, (color, m, lab) in styles.items():
            v = df[(df.cell == c) & (df.target == t)].pivot(index="seed", columns="width", values="score")
            ax.plot(x, v.median(), color=color, marker=m, ms=4, label=lab)
            ax.fill_between(x, v.min(), v.max(), color=color, alpha=0.18, lw=0)
        ax.axhline(PC["fit_threshold"], color="0.3", ls=":", lw=1)
        ax.set(title=LABEL[c], xticks=x, ylim=(0, 1.03), xlabel="Hidden units")
        ax.set_xticklabels([str(k) for k in PC["widths"]], fontsize=7)
        ax.title.set_fontsize(9)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Fit of the copy\n(median, range over seeds)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.98))
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")


if __name__ == "__main__":
    main()
