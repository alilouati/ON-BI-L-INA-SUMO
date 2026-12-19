"""Tables for Paper C: mean delay per generated vehicle per scenario and controller, change vs the frozen network,
paired Wilcoxon tests over common seeds, and mean ranks (Friedman)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "results" / "paperC"
REF = "BI-L-INA"


def load():
    fs = [OUT / f for f in ("eval.csv", "eval_online.csv", "eval_ablation.csv", "eval_drl.csv", "eval_drl2.csv", "eval_drl3.csv", "eval_light.csv") if (OUT / f).exists()]
    d = pd.concat([pd.read_csv(f) for f in fs]).drop_duplicates(["controller", "scenario", "seed"], keep="last")
    return d


def main():
    d = load(); m = "delay_per_generated_veh"
    P = d.pivot_table(index=["scenario", "seed"], columns="controller", values=m)
    lines = ["| scenario | n | " + " | ".join(P.columns) + " |", "|---" * (len(P.columns) + 2) + "|"]
    for sc, g in P.groupby(level=0):
        g = g.dropna(subset=[REF]) if REF in g else g
        cells = []
        for c in P.columns:
            x = g[c].dropna()
            if x.empty: cells.append(""); continue
            s = f"{x.mean():.0f}"
            if c != REF and REF in g:
                both = g[[c, REF]].dropna()
                if len(both) >= 5:
                    ch = 100 * (both[c].mean() / both[REF].mean() - 1)
                    p = stats.wilcoxon(both[c], both[REF]).pvalue if (both[c] != both[REF]).any() else 1.0
                    s += f" ({ch:+.1f}%{'*' if p < 0.05 else ''})"
            cells.append(s)
        lines.append(f"| {sc} | {len(g)} | " + " | ".join(cells) + " |")
    full = P.dropna()
    if len(full):
        R = full.rank(axis=1).mean().sort_values()
        lines += ["", "Mean rank over complete (scenario, seed) rows (" + str(len(full)) + "): " +
                  ", ".join(f"{k} {v:.2f}" for k, v in R.items())]
        if full.shape[1] > 2:
            lines.append(f"Friedman p = {stats.friedmanchisquare(*[full[c] for c in full.columns]).pvalue:.2e}")
    txt = "\n".join(lines); print(txt); (OUT / "tables.md").write_text(txt + "\n")


if __name__ == "__main__":
    main()
