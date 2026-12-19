"""Final tables for Paper C (v2 learner). Writes results/paperC/tables_v2.md and LaTeX tables to results/paperC/tex/."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "results" / "paperC"; TEX = OUT / "tex"; TEX.mkdir(exist_ok=True)
REF, ON, M = "BI-L-INA", "ON-BI-L-INA", "delay_per_generated_veh"
ORDER = ["R-S1", "R-S2", "R-S3", "R-S4", "R-S5", "R-S6", "R-S7", "U1", "U2", "U3", "U4", "U8", "U5", "U6", "U7",
         "F1", "F2", "F3", "L1", "L2", "L6", "L3", "L4", "L5"]


def rd(*fs):
    return pd.concat([pd.read_csv(OUT / f) for f in fs if (OUT / f).exists()]).drop_duplicates(["controller", "scenario", "seed"], keep="last")


def test(a, b):
    both = pd.concat([a, b], axis=1).dropna()
    if len(both) < 5: return np.nan, np.nan
    ch = 100 * (both.iloc[:, 0].mean() / both.iloc[:, 1].mean() - 1)
    p = stats.wilcoxon(both.iloc[:, 0], both.iloc[:, 1]).pvalue if (both.iloc[:, 0] != both.iloc[:, 1]).any() else 1.0
    return ch, p


def fmt(ch, p):
    return "" if np.isnan(ch) else f"{ch:+.1f}{'*' if p < 0.05 else ''}"


def main():
    base = rd("eval.csv", "eval_online.csv", "eval_drl.csv", "eval_drl2.csv", "eval_drl3.csv", "eval_light.csv")
    base = base[base.controller != ON]
    base = base[~base.controller.isin(["ON-nodanger", "ON-weights"])]
    v1 = rd("eval_online.csv", "eval_light.csv"); v1 = v1[v1.controller == ON].assign(controller="ON-v1")
    v2 = rd("eval_v2.csv")
    d = pd.concat([base, v1, v2]); d = d[d.scenario.isin(ORDER)]
    P = d.pivot_table(index=["scenario", "seed"], columns="controller", values=M)
    fr = rd("eval_v2_fresh.csv", "eval_v2_fresh2.csv"); F = fr.pivot_table(index=["scenario", "seed"], columns="controller", values=M)
    main_cols = [REF, ON, "INA-online", "ACT90", "FX(240)", "MaxPressure", "GP", "DQN-online", "Meta-FRAP"]
    short = {REF: "Frozen", ON: "ON", "INA-online": "INA-on", "ACT90": "ACT90", "FX(240)": "FX", "MaxPressure": "MP", "GP": "GP",
             "DQN-online": "DQN-on", "Meta-FRAP": "M-FRAP"}
    md = ["| scen | " + " | ".join(short[c] for c in main_cols) + " | ON vs frozen % (test) | ON v1 % | ON vs frozen % (fresh) |", "|---" * (len(main_cols) + 4) + "|"]
    tex = []; summ = {"test": [0, 0, 0], "fresh": [0, 0, 0]}
    for sc in ORDER:
        g = P.loc[sc]; means = {c: g[c].mean() for c in main_cols if c in g}
        best = min(means, key=means.get)
        ch, p = test(g[ON], g[REF]); ch1, p1 = test(g["ON-v1"], g[REF])
        gf = F.loc[sc]; chf, pf = test(gf[ON], gf[REF])
        for k, (c_, p_) in (("test", (ch, p)), ("fresh", (chf, pf))):
            summ[k][0 if (p_ < .05 and c_ < 0) else 2 if (p_ < .05 and c_ > 0) else 1] += 1
        md.append(f"| {sc} | " + " | ".join(f"{means[c]:.0f}" + ("**" if c == best else "") for c in main_cols) + f" | {fmt(ch,p)} | {fmt(ch1,p1)} | {fmt(chf,pf)} |")
        cells = [("\\textbf{%.0f}" if c == best else "%.0f") % means[c] for c in main_cols]
        tex.append(f"{sc} & " + " & ".join(cells) + f" & {fmt(ch,p)} & {fmt(chf,pf)} \\\\")
    full = P[main_cols].dropna(); R = full.rank(axis=1).mean().sort_values()
    fp = stats.friedmanchisquare(*[full[c] for c in full.columns]).pvalue
    md += ["", f"Win/tie/loss vs frozen (p<0.05): test {summ['test']}, fresh {summ['fresh']}",
           f"Mean rank ({len(full)} rows): " + ", ".join(f"{k} {v:.2f}" for k, v in R.items()) + f"; Friedman p={fp:.1e}"]
    # saturated-only ranks with all DRL
    sat = P.loc[ORDER[:18]].dropna(); Rs = sat.drop(columns=["ON-v1"], errors="ignore").rank(axis=1).mean().sort_values()
    md.append(f"Saturated 18 scen rank ({len(sat)} rows, all methods): " + ", ".join(f"{k} {v:.2f}" for k, v in Rs.items()))
    Lr = P.loc[ORDER[18:]][main_cols].dropna().rank(axis=1).mean().sort_values()
    md.append(f"Light 6 scen rank: " + ", ".join(f"{k} {v:.2f}" for k, v in Lr.items()))
    (TEX / "tab_main.tex").write_text("\n".join(tex) + "\n")
    (TEX / "ranks.txt").write_text("\n".join(f"{short.get(k,k)} & {v:.2f}" for k, v in R.items()))
    # DRL table (saturated only): DQN, DQN-online, FRAP-online, Meta-FRAP
    drl = ["DQN", "DQN-online", "FRAP-online", "Meta-FRAP"]; tx = []
    md += ["", "| scen | frozen | " + " | ".join(drl) + " |", "|---" * 6 + "|"]
    for sc in ORDER:
        g = P.loc[sc]; row = [f"{g[REF].mean():.0f}"] + [f"{g[c].mean():.0f}" if c in g and g[c].notna().any() else "--" for c in drl]
        md.append(f"| {sc} | " + " | ".join(row) + " |"); tx.append(f"{sc} & " + " & ".join(row) + " \\\\")
    (TEX / "tab_drl.tex").write_text("\n".join(tx) + "\n")
    # ablations: v1 ablations (10 seeds, saturated) and v2 nodanger
    ab = rd("eval_ablation.csv"); ab2 = rd("eval_v2_abl.csv").assign(controller="ON-nodanger-v2")
    A = pd.concat([ab, ab2, v1, v2, base[base.controller == REF]]); A = A[A.scenario.isin(ORDER)]
    PA = A.pivot_table(index=["scenario", "seed"], columns="controller", values=M)
    abl = ["ON-weights", "ON-clonal", "ON-random", "ON-lam1", "ON-noprotect", "ON-unsafe", "ON-nodanger", "ON-nodanger-v2"]
    md += ["", "Ablations: change % vs frozen on common seeds", "| scen | ON v2 | " + " | ".join(abl) + " |", "|---" * (len(abl) + 2) + "|"]
    ta = []
    for sc in ORDER:
        g = PA.loc[sc]; seeds = g[abl[-1]].dropna().index if abl[-1] in g else g.index
        row = [fmt(*test(g[ON].loc[seeds], g[REF].loc[seeds]))]
        for c in abl:
            row.append(fmt(*test(g[c], g[REF])) if c in g and g[c].notna().sum() >= 5 else "--")
        md.append(f"| {sc} | " + " | ".join(row) + " |"); ta.append(f"{sc} & " + " & ".join(row) + " \\\\")
    (TEX / "tab_abl.tex").write_text("\n".join(ta) + "\n")
    # online activity
    md += ["", "Online activity v2 (mean per run): clone events, matured, final K"]
    act = []
    for sc in ORDER:
        o = v2[v2.scenario == sc].online.map(json.loads)
        ce, ma, k = o.map(lambda x: x.get("n_clone_events", 0)).mean(), o.map(lambda x: x.get("n_matured", 0)).mean(), o.map(lambda x: x.get("K_final", 0)).mean()
        md.append(f"{sc}: {ce:.1f} {ma:.1f} {k:.1f}"); act.append(f"{sc} & {ce:.1f} & {ma:.1f} & {k:.1f} \\\\")
    (TEX / "tab_act.tex").write_text("\n".join(act) + "\n")
    # corridor
    c1 = rd("eval_corridor.csv"); c1 = c1[c1.controller != "ON-MA-BI-L-INA"]; c2 = rd("eval_corridor_v2.csv")
    C = pd.concat([c1, c2]).pivot_table(index=["scenario", "seed"], columns="controller", values=M)
    md += ["", "Corridor", "| scen | frozen MA | ON-MA v2 | % | ACT90 | ON-MA-weights | ON-MA-clonal |"]
    tc = []
    for sc in sorted(C.index.get_level_values(0).unique()):
        g = C.loc[sc]; ch, p = test(g["ON-MA-BI-L-INA"], g["MA-BI-L-INA"])
        row = [f"{g[c].mean():.0f}" for c in ("MA-BI-L-INA", "ON-MA-BI-L-INA")] + [fmt(ch, p)] + [f"{g[c].mean():.0f}" for c in ("ACT90",)] + \
              [fmt(*test(g[c], g["MA-BI-L-INA"])) for c in ("ON-MA-weights", "ON-MA-clonal")]
        md.append(f"| {sc} | " + " | ".join(row) + " |"); tc.append(f"{sc} & " + " & ".join(row) + " \\\\")
    (TEX / "tab_corr.tex").write_text("\n".join(tc) + "\n")
    txt = "\n".join(md); (OUT / "tables_v2.md").write_text(txt + "\n"); print(txt)


if __name__ == "__main__":
    main()
