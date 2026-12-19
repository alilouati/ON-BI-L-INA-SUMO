"""Paper C test protocol: every controller on every long scenario, test seeds 100..129 (never used in tuning).
One CSV row per run, appended and closed per row (resumable).

    python onbilina/evaluate.py --procs 4 --seeds 30 [--only CTRL,...] [--scen R-S1,...]
"""
import argparse, csv, json, os, sys, time, traceback
from multiprocessing import Pool
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from onbilina.longscen import all_scenarios
from onbilina.run import run_long, StrategyCtrl
from onbilina.online import OnlineINA, OnlineParams, lib_specs

OUT = ROOT / "results" / "paperC"
CSV = OUT / "eval.csv"
LOGS = OUT / "logs"
DELTA = json.loads((ROOT / "results" / "tuned_delta_scale0.8.json").read_text())

ON = {"ON-BI-L-INA": {}, "ON-weights": dict(clonal=False), "ON-clonal": dict(learn_weights=False),
      "ON-random": dict(start="random"), "ON-lam1": dict(lam=1.0), "ON-noprotect": dict(protect_memory=False),
      "ON-unsafe": dict(safe=False), "ON-nodanger": dict(sensor_danger=False, danger=False), "INA-online": dict(start="full", clonal=False),
      "BI-L-INA": dict(learn_weights=False, clonal=False)}
CONTROLLERS = ["FX(240)", "MaxPressure", "ACT90", "BI-L-INA", "GP", "DQN", "DQN-online", "FRAP-online", "Meta-FRAP",
               "INA-online", "ON-BI-L-INA", "ON-weights", "ON-clonal", "ON-random", "ON-lam1", "ON-noprotect", "ON-unsafe", "ON-nodanger"]


def make(name, sc, seed):
    if name in ON:
        return OnlineINA(sc.period, OnlineParams(**ON[name]), seed=seed, name=name)
    if name == "ACT90": return StrategyCtrl(lib_specs()[16], "ACT90")
    if name == "FX(240)":
        from tsc.controllers.classic import FixedTime
        c = FixedTime((55,) * 4); c.name = name; return c
    if name == "MaxPressure":
        from tsc.controllers.classic import MaxPressure
        c = MaxPressure(DELTA["MaxPressure"]); c.name = name; return c
    if name == "GP":
        from onbilina.gp import GPController
        return GPController(json.loads((ROOT / "results" / "gp" / "gp_seed0.json").read_text())["tree"], name="GP")
    from onbilina import drl_online as D
    if name == "DQN": return D.frozen_agent("DQN", seed)
    if name == "DQN-online": return D.online_agent("DQN", seed)
    if name == "FRAP-online": return D.online_agent("FRAP", seed)
    if name == "Meta-FRAP": return D.online_agent("FRAP", seed, ckpt=ROOT / "results" / "meta" / "metafrap_seed0.pt", name="Meta-FRAP")
    raise KeyError(name)


def job(a):
    name, sn, seed = a
    S = all_scenarios()
    for attempt in range(2):
        try:
            c = make(name, S[sn], seed)
            m = run_long(c, S[sn], seed, workdir=f"/tmp/evalC/{os.getpid()}")
            row = {k: m[k] for k in ("scenario", "seed", "controller", "generated", "entered", "finished", "delay_per_generated_veh",
                                     "avg_delay", "avg_stops", "avg_queue", "switches", "wall_s")}
            row["blocks"] = json.dumps([[b["tag"], b["n"], round(b["delay"], 2)] for b in m["blocks"]])
            row["online"] = json.dumps(m.get("online", {}))
            if hasattr(c, "log") and seed < 103:
                LOGS.mkdir(parents=True, exist_ok=True)
                (LOGS / f"{name}_{sn}_{seed}.json").write_text(json.dumps({"log": c.log, "events": c.events}))
            return row
        except Exception:
            err = traceback.format_exc()
            try:
                from tsc.env import traci; traci.close()
            except Exception:
                pass
    print("FAILED", name, sn, seed, err[-500:], flush=True)
    return None


FIELDS = ["scenario", "seed", "controller", "generated", "entered", "finished", "delay_per_generated_veh", "avg_delay",
          "avg_stops", "avg_queue", "switches", "wall_s", "blocks", "online"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4); ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--only", default=""); ap.add_argument("--scen", default="")
    ap.add_argument("--csv", default="")
    ap.add_argument("--seed0", type=int, default=100)
    a = ap.parse_args()
    global CSV
    if a.csv: CSV = OUT / a.csv
    OUT.mkdir(parents=True, exist_ok=True)
    done = set()
    if CSV.exists():
        with open(CSV) as f:
            for r in csv.DictReader(f): done.add((r["controller"], r["scenario"], int(r["seed"])))
    ctrls = a.only.split(",") if a.only else CONTROLLERS
    scen = a.scen.split(",") if a.scen else list(all_scenarios())
    jobs = [(c, s, a.seed0 + k) for k in range(a.seeds) for s in scen for c in ctrls if (c, s, a.seed0 + k) not in done]
    # long runs first for better load balance
    dur = {k: v.duration for k, v in all_scenarios().items()}
    jobs.sort(key=lambda j: (j[2], -dur[j[1]]))      # seed blocks first: every scenario gets seeds early
    print(len(jobs), "runs to do", flush=True)
    t0 = time.time(); n = 0
    with Pool(a.procs) as P:
        for row in P.imap_unordered(job, jobs):
            n += 1
            if row is None: continue
            new = not CSV.exists()
            with open(CSV, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                if new: w.writeheader()
                w.writerow(row)
            if n % 20 == 0: print(n, "done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
