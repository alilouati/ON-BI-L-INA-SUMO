"""ON-BI-L-INA on the corridor N1 of MA-BI-L-INA: one online immune network per intersection.

Each agent starts from its network designed by the multi-agent bi-level design (results/paperB,
selected design seed 1, which uses no communication) and learns online from its own reward. The
fluidity of agent i counts the halting vehicles on its incoming lanes; its throughput counts the
vehicles it discharges into its outgoing links.

    python onbilina/corridor.py --procs 4 --seeds 10
"""
import argparse, csv, json, os, sys, time, traceback
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from manet.env import MultiEnv, APPROACHES
from manet.scenarios import ALL as MA_ALL, MAScenario, uniform
from manet.immune import load_pools
from manet.controllers import StrategyCtrl as MAStrategy
from bilina.strategies import library, LIB_NAMES
from onbilina.online import OnlineINA, OnlineParams
try:
    import libsumo as traci
except ImportError:
    import traci

OUT = ROOT / "results" / "paperC"
CSV = OUT / os.environ.get("CORR_CSV", "eval_corridor.csv")
H = 3600


class Meter:
    """Per-agent online measurements (what local detectors would give): halting integral on incoming
    lanes and vehicles discharged into outgoing links."""
    def __init__(self, env):
        self.env = env
        for ag in env.agents.values():
            ag.halt_int, ag.n_arrived, ag._seen = 0.0, 0, set()
            ag.out_lanes = [ag.real(f"{a}_out_{l}") for a in APPROACHES for l in (0, 1)]
            ag.in_lanes = [f"{a}_in_{l}" for a in APPROACHES for l in (0, 1)]

    def __call__(self, env):
        for ag in env.agents.values():
            ag.halt_int += sum(ag.lane_halting(l) for l in ag.in_lanes)
            cur = set()
            for l in ag.out_lanes:
                cur.update(traci.lane.getLastStepVehicleIDs(l))
            ag.n_arrived += len(cur - ag._seen); ag._seen = cur


def pools_design():
    pools = load_pools(stats=ROOT / "results" / "paperB" / "rl_stats.json")
    d = json.loads((ROOT / "results" / "paperB" / "design_mabilina_s1.json").read_text())["design"]
    return pools, d


def make_factory(name, sc, seed):
    pools, d = pools_design()
    if name == "ACT90":
        f = lambda J, env: MAStrategy(library()[LIB_NAMES.index("ACT90")])
    else:
        prm = {"MA-BI-L-INA": dict(learn_weights=False, clonal=False), "ON-MA-BI-L-INA": {},
               "ON-MA-weights": dict(clonal=False), "ON-MA-clonal": dict(learn_weights=False)}[name]
        def f(J, env):
            c = OnlineINA(sc.period, OnlineParams(**prm), seed=seed * 10 + int(J[-1]), name=name)
            p = pools[J]
            c.pool_override = {"QL": p["QL"], "QD": p["QD"], "P": p["P"], "strategy": p["strategy"], "theta2": p["theta2"],
                               "default": p["default"], "R": p["R"], "Pen": p["Pen"], "NB": p["NB"]}
            c.design_override = {"net": {"sigma": d[J]["sigma"], "A": d[J]["A"]}, "default": p["default"]}
            return c
    f.name = name
    return f


def scenarios():
    S = {k: MA_ALL[k] for k in ("S1", "S3", "S5", "S6")}
    # corridor unseen: detector fault on the middle intersection (both detectors of its north approach)
    S["CU4"] = MAScenario("CU4", "N1", 4 * H, uniform("N1", 900), 0)
    return S


FAULTS = {"CU4": (H, "J01", ("A1_in_0", "A1_in_1"))}


def job(a):
    name, sn, seed = a
    sc = scenarios()[sn]
    try:
        env = MultiEnv(sc, seed=seed, workdir=f"/tmp/corrC/{os.getpid()}")
        t0 = time.time(); env.start()
        meter = Meter(env)
        fac = make_factory(name, sc, seed)
        ctrls = {J: fac(J, env) for J in env.agents}
        for J, c in ctrls.items(): c.reset(env.agents[J])
        fault = FAULTS.get(sn)
        def hook(e):
            meter(e)
            if fault and e.t == fault[0]:
                e.agents[fault[1]].failed.update(fault[2])
        env.run(ctrls, hook); env.close()
        m = env.metrics(); m["controller"] = name; m["wall_s"] = round(time.time() - t0, 1)
        on = {J: c.summary() for J, c in ctrls.items() if hasattr(c, "summary")}
        m["online"] = json.dumps({J: {k: v for k, v in o.items() if k != "repertoire"} for J, o in on.items()})
        return m
    except Exception:
        print("FAILED", name, sn, seed, traceback.format_exc()[-400:], flush=True)
        try: traci.close()
        except Exception: pass
        return None


FIELDS = ["scenario", "seed", "controller", "generated", "entered", "finished", "delay_per_generated_veh", "avg_delay",
          "avg_travel_time", "avg_stops", "avg_queue", "teleports", "switches", "wall_s", "online"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=4); ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--only", default=""); ap.add_argument("--scen", default="")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    done = set()
    if CSV.exists():
        with open(CSV) as f:
            for r in csv.DictReader(f): done.add((r["controller"], r["scenario"], int(r["seed"])))
    ctrls = a.only.split(",") if a.only else ["ACT90", "MA-BI-L-INA", "ON-MA-BI-L-INA", "ON-MA-weights", "ON-MA-clonal"]
    scen = a.scen.split(",") if a.scen else list(scenarios())
    jobs = [(c, s, 100 + k) for k in range(a.seeds) for s in scen for c in ctrls if (c, s, 100 + k) not in done]
    print(len(jobs), "corridor runs", flush=True)
    with Pool(a.procs) as P:
        for m in P.imap_unordered(job, jobs):
            if m is None: continue
            new = not CSV.exists()
            with open(CSV, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
                if new: w.writeheader()
                w.writerow(m)


if __name__ == "__main__":
    main()
