"""Pool v2 (strategy antibodies) and fixed-horizon replay table.

1. Pathogen states: the IS 2018 step-1 run (fixed-time on learning scenarios T1-T4), every 30 s,
   with a SUMO state snapshot (same 215 states as v1).
2. Replay table R[k, s]: for every state k and every library strategy s, restore k, run s for
   H seconds and record the eq. (11) cost (0.3 delay + 0.5 queue + 0.2 stops), counting vehicles
   that are waiting to enter. Fixed horizon -> outcomes are comparable across strategies.
3. Pool: condense the states to N antibodies (farthest-point under the eq. (6) distance); each
   antibody's decision is the strategy with the lowest replay cost at its state (this *is* the
   simulation-optimisation step of IS 2018, over the strategy library).
4. RL interconnection statistics (R, P, NB) from one learning pass, as in IS 2018.
"""
import argparse, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scenarios.scenarios import TRAIN, scaled
from tsc.env import TSCEnv, traci
import ina.learn as L
from bilina.strategies import library, run_strategy, LIB_NAMES, FT_INDEX, EPOCH

OUT = ROOT / "results" / "bilina2"


def _replay(args):
    name, recs, scale, seed, workdir, H = args
    L.COUNT_BACKLOG["on"] = True
    sc = scaled(TRAIN[name], scale, name)
    env = TSCEnv(sc, seed=seed, workdir=workdir).start()
    env.sc.duration = 10 ** 6
    rows = []
    for rec in recs:
        row = []
        for strat in library():
            traci.simulation.loadState(rec["state"])
            env.t, env.phase = rec["t"], rec["phase"]
            hook = L.ObjectiveHook()
            run_strategy(env, strat, H, hook)
            row.append(hook.value())
        rows.append(row)
    env.close()
    return rows


def build(scale=0.8, seed=0, H=300, procs=4, workdir="/tmp/pool2"):
    Path(workdir).mkdir(parents=True, exist_ok=True)
    recs = L.collect_pathogens(scale, seed, workdir)
    jobs = []
    by = {}
    for r in recs: by.setdefault(r["scenario"], []).append(r)
    for name, rs in by.items():
        for i in range(0, len(rs), 10):
            jobs.append((name, rs[i:i + 10], scale, seed, workdir, H))
    with Pool(procs) as p:
        res = p.map(_replay, jobs)
    cost, ordered = [], []
    for job, rows in zip(jobs, res):
        cost += rows; ordered += job[1]
    return ordered, np.array(cost)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=16)
    ap.add_argument("--H", type=int, default=300)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    recs, cost = build(H=a.H, procs=a.procs)
    QL = np.array([r["QL"] for r in recs]); QD = np.array([r["QD"] for r in recs]); P = np.array([r["P"] for r in recs])
    np.savez(OUT / "replay_strategies.npz", cost=cost, QL=QL, QD=QD, P=P,
             meta=np.array([f'{r["scenario"]}@{r["t"]}' for r in recs]), names=np.array(LIB_NAMES))
    best = cost.argmin(1)
    print("states:", len(recs), "| best strategy share:",
          {LIB_NAMES[i]: int(c) for i, c in enumerate(np.bincount(best, minlength=len(LIB_NAMES))) if c})
    print("mean cost per strategy:", dict(zip(LIB_NAMES, cost.mean(0).round(1))))
    # condensation + decision = best strategy at the antibody's state
    mem = L.condense(recs, a.N)
    idx = [recs.index(m) for m in mem]
    abs_ = [{"QL": recs[i]["QL"], "QD": recs[i]["QD"], "P": recs[i]["P"], "strategy": int(best[i]),
             "strategy_name": LIB_NAMES[best[i]], "state": f'{recs[i]["scenario"]}@{recs[i]["t"]}'} for i in idx]
    print("pool decisions:", [x["strategy_name"] for x in abs_])
    (OUT / "pool.json").write_text(json.dumps({"antibodies": abs_, "H": a.H}, indent=1))


if __name__ == "__main__":
    main()
