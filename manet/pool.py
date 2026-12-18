"""Per-agent immune memories for the multi-agent network (Paper B).

1. States: learning scenarios L1-L4 on the corridor, all agents run the default response (ACT90 with
   neighbour co-suppression); every epoch (120 s) the whole network is saved (SUMO saveState) and each
   agent's antigen is recorded: QL, QD (4 approaches), P and the occupancies rho of its 4 outgoing
   links reported by the downstream neighbours.
2. Replay table, per agent i: for every saved state k and every library strategy s, restore k, let
   agent i run s for H s while all other agents keep the default, and record the neighbourhood cost
   (queue-seconds on i's incoming and internal outgoing links + vehicles waiting to enter at i's
   boundary entries). The other agents' behaviour is part of the counterfactual, so the table already
   contains the interaction between neighbours.
3. Memory of agent i: condensation of i's states to N antibodies (farthest point, eq. 6 distance
   extended with rho); the response of each antibody is the strategy with the lowest replay cost.
Run: python manet/pool.py [--H 900] (resumable: each chunk is written to results/paperB/replay/).
"""
import argparse, json, os, sys, pickle
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from manet.scenarios import LEARN
from manet.env import MultiEnv, APPROACHES, traci
from manet.controllers import StrategyCtrl, Guarded, neighbour_mask, ACT_IDX
from bilina.strategies import library, LIB_NAMES, EPOCH

OUT = ROOT / "results" / "paperB"
W_QL, W_QD, W_P = 0.5, 0.3, 0.2
W_RHO = W_QL * 52.0          # rho = 1 (link full) counts like a 52-vehicle lane queue


def default_ctrl(agent):
    return Guarded(StrategyCtrl(library()[ACT_IDX]), neighbour_mask(agent))


def antigen(ag, period):
    QL, QD = ag.approach_pathogen()
    return {"QL": QL.tolist(), "QD": QD.tolist(), "P": period, "rho": ag.downstream_occupancy().round(4).tolist()}


def collect(seed=0, workdir="/tmp/mapool"):
    sdir = OUT / "states"; sdir.mkdir(parents=True, exist_ok=True)
    recs = []
    for name, sc in LEARN.items():
        env = MultiEnv(sc, seed=seed, workdir=workdir).start()
        ctrls = {J: default_ctrl(a) for J, a in env.agents.items()}
        for J, c in ctrls.items(): c.reset(env.agents[J])
        while not env.done():
            env.step(ctrls)
            if env.t % EPOCH == 0 and not env.done():
                f = sdir / f"{name}_{env.t}.xml"
                traci.simulation.saveState(str(f))
                recs.append({"scenario": name, "t": env.t, "state": str(f), "broken": dict(env._broken),
                             "agents": {J: {**antigen(a, sc.period), "phase": a.phase, "stage": a.stage,
                                            "stage_end": a.stage_end, "pending": a.pending}
                                        for J, a in env.agents.items()}})
        env.close()
    (OUT / "states.json").write_text(json.dumps(recs))
    return recs


_FIRST = {}          # vehicle -> first edge (constant per vehicle; same route file per scenario)


class CostHook:
    def __init__(self, ag, env):
        self.lanes = [ag.real(f"{a}_in_{l}") for a in APPROACHES for l in (0, 1)]
        self.lanes += [f"{ag.out[a]}_{l}" for a in ag.neigh for l in (0, 1)]
        self.entries = {ag.inc[a] for a in APPROACHES if a not in ag.neigh}
        self.cost = 0.0
    def __call__(self, env):
        self.cost += sum(traci.lane.getLastStepHaltingNumber(l) for l in self.lanes)
        if env.t % 5:            # vehicles waiting to enter: sampled every 5 s
            return
        for v in traci.simulation.getPendingVehicles():
            e = _FIRST.get(v)
            if e is None:
                try:
                    e = _FIRST[v] = traci.vehicle.getRoute(v)[0]
                except Exception:
                    continue
            if e in self.entries:
                self.cost += 5


def restore(env, rec):
    traci.simulation.loadState(rec["state"])
    env.t = rec["t"]
    env._broken = dict(rec["broken"])
    for J, ag in env.agents.items():
        r = rec["agents"][J]
        ag.phase, ag.stage, ag.stage_end = r["phase"], r["stage"], r["stage_end"]
        ag.pending = tuple(r["pending"]) if r["pending"] else None
        k = ag.pending[0] if ag.stage == "allred" else ag.phase
        ag.set_state({"green": "g", "yellow": "y", "allred": "r"}[ag.stage], ag.phase)


def _replay(args):
    name, recs, seed, H, out = args
    if Path(out).exists():
        return
    _FIRST.clear()               # vehicle ids are reused across scenarios
    sc = LEARN[name]
    env = MultiEnv(sc, seed=seed, workdir=f"/tmp/mapool/{os.getpid()}", end=sc.duration + 2 * H)
    env.start()
    env.sc = __import__("copy").deepcopy(sc); env.sc.duration = 10 ** 6   # replays may run past the scenario end
    lib = library()
    res = []
    for rec in recs:
        row, arr = {}, {}
        for J in env.agents:
            costs, arrs = [], []
            for s in range(len(lib)):
                restore(env, rec)
                ctrls = {K: default_ctrl(a) for K, a in env.agents.items()}
                ctrls[J] = Guarded(StrategyCtrl(library()[s]), neighbour_mask(env.agents[J]))
                for K, c in ctrls.items(): c.reset(env.agents[K])
                hook = CostHook(env.agents[J], env)
                end, a0 = env.t + H, env.arrived
                while env.t < end:
                    env.step(ctrls, hook)
                costs.append(hook.cost / H); arrs.append(env.arrived - a0)
            row[J], arr[J] = costs, arrs
        res.append({"scenario": name, "t": rec["t"], "cost": row, "arrived": arr})
    env.close()
    tmp = Path(str(out) + ".tmp"); tmp.write_text(json.dumps(res)); tmp.rename(out)


def build_table(H=900, seed=0, procs=4, chunk=4):
    recs = json.loads((OUT / "states.json").read_text())
    rdir = OUT / f"replay_H{H}"; rdir.mkdir(parents=True, exist_ok=True)
    by = {}
    for r in recs: by.setdefault(r["scenario"], []).append(r)
    jobs = []
    for name, rs in by.items():
        for i in range(0, len(rs), chunk):
            jobs.append((name, rs[i:i + chunk], seed, H, rdir / f"{name}_{i:03d}.json"))
    with Pool(procs) as p:
        for _ in p.imap_unordered(_replay, jobs):
            print("chunk done", flush=True)
    rows = []
    for j in jobs: rows += json.loads(Path(j[4]).read_text())
    return recs, rows


def dist(a, b_QL, b_QD, b_P, b_rho, mask):
    """eq. (6) extended with the neighbour messages; mask = sides whose neighbour is listened to."""
    return (W_QL * np.abs(np.asarray(a["QL"]) - b_QL).sum(-1) + W_QD * np.abs(np.asarray(a["QD"]) - b_QD).sum(-1)
            + W_P * np.abs(a["P"] - b_P) + W_RHO * (mask * np.abs(np.asarray(a["rho"]) - b_rho)).sum(-1))


def condense(X, k):
    n = len(X)
    D = np.array([[dist(X[i], np.array(X[j]["QL"]), np.array(X[j]["QD"]), X[j]["P"], np.array(X[j]["rho"]),
                        np.ones(4)) for j in range(n)] for i in range(n)])
    chosen = [int(np.argmin(D.sum(1)))]
    while len(chosen) < min(k, n):
        chosen.append(int(np.argmax(D[:, chosen].min(1))))
    return chosen, D


def finalise(H=900, N=16):
    recs = json.loads((OUT / "states.json").read_text())
    rows = []
    for f in sorted((OUT / f"replay_H{H}").glob("*.json")): rows += json.loads(f.read_text())
    key = {(r["scenario"], r["t"]): r for r in rows}
    recs = [r for r in recs if (r["scenario"], r["t"]) in key]
    agents = sorted(recs[0]["agents"])
    pools, tables = {}, {}
    for J in agents:
        X = [r["agents"][J] for r in recs]
        # replay outcome = vehicles that left the NETWORK within H (the TRC 2017 KPI); the neighbourhood
        # queue-seconds only break ties. Under oversaturation the queue cost of a 900-s window misses the
        # long-run effect of starving an approach, throughput does not (checked against closed-loop runs).
        q = np.array([key[(r["scenario"], r["t"])]["cost"][J] for r in recs])
        cost = -np.array([key[(r["scenario"], r["t"])]["arrived"][J] for r in recs], float) + 1e-4 * q
        idx, D = condense(X, N)
        best = cost.argmin(1)
        abs_ = [{**X[i], "strategy": int(best[i]), "strategy_name": LIB_NAMES[best[i]],
                 "state": f'{recs[i]["scenario"]}@{recs[i]["t"]}'} for i in idx]
        nnd = D[np.ix_(idx, idx)][np.triu_indices(len(idx), 1)]
        theta2 = float(np.percentile(D[:, idx].min(1)[D[:, idx].min(1) > 0], 75)) if len(idx) else 50.0
        pools[J] = {"antibodies": abs_, "theta2": theta2, "default": ACT_IDX, "H": H}
        tables[J] = {"QL": [x["QL"] for x in X], "QD": [x["QD"] for x in X], "P": [x["P"] for x in X],
                     "rho": [x["rho"] for x in X], "cost": cost.tolist(),
                     "meta": [f'{r["scenario"]}@{r["t"]}' for r in recs]}
        share = np.bincount(best, minlength=len(LIB_NAMES))
        print(J, "states", len(X), "theta2", round(theta2, 1), "best-strategy share",
              {LIB_NAMES[i]: int(c) for i, c in enumerate(share) if c}, "| pool:", [a["strategy_name"] for a in abs_])
        print("   mean vehicles out per strategy", dict(zip(LIB_NAMES, (-cost).mean(0).round(1))))
    (OUT / "pools.json").write_text(json.dumps(pools, indent=1))
    (OUT / "tables.json").write_text(json.dumps(tables))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["collect", "replay", "finalise", "all"])
    ap.add_argument("--H", type=int, default=900); ap.add_argument("--N", type=int, default=16)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    if a.step in ("collect", "all"):
        r = collect(); print("states:", len(r))
    if a.step in ("replay", "all"):
        build_table(a.H, procs=a.procs)
    if a.step in ("finalise", "all"):
        finalise(a.H, a.N)
