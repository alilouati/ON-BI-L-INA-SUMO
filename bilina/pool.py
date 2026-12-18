"""Antibody pool, RL statistics and counterfactual replay table for BI-L-INA (Paper A, Sec. 3-5).

Pool       : the immune memory re-learned in SUMO with the IS 2018 procedure (ina/learn.py),
             N = 16 antibodies, decisions with sum(D) <= 240 s.
RL stats   : R_y, P_y and NB(x->y) from the single RL interconnection pass of IS 2018.
Replay     : every pathogen state saved during the learning scenarios (sampled every 30 s);
             for each state k and each y in pool + {FT}, the state is restored, y's cycle is
             applied and Delta_k(y) = (E_k - E_k^y) / E_k is stored (E = sum of lane TS, eq. 7).
"""
import argparse, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scenarios.scenarios import TRAIN, scaled
from tsc.env import TSCEnv, traci
from ina.ina import traffic_status, FX_GREEN
from ina.learn import collect_pathogens

FT = "FT"


def load_pool(memory_json):
    d = json.loads(Path(memory_json).read_text())
    abs_ = d["antibodies"]
    pool = {"QL": np.array([a["QL"] for a in abs_], float), "QD": np.array([a["QD"] for a in abs_], float),
            "P": np.array([a["P"] for a in abs_], float), "order": [a["order"] for a in abs_],
            "greens": [a["greens"] for a in abs_]}
    rl = d["rl"]
    pool["R"], pool["Pen"], pool["NB"] = np.array(rl["R"]), np.array(rl["P"]), np.array(rl["NB"])
    return pool


def _replay_scenario(args):
    name, recs, pool, scale, seed, workdir, horizon = args
    sc = scaled(TRAIN[name], scale, name)
    env = TSCEnv(sc, seed=seed, workdir=workdir).start()
    env.sc.duration = 10 ** 6
    decisions = [(o, g) for o, g in zip(pool["order"], pool["greens"])] + [([0, 1, 2, 3], [FX_GREEN] * 4)]
    rows = []
    for rec in recs:
        traci.simulation.loadState(rec["state"])
        env.t, env.phase = rec["t"], rec["phase"]
        E0 = float(traffic_status(env).sum())
        out = []
        for o, g in decisions:
            traci.simulation.loadState(rec["state"])
            env.t, env.phase = rec["t"], rec["phase"]
            end = rec["t"] + horizon
            while True:                       # one cycle (horizon 0) or repeat until the horizon
                for ph, gr in zip(o, g):
                    env.apply(ph, gr)
                if env.t >= end:
                    break
            E1 = float(traffic_status(env).sum())
            out.append((E0 - E1) / max(E0, 1e-9))
        rows.append(out)
    env.close()
    return name, rows


def build_replay(pool, scale=0.8, seed=0, workdir="/tmp/bilina_replay", procs=4, horizon=0):
    Path(workdir).mkdir(parents=True, exist_ok=True)
    recs = collect_pathogens(scale, seed, workdir)
    by = {}
    for r in recs:
        by.setdefault(r["scenario"], []).append(r)
    jobs = []
    for name, rs in by.items():          # split long scenarios in chunks for parallelism
        for i in range(0, len(rs), 20):
            jobs.append((name, rs[i:i + 20], pool, scale, seed, workdir, horizon))
    with Pool(procs) as p:
        res = p.map(_replay_scenario, jobs)
    delta, QL, QD, P, meta = [], [], [], [], []
    for (name, rows), job in zip(res, jobs):
        for rec, row in zip(job[1], rows):
            delta.append(row); QL.append(rec["QL"]); QD.append(rec["QD"]); P.append(rec["P"])
            meta.append(f'{rec["scenario"]}@{rec["t"]}')
    return {"delta": np.array(delta), "QL": np.array(QL), "QD": np.array(QD), "P": np.array(P), "meta": np.array(meta)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--memory", default=str(ROOT / "results" / "ina_sumo" / "memory_dmax240_repeat_seed0.json"))
    ap.add_argument("--scale", type=float, default=0.8)
    ap.add_argument("--horizon", type=int, default=0, help="0 = one cycle (Paper A); >0 = repeat the cycle for this many s")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "results" / "bilina" / "replay_table.npz"))
    a = ap.parse_args()
    pool = load_pool(a.memory)
    rt = build_replay(pool, a.scale, procs=a.procs, horizon=a.horizon)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **rt)
    d = rt["delta"]
    print("M =", d.shape[0], "states; N+1 =", d.shape[1])
    print("best response share per column:", np.bincount(d.argmax(1), minlength=d.shape[1]))
    print("mean Delta per column:", d.mean(0).round(3))


if __name__ == "__main__":
    main()
