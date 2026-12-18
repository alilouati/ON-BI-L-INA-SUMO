"""F2 (eq. 6): closed-loop SUMO simulation of a network on the learning scenarios."""
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scenarios.scenarios import TRAIN, scaled
from tsc.runner import run
from tsc.controllers.classic import FixedTime
from bilina.network import NetController, Net

F2_SCEN = ("T2", "T3", "T4")
METRIC = "delay_per_generated_veh"


def _job(args):
    kind, pool, netd, scen, seed, scale = args
    sc = scaled(TRAIN[scen], scale, scen)
    if kind == "FT":
        c = FixedTime((25,) * 4)
    else:
        c = NetController(pool, Net(netd["sigma"], netd["A"]), sc.period)
    for attempt in range(3):
        try:
            return run(c, sc, 1000 + seed, f"/tmp/f2/{scen}")[METRIC]
        except Exception as e:     # pragma: no cover - libsumo errors are not picklable
            err = repr(e)
            try:
                from tsc.env import traci; traci.close()
            except Exception:
                pass
    raise RuntimeError(err)


class F2Evaluator:
    def __init__(self, pool, seeds=2, scale=0.8, procs=4):
        self.pool, self.seeds, self.scale = pool, seeds, scale
        self.cache = {}
        self.n_sims = 0
        self.p = Pool(procs)
        jobs = [("FT", pool, None, s, k, scale) for s in F2_SCEN for k in range(seeds)]
        self.d_ft = float(np.mean(self.p.map(_job, jobs)))

    def evaluate(self, nets):
        """Returns F2 for each net (cached by canonical identity)."""
        todo = [n for n in nets if n.canonical() not in self.cache]
        uniq = {}
        for n in todo: uniq.setdefault(n.canonical(), n)
        jobs, owners = [], []
        for c, n in uniq.items():
            for s in F2_SCEN:
                for k in range(self.seeds):
                    jobs.append(("NET", self.pool, n.to_dict(), s, k, self.scale)); owners.append(c)
        if jobs:
            res = self.p.map(_job, jobs)
            self.n_sims += len(jobs)
            acc = {}
            for c, r in zip(owners, res): acc.setdefault(c, []).append(r)
            for c, v in acc.items():
                D = float(np.mean(v))
                self.cache[c] = self.d_ft / (self.d_ft + D)
        return [self.cache[n.canonical()] for n in nets]

    def close(self):
        self.p.close()
