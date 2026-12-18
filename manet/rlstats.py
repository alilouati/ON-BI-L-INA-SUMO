"""Idiotypic link statistics per agent (INLA of Darmoul et al. 2017, Sec. 6.2, as adapted in Paper A):
on the learning scenarios every agent reacts to its disturbances with a roulette-wheel choice among its
activated antibodies; rewards/penalties and pairwise comparisons NB(x->y) are counted per agent."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from manet.scenarios import LEARN
from manet.env import MultiEnv
from manet.immune import load_pools, distances, disturbed, full_mask, OUT
from manet.controllers import guard
from bilina.strategies import library, EPOCH


class LearningAgent:
    def __init__(self, pool, mask, period, rng):
        self.pool, self.mask, self.P, self.rng = pool, mask, period, rng
        self.lib, self.events = library(), []
    def reset(self, env): self.cur, self.until = None, -1
    def decide(self, env):
        if self.cur is None or env.t >= self.until:
            QL, QD = env.approach_pathogen(); rho = env.downstream_occupancy()
            E = float(sum(env.lane_halting(f"{a}_in_{l}") for a in ("A1", "A2", "A3", "A4") for l in (0, 1)))
            if self.events and self.events[-1][2] is None:
                self.events[-1][2] = E
            ab, si = -1, self.pool["default"]
            if disturbed(QL, rho, self.mask)[0]:
                d = distances(self.pool, QL, QD, self.P, rho, self.mask)[0]
                cand = np.where(d <= self.pool["theta2"])[0]
                if len(cand) == 0: cand = np.arange(len(d))
                w = 1.0 / (1.0 + d[cand])
                ab = int(self.rng.choice(cand, p=w / w.sum())); si = int(self.pool["strategy"][ab])
            self.events.append([ab, E, None])
            self.cur = self.lib[si]; self.cur.start(env); self.until = env.t + EPOCH
        k, g = self.cur.decide(env)
        return guard(env, k, g, self.mask)


def main(passes=2, seed=0):
    pools = load_pools(stats="/nonexistent")
    rng = np.random.default_rng(seed)
    stats = {J: {"R": np.zeros(len(p["P"])), "P": np.zeros(len(p["P"])), "NB": np.zeros((len(p["P"]),) * 2)} for J, p in pools.items()}
    for ps in range(passes):
        for name, sc in LEARN.items():
            env = MultiEnv(sc, seed=seed + ps, workdir="/tmp/marl").start()
            ctrls = {J: LearningAgent(pools[J], full_mask(a), sc.period, rng) for J, a in env.agents.items()}
            for J, c in ctrls.items(): c.reset(env.agents[J])
            env.run(ctrls); env.close()
            for J, c in ctrls.items():
                st = stats[J]
                ev = [e for e in c.events if e[2] is not None]
                for ab, E0, E1 in ev:
                    if ab >= 0:
                        if E1 < E0: st["R"][ab] += 1
                        else: st["P"][ab] += 1
                for (x, E0, E1), (y, E1b, E2) in zip(ev, ev[1:]):
                    if x < 0 or y < 0 or x == y: continue
                    d1 = (E0 - E1) / max(E0, 1e-9); d2 = (E1b - E2) / max(E1b, 1e-9)
                    if d2 < d1: st["NB"][y, x] += 1
                    else: st["NB"][x, y] += 1
    out = {J: {k: v.tolist() for k, v in s.items()} for J, s in stats.items()}
    (OUT / "rl_stats.json").write_text(json.dumps(out))
    for J, s in stats.items():
        print(J, "R", s["R"].astype(int).tolist(), "P", s["P"].astype(int).tolist(), "NB sum", int(s["NB"].sum()))


if __name__ == "__main__":
    main()
