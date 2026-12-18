"""Antibody responses v2: control *strategies* instead of one fixed cycle.

An antibody's decision is a parametrised control strategy that runs for one control epoch
(EPOCH s) and is then re-assessed by the immune network. This keeps the AIN as the arbiter
between behaviours (its original role in idiotypic behaviour arbitration) while letting each
behaviour adapt second by second, as modern controllers do.
"""
import numpy as np
from tsc.env import APPROACHES, PHASE_MOVES, MOVES, MOVE_OUT, traci

EPOCH = 120
VMAX = 13.89


class Strategy:
    name = "base"
    def start(self, env): pass
    def decide(self, env): raise NotImplementedError


class FixedPlan(Strategy):
    def __init__(self, green):
        self.green, self.name = green, f"FT{green}"
    def start(self, env):
        self.k = env.phase   # continue the sequence from the current phase
        self.first = True
    def decide(self, env):
        if not self.first:
            self.k = (self.k + 1) % 4
        self.first = False
        return self.k, self.green


class Pressure(Strategy):
    """Max-Pressure with decision interval delta and optional weight on one approach."""
    def __init__(self, delta, boost=None, w=2.0):
        self.delta, self.boost, self.w = delta, boost, w
        self.name = f"MP{delta}" + (f"+{APPROACHES[boost]}" if boost is not None else "")
    def decide(self, env):
        p = env.movement_pressure()
        sc = [sum(p[m] for m in PHASE_MOVES[k]) * (self.w if k == self.boost else 1.0) for k in range(4)]
        return int(np.argmax(sc)), self.delta


class LongestQueue(Strategy):
    def __init__(self, delta):
        self.delta, self.name = delta, f"LQF{delta}"
    def decide(self, env):
        q = env.movement_counts(halting_only=True)
        return int(np.argmax([sum(q[m] for m in PHASE_MOVES[k]) for k in range(4)])), self.delta


class GapActuated(Strategy):
    """Gap-out actuated control (TraCI): after min green, extend 1 s while a moving vehicle is
    within `det` m of the stop line on a green lane, up to max green; then go to the next phase
    that has demand."""
    def __init__(self, max_green, min_green=12, det=25.0):
        self.mx, self.mn, self.det = max_green, min_green, det
        self.name = f"ACT{max_green}"
    def start(self, env):
        self.elapsed = 0; self.cur = env.phase
    def _arriving(self, env, k):
        a = APPROACHES[k]
        for l in (0, 1):
            lane = f"{a}_in_{l}"
            L = env.lane_length(lane) if hasattr(env, "lane_length") else traci.lane.getLength(lane)
            for v in env.lane_vehicles(lane):
                if traci.vehicle.getSpeed(v) > 2.0 and L - traci.vehicle.getLanePosition(v) < self.det:
                    return True
        return False
    def decide(self, env):
        if env.phase != self.cur:
            self.cur, self.elapsed = env.phase, 0
        if self.elapsed < self.mn:
            g = self.mn - self.elapsed
            self.elapsed += g
            return self.cur, g
        if self.elapsed < self.mx and self._arriving(env, self.cur):
            self.elapsed += 1
            return self.cur, 1
        q = [env.lane_count(f"{a}_in_0") + env.lane_count(f"{a}_in_1") for a in APPROACHES]
        for s in range(1, 5):
            k = (self.cur + s) % 4
            if q[k] > 0 or s == 4:
                break
        if k == self.cur:
            self.elapsed += 1
            return self.cur, 1
        self.cur, self.elapsed = k, self.mn
        return k, self.mn


def library():
    L = [FixedPlan(g) for g in (25, 40, 55)]
    L += [Pressure(d) for d in (20, 30, 45, 60)]
    L += [Pressure(45, boost=i) for i in range(4)]
    L += [LongestQueue(d) for d in (30, 45, 60)]
    L += [GapActuated(m) for m in (45, 60, 90)]
    return L


LIB_NAMES = [s.name for s in library()]
FT_INDEX = LIB_NAMES.index("FT25")       # the default fixed-time plan of IS 2018 (FX(120))


def run_strategy(env, strat, seconds, hook=None):
    """Run a strategy for `seconds` (the last decision may overrun to finish its green)."""
    end = env.t + seconds
    strat.start(env)
    while env.t < end and not env.done():
        ph, g = strat.decide(env)
        env.apply(ph, g, hook)
