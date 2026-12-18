"""Demand scenarios of Louati et al. (2018), rebuilt for SUMO.

Interpretation (documented in docs/CALIBRATION.md):
  * Vehicle counts in Table 1 and Section 5.3 are read as hourly input rates per approach
    (veh/h), applied for the stated scenario duration (VISSIM 'vehicle inputs' are veh/h).
    Test scenarios last 40 min (2400 s).
  * Turning shares are not reported in the paper; default L/S/R = 0.2/0.5/0.3 (configurable).
  * A 'blocked' approach is modelled as an incident: one stopped vehicle per incoming lane
    just before the stop line for the blocking duration (starting at t=0).
  * During blocking the per-approach input rate switches to the 'blocking' column.
"""
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

APPROACHES = ["A1", "A2", "A3", "A4"]
TURNS = {"A1": {"r": "A4", "s": "A3", "l": "A2"},
         "A2": {"r": "A1", "s": "A4", "l": "A3"},
         "A3": {"r": "A2", "s": "A1", "l": "A4"},
         "A4": {"r": "A3", "s": "A2", "l": "A1"}}
DEFAULT_SPLIT = {"l": 0.2, "s": 0.5, "r": 0.3}


@dataclass
class Scenario:
    name: str
    duration: int                      # s
    rates: list                        # veh/h per approach A1..A4 (normal)
    period: int                        # P: 1 = rush hour, 0 = off-peak
    blocked: tuple = ()                # blocked approaches
    block_duration: int = 0            # s, from t=0
    block_rates: list = None           # veh/h per approach while blocked
    split: dict = field(default_factory=lambda: dict(DEFAULT_SPLIT))
    block_start: int = 0               # s, start of the incident
    block_lanes: tuple = (0, 1)        # blocked lanes of each blocked approach
    surge: tuple = None                # (begin, end, factor) temporary demand surge
    failed_detectors: tuple = ()       # incoming lanes whose detector reads 0

    def rate_profile(self):
        """List of (begin, end, rates) intervals."""
        cuts = {0, self.duration}
        if self.blocked and self.block_duration > 0:
            cuts |= {self.block_start, min(self.duration, self.block_start + self.block_duration)}
        if self.surge:
            cuts |= {self.surge[0], self.surge[1]}
        cuts = sorted(c for c in cuts if 0 <= c <= self.duration)
        out = []
        for b, e in zip(cuts, cuts[1:]):
            r = list(self.rates)
            if self.blocked and self.block_duration > 0 and self.block_start <= b < self.block_start + self.block_duration:
                r = list(self.block_rates or self.rates)
            if self.surge and self.surge[0] <= b < self.surge[1]:
                r = [x * self.surge[2] for x in r]
            out.append((b, e, r))
        return out


# ---- Table 1: learning scenarios -------------------------------------------------------
TRAIN = {
    "T1": Scenario("T1", 200, [800, 800, 800, 800], 0),
    "T2": Scenario("T2", 1800, [1800, 1500, 1600, 1700], 1),
    "T3": Scenario("T3", 2000, [1300, 400, 450, 600], 0, ("A1", "A3", "A4"), 200, [1100, 1200, 1300, 1200]),
    "T4": Scenario("T4", 2760, [1600, 700, 1600, 1600], 1, ("A1", "A3", "A4"), 960, [1600, 1600, 1600, 1600]),
}
# ---- Section 5.3: test scenarios (40 min) ----------------------------------------------
TEST = {
    "S1": Scenario("S1", 2400, [1200, 1200, 1200, 1200], 0),
    "S2": Scenario("S2", 2400, [1800, 1800, 1800, 1800], 1),
    "S3": Scenario("S3", 2400, [1200, 1200, 1200, 1200], 0, ("A1", "A3", "A4"), 200, [1200, 500, 1200, 1200]),
    "S4": Scenario("S4", 2400, [1800, 1200, 1000, 1400], 1),
}
# ---- Paper A: unseen scenarios -----------------------------------------------------------
UNSEEN = {
    # lane closure at another time and place: shared lane of A2 blocked 900-1500 s
    "S5": Scenario("S5", 2400, [1200, 1200, 1200, 1200], 0, ("A2",), 600, None, block_start=900, block_lanes=(1,)),
    # 30 % demand surge on all approaches between 600 and 1800 s
    "S6": Scenario("S6", 2400, [1200, 1200, 1200, 1200], 1, surge=(600, 1800, 1.3)),
    # detector failure: the shared-lane detector of A1 reads zero for the whole run
    "S7": Scenario("S7", 2400, [1200, 1200, 1200, 1200], 0, failed_detectors=("A1_in_1",)),
}
ALL = {**TRAIN, **TEST, **UNSEEN}


def scaled(sc: Scenario, factor: float, name=None) -> Scenario:
    import copy
    s = copy.deepcopy(sc)
    s.rates = [r * factor for r in s.rates]
    if s.block_rates:
        s.block_rates = [r * factor for r in s.block_rates]
    s.name = name or f"{sc.name}x{factor:g}"
    return s


def write_routes(sc: Scenario, path: Path, seed: int = 0):
    """Write a SUMO route file with Poisson arrivals (explicit vehicles, seeded)."""
    rng = np.random.default_rng(seed)
    vehs = []
    for a in APPROACHES:
        i = APPROACHES.index(a)
        for (b, e, rates) in sc.rate_profile():
            lam = rates[i] / 3600.0
            if lam <= 0:
                continue
            t = b + rng.exponential(1 / lam)
            while t < e:
                mv = rng.choice(["l", "s", "r"], p=[sc.split["l"], sc.split["s"], sc.split["r"]])
                vehs.append((t, a, mv))
                t += rng.exponential(1 / lam)
    vehs.sort()
    lines = ['<routes>',
             '  <vType id="car" accel="2.6" decel="4.5" sigma="0.5" length="5" minGap="2.5" maxSpeed="13.89"/>',
             '  <vType id="incident" vClass="ignoring" length="5" minGap="0.5" color="1,0,0"/>']
    for a in APPROACHES:
        for mv, tgt in TURNS[a].items():
            lines.append(f'  <route id="{a}_{mv}" edges="{a}_in {tgt}_out"/>')
    entries = []   # (depart, xml) - SUMO needs departures sorted
    for a in sc.blocked:
        for lane in sc.block_lanes:
            if sc.block_start > 0:
                # A vehicle breaks down later in the run: handled in TSCEnv (the leading vehicle of the
                # lane is stopped at block_start). Inserting a stopping vehicle from the lane start does
                # not work under congestion: it enters late and never reaches its stop (bug fixed 16 Dec 2026).
                continue
            else:                    # stopped vehicle just upstream of the stop line blocks the lane
                entries.append((-1, f'  <vehicle id="incident_{a}_{lane}" type="incident" route="{a}_s" depart="0" '
                                f'departLane="{lane}" departPos="375"><stop lane="{a}_in_{lane}" endPos="380" '
                                f'until="{sc.block_duration}"/></vehicle>'))
    for k, (t, a, mv) in enumerate(vehs):
        entries.append((t, f'  <vehicle id="v{k}" type="car" route="{a}_{mv}" depart="{t:.2f}" '
                           f'departLane="{"0" if mv == "r" else "1"}" departSpeed="max"/>'))
    entries.sort(key=lambda x: x[0])
    lines += [e[1] for e in entries]
    lines.append('</routes>')
    path.write_text("\n".join(lines) + "\n")
    return len(vehs)
