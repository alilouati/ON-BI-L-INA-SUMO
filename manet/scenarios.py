"""Demand and disturbance scenarios for the multi-intersection networks (Darmoul et al. 2017, Tables 1-2).

Reading of the TRC 2017 tables (documented in docs/PAPER_B_SETUP.md):
  * rates are veh/h per entry, scaled by the Paper A calibration factor 0.8 at run time;
  * TRC approach labels on the corridor: J00 = A1 N, A2 E, A3 S, A4 W; J01 = A5..A8; J02 = A9..A12.
    The eight entries are A1, A3, A4, A5, A7, A9, A10, A11 = N0, S0, W0, N1, S1, N2, E0, S2 and the
    eight rate columns of Table 1 are read in that order;
  * "blocked approaches A1, A3, A4, A5, A7, A8, A9, A11, A12" = the N, S and W approaches of every
    intersection: a vehicle breaks down at the stop line of both lanes. Table 2 says "all approaches"
    for S3/S4; blocking every approach freezes the network (all controllers identical), so S3/S4 use the
    same N/S/W pattern as the learning scenarios (eastbound arterial and the cross streets closed,
    westbound arterial open);
  * every vehicle turns right/straight/left with 0.3/0.5/0.2 at each intersection it meets (random walk
    until it leaves the network).
"""
import copy
from dataclasses import dataclass, field
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NETDIR = ROOT / "network"
DIRS = ["N", "E", "S", "W"]
TURN = {"N": {"r": "W", "s": "S", "l": "E"}, "E": {"r": "N", "s": "W", "l": "S"},
        "S": {"r": "E", "s": "N", "l": "W"}, "W": {"r": "S", "s": "E", "l": "N"}}
OPP = {"N": "S", "S": "N", "E": "W", "W": "E"}
SPLIT = {"l": 0.2, "s": 0.5, "r": 0.3}
SCALE = 0.8


def topo(net):
    return json.loads((NETDIR / f"{net}.topo.json").read_text())


@dataclass
class Incident:
    edge: str                 # blocked incoming edge (approach of an intersection)
    lanes: tuple = (0, 1)
    start: int = 0
    duration: int = 0


@dataclass
class MAScenario:
    name: str
    net: str
    duration: int
    rates: dict               # entry edge -> veh/h (before scaling)
    period: int = 0           # P of the antigen (1 rush hour, 0 off-peak)
    incidents: list = field(default_factory=list)
    block_rates: dict = None  # entry -> veh/h while the incidents are active
    surge: tuple = None       # (begin, end, factor)
    scale: float = SCALE
    split: dict = field(default_factory=lambda: dict(SPLIT))

    def profile(self):
        cuts = {0, self.duration}
        bs = [(i.start, i.start + i.duration) for i in self.incidents]
        if self.block_rates and bs:
            b0, b1 = min(b[0] for b in bs), max(b[1] for b in bs)
            cuts |= {b0, min(b1, self.duration)}
        if self.surge:
            cuts |= {self.surge[0], self.surge[1]}
        cuts = sorted(c for c in cuts if 0 <= c <= self.duration)
        out = []
        for b, e in zip(cuts, cuts[1:]):
            r = dict(self.rates)
            if self.block_rates and bs and min(x[0] for x in bs) <= b < max(x[1] for x in bs):
                r.update(self.block_rates)
            if self.surge and self.surge[0] <= b < self.surge[1]:
                r = {k: v * self.surge[2] for k, v in r.items()}
            out.append((b, e, {k: v * self.scale for k, v in r.items()}))
        return out


# ---- helpers -------------------------------------------------------------------------------
N1_ENTRY_ORDER = ["N0_J00", "S0_J00", "W0_J00", "N1_J01", "S1_J01", "N2_J02", "E0_J02", "S2_J02"]


def entries(net):
    return topo(net)["entries"]


def uniform(net, v):
    return {e: float(v) for e in entries(net)}


def ordered(vals):
    return dict(zip(N1_ENTRY_ORDER, map(float, vals)))


def nsw_block(net, start, dur):
    """Both lanes of the N, S and W approaches of every intersection (TRC 2017 Table 1 pattern)."""
    T = topo(net)
    return [Incident(f"{T['nb'][J][d]}_{J}", (0, 1), start, dur) for J in T["tls"] for d in ("N", "S", "W")]


# ---- learning scenarios (TRC 2017 Table 1), corridor N1 ---------------------------------------
LEARN = {
    "L1": MAScenario("L1", "N1", 2000, ordered([800] * 8), 0),
    "L2": MAScenario("L2", "N1", 5600, ordered([1800, 800, 1600, 1800, 800, 800, 800, 800]), 1),
    "L3": MAScenario("L3", "N1", 1800, ordered([1100, 800, 1200, 1300, 800, 800, 800, 800]), 0,
                     nsw_block("N1", 0, 200), ordered([1300, 800, 450, 600, 800, 800, 800, 800])),
    "L4": MAScenario("L4", "N1", 5200, ordered([1600, 800, 1600, 1600, 800, 800, 800, 800]), 1,
                     nsw_block("N1", 0, 1000), ordered([1600, 800, 700, 1600, 800, 800, 800, 800])),
}

# ---- test scenarios (TRC 2017 Table 2) + new disturbances -----------------------------------
H = 3600
TEST = {
    "S1": MAScenario("S1", "N1", 6 * H, uniform("N1", 1200), 0),
    "S2": MAScenario("S2", "N1", 6 * H, uniform("N1", 1800), 1),
    "S3": MAScenario("S3", "N1", 6 * H, uniform("N1", 1800), 1, nsw_block("N1", H, 2 * H)),
    "S4": MAScenario("S4", "N2", 29700, uniform("N2", 1800), 1, nsw_block("N2", 900, 2 * H)),
}
_tidal = uniform("N1", 900); _tidal.update({"W0_J00": 1800, "E0_J02": 600})
NEW = {
    # one incident inside the corridor: shared lane of the eastbound link J00->J01 closed for 1 h,
    # the queue spills back into J00 (needs coordination between J00 and J01)
    "S5": MAScenario("S5", "N1", 3 * H, uniform("N1", 1200), 0, [Incident("J00_J01", (1,), H, H)]),
    # tidal demand: heavy eastbound arterial, light westbound
    "S6": MAScenario("S6", "N1", 3 * H, _tidal, 1),
    # 30 % demand surge for one hour on the grid
    "S7": MAScenario("S7", "N2", 3 * H, uniform("N2", 1200), 1, surge=(H, 2 * H, 1.3)),
}
ALL = {**LEARN, **TEST, **NEW}


def shortened(sc, factor):
    """Time-compressed copy (for quick checks): every time in the scenario divided by `factor`."""
    s = copy.deepcopy(sc)
    s.duration = int(s.duration / factor)
    for i in s.incidents:
        i.start, i.duration = int(i.start / factor), int(i.duration / factor)
    if s.surge:
        s.surge = (int(s.surge[0] / factor), int(s.surge[1] / factor), s.surge[2])
    s.name = f"{sc.name}/{factor:g}"
    return s


# ---- routes ------------------------------------------------------------------------------------
def write_routes(sc: MAScenario, path: Path, seed: int = 0):
    """Poisson arrivals per entry, explicit random-walk routes (turn shares at every intersection)."""
    T = topo(sc.net)
    nb = T["nb"]
    rng = np.random.default_rng(seed)
    turns, p = ["l", "s", "r"], [sc.split["l"], sc.split["s"], sc.split["r"]]
    vehs = []
    for (b, e, rates) in sc.profile():
        for ent, q in rates.items():
            lam = q / 3600.0
            if lam <= 0:
                continue
            t = b + rng.exponential(1 / lam)
            while t < e:
                vehs.append((t, ent)); t += rng.exponential(1 / lam)
    vehs.sort()
    out = ['<routes>',
           '  <vType id="car" accel="2.6" decel="4.5" sigma="0.5" length="5" minGap="2.5" maxSpeed="13.89"/>']
    for k, (t, ent) in enumerate(vehs):
        fr, J = ent.split("_")
        edges, first = [ent], None
        while J.startswith("J"):
            d = [x for x in DIRS if nb[J][x] == fr][0]       # arriving from direction d
            mv = turns[rng.choice(3, p=p)]
            first = first or mv
            nxt = nb[J][TURN[d][mv]]
            edges.append(f"{J}_{nxt}")
            fr, J = J, nxt
        lane = "0" if first == "r" else "1"
        out.append(f'  <vehicle id="v{k}" type="car" depart="{t:.2f}" departLane="{lane}" departSpeed="max">'
                   f'<route edges="{" ".join(edges)}"/></vehicle>')
    out.append('</routes>')
    path.write_text("\n".join(out) + "\n")
    return len(vehs)
