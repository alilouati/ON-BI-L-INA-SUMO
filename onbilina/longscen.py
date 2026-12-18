"""Long, non-stationary scenarios for online learning (isolated intersection of BI-L-INA).

Online learning needs time: the 40-min test scenarios of BI-L-INA contain only 20 control epochs. Paper C
therefore runs every test as one continuous stream of traffic, without resetting the controller:

* R-scenarios (seen disturbances): a BI-L-INA test scenario S1..S7 repeated R times back to back;
* U-scenarios (unseen disturbances, new in Paper C): 4-6 h streams with a change in the middle;
* F-scenarios (forgetting): normal -> disturbed -> normal.

A LongScenario is a list of demand blocks (duration, rates, turning split, period) plus timed incidents
(lane closures by a broken-down vehicle) and timed detector failures. LongEnv extends the BI-L-INA TSCEnv
with these features and reports the delay per generated vehicle for each block.
"""
import copy, os
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

from scenarios.scenarios import APPROACHES, TURNS, DEFAULT_SPLIT, TEST, UNSEEN
from tsc.env import TSCEnv, traci, SUMO_HOME, NET

SCALE = 0.8     # demand calibration factor of BI-L-INA


@dataclass
class LongScenario:
    name: str
    blocks: list                         # [{"dur": s, "rates": [4], "split": {l,s,r}, "period": 0/1, "tag": str}]
    incidents: list = field(default_factory=list)   # [(t0, t1, approach, lane)]
    failures: list = field(default_factory=list)    # [(t0, t1, lane_id)]
    # attributes read by TSCEnv / controllers written for BI-L-INA
    blocked: tuple = ()
    block_start: int = 0
    failed_detectors: tuple = ()

    @property
    def duration(self):
        return int(sum(b["dur"] for b in self.blocks))

    def bounds(self):
        out, t = [], 0
        for b in self.blocks:
            out.append((t, t + b["dur"], b)); t += b["dur"]
        return out

    def period_at(self, t):
        for b0, b1, b in self.bounds():
            if b0 <= t < b1: return b["period"]
        return self.blocks[-1]["period"]

    @property
    def period(self):          # initial period (controllers built before the run)
        return self.blocks[0]["period"]


def write_routes_long(sc: LongScenario, path: Path, seed: int = 0, scale=SCALE):
    rng = np.random.default_rng(seed)
    vehs = []
    for i, a in enumerate(APPROACHES):
        for b0, b1, b in sc.bounds():
            lam = b["rates"][i] * scale / 3600.0
            if lam <= 0: continue
            sp = b.get("split", DEFAULT_SPLIT)
            t = b0 + rng.exponential(1 / lam)
            while t < b1:
                mv = rng.choice(["l", "s", "r"], p=[sp["l"], sp["s"], sp["r"]])
                vehs.append((t, a, mv)); t += rng.exponential(1 / lam)
    vehs.sort()
    lines = ['<routes>',
             '  <vType id="car" accel="2.6" decel="4.5" sigma="0.5" length="5" minGap="2.5" maxSpeed="13.89"/>']
    for a in APPROACHES:
        for mv, tgt in TURNS[a].items():
            lines.append(f'  <route id="{a}_{mv}" edges="{a}_in {tgt}_out"/>')
    gen = {}
    for k, (t, a, mv) in enumerate(vehs):
        lines.append(f'  <vehicle id="v{k}" type="car" route="{a}_{mv}" depart="{t:.2f}" '
                     f'departLane="{"0" if mv == "r" else "1"}" departSpeed="max"/>')
        gen[f"v{k}"] = t
    lines.append('</routes>')
    path.write_text("\n".join(lines) + "\n")
    return gen


class LongEnv(TSCEnv):
    def start(self):
        self.rou = self.work / f"{self.sc.name}_s{self.seed}_{os.getpid()}.rou.xml"
        self.gen_time = write_routes_long(self.sc, self.rou, self.seed)
        self.n_generated = len(self.gen_time)
        self.tripinfo = self.work / f"trip_{self.sc.name}_s{self.seed}_{os.getpid()}.xml"
        binary = os.path.join(SUMO_HOME, "bin", "sumo-gui" if self.gui else "sumo")
        args = [binary, "-n", str(NET), "-r", str(self.rou), "--step-length", "1",
                "--seed", str(self.seed), "--no-step-log", "true", "--no-warnings", "true",
                "--time-to-teleport", "-1", "--tripinfo-output", str(self.tripinfo),
                "--tripinfo-output.write-unfinished", "true",
                "--tripinfo-output.write-undeparted", "true", "--duration-log.disable", "true",
                "--end", str(self.sc.duration)] + self.extra_args
        traci.start(args)
        self.t, self.phase, self.in_green = 0, 0, True
        self._green_states, self._yellow_states = self._build_states()
        traci.trafficlight.setRedYellowGreenState("C", self._green_states[0])
        self._breakdown = {}
        self.n_arrived, self.halt_int = 0, 0.0
        self.queue_log, self.switches, self.phase_log = [], 0, []
        return self

    @property
    def period(self):
        return self.sc.period_at(self.t)

    def _step(self, n=1, hook=None):
        for _ in range(int(n)):
            if self.done(): return
            traci.simulationStep(); self.t += 1
            self.n_arrived += traci.simulation.getArrivedNumber()
            self.halt_int += sum(self.lane_halting(f"{a}_in_{l}") for a in APPROACHES for l in (0, 1))
            if self.sc.incidents: self._incidents()
            if self.t % self.queue_sample == 0:
                self.queue_log.append((self.t, self.true_queues()))
            if hook: hook(self)

    def _incidents(self):
        for k, (t0, t1, a, l) in enumerate(self.sc.incidents):
            lane, key = f"{a}_in_{l}", k
            v = self._breakdown.get(key)
            if t0 <= self.t < t1 and v is None:
                ids = traci.lane.getLastStepVehicleIDs(lane)
                if ids:
                    v = max(ids, key=traci.vehicle.getLanePosition)
                    traci.vehicle.setSpeed(v, 0.0); traci.vehicle.setColor(v, (255, 0, 0, 255))
                    self._breakdown[key] = v
            elif self.t == t1 and v not in (None, "done"):
                if v in traci.vehicle.getIDList(): traci.vehicle.setSpeed(v, -1)
                self._breakdown[key] = "done"

    def _failed(self, lane):
        return any(t0 <= self.t < t1 and lane == ln for t0, t1, ln in self.sc.failures)

    def block_metrics(self):
        """Delay per generated vehicle (time loss + wait to enter) for each demand block."""
        import xml.etree.ElementTree as ET
        rows = [t.attrib for t in ET.parse(self.tripinfo).getroot().iter("tripinfo")]
        d = {r["id"]: float(r["timeLoss"]) + float(r["departDelay"]) for r in rows}
        out = []
        for b0, b1, b in self.sc.bounds():
            v = [d[i] for i, t in self.gen_time.items() if b0 <= t < b1 and i in d]
            out.append({"tag": b.get("tag", ""), "t0": b0, "t1": b1, "n": len(v),
                        "delay": float(np.mean(v)) if v else float("nan")})
        return out


# ------------------------------------------------------------------------------------ builders
def _blk(dur, rates, period=0, split=None, tag=""):
    return {"dur": dur, "rates": list(rates), "split": dict(split or DEFAULT_SPLIT), "period": period, "tag": tag}


def repeated(test_name, R=6):
    """BI-L-INA test scenario repeated R times as one stream (seen disturbances)."""
    base = {**TEST, **UNSEEN}[test_name]
    blocks, inc, fail = [], [], []
    for r in range(R):
        off = r * base.duration
        for b0, b1, rates in base.rate_profile():
            blocks.append(_blk(b1 - b0, rates, base.period, base.split, tag=f"rep{r + 1}"))
        if base.blocked:
            t0 = off + base.block_start
            for a in base.blocked:
                for l in base.block_lanes:
                    inc.append((t0, t0 + base.block_duration, a, l))
        for ln in base.failed_detectors:
            fail.append((off, off + base.duration, ln))
    return LongScenario(f"R-{test_name}", blocks, inc, fail)


H = 3600
LEFT2 = {"l": 0.4, "s": 0.4, "r": 0.2}

UNSEEN_LONG = {
    # U1 turning-ratio shift: left-turn share doubles after 2 h
    "U1": LongScenario("U1", [_blk(2 * H, [1200] * 4, 0, tag="before"), _blk(2 * H, [1200] * 4, 0, LEFT2, tag="after")]),
    # U2 directional flip: the heavy axis changes from N-S to E-W after 2 h
    "U2": LongScenario("U2", [_blk(2 * H, [1600, 800, 1600, 800], 1, tag="before"),
                              _blk(2 * H, [800, 1600, 800, 1600], 1, tag="after")]),
    # U3 recurring lane closure on A3's shared lane (another approach and time than S5)
    "U3": LongScenario("U3", [_blk(H, [1200] * 4, 0, tag="normal1"), _blk(H, [1200] * 4, 0, tag="closure1"),
                              _blk(H, [1200] * 4, 0, tag="normal2"), _blk(H, [1200] * 4, 0, tag="closure2")],
                       incidents=[(H, 2 * H - 600, "A3", 1), (3 * H, 4 * H - 600, "A3", 1)]),
    # U4 detector fault: both detectors of approach A2 read zero from 1 h on (moderate demand)
    "U4": LongScenario("U4", [_blk(H, [900] * 4, 0, tag="ok"), _blk(3 * H, [900] * 4, 0, tag="failed")],
                       failures=[(H, 4 * H, "A2_in_0"), (H, 4 * H, "A2_in_1")]),
    # U8 detector faults on two approaches (shared lane of A1, right lane of A3) under peak demand
    "U8": LongScenario("U8", [_blk(H, [1200] * 4, 1, tag="ok"), _blk(3 * H, [1200] * 4, 1, tag="failed")],
                       failures=[(H, 4 * H, "A1_in_1"), (H, 4 * H, "A3_in_0")]),
    # U5 6-h day: morning peak inbound on A1/A4, off-peak, evening peak on A2/A3 with more left turns
    "U5": LongScenario("U5", [_blk(H, [900] * 4, 0, tag="early"), _blk(H, [1700, 1000, 1100, 1600], 1, tag="am-peak"),
                              _blk(H, [1700, 1000, 1100, 1600], 1, tag="am-peak2"), _blk(H, [1000] * 4, 0, tag="midday"),
                              _blk(H, [1000, 1700, 1600, 1100], 1, LEFT2, tag="pm-peak"), _blk(H, [900] * 4, 0, tag="late")]),
}

# Day profiles: the learning scenarios of BI-L-INA are peak scenarios; these streams add off-peak and night
# traffic, which the designed network never saw (unseen disturbance of the demand level itself).
DAYS = {
    # U6 8-h day: night, morning peak, midday, evening peak (E-W heavy), late evening
    "U6": LongScenario("U6", 2 * [_blk(H, [300] * 4, 0, tag="night"), _blk(H, [600, 500, 600, 500], 0, tag="early"),
                              _blk(H, [1500, 1000, 1400, 1100], 1, tag="am-peak"), _blk(2 * H, [700, 600, 700, 600], 0, tag="midday"),
                              _blk(H, [1000, 1500, 1100, 1400], 1, tag="pm-peak"), _blk(2 * H, [400, 450, 400, 450], 0, tag="evening")]),  # 2 days of 8 h
    # U7 off-peak with a lane closure and a turning shift (moderate demand)
    "U7": LongScenario("U7", [_blk(2 * H, [600] * 4, 0, tag="normal"), _blk(2 * H, [600] * 4, 0, LEFT2, tag="left-shift")],
                       incidents=[(H, 2 * H, "A1", 1)]),
}

FORGET = {
    # F1: normal -> left-turn shift -> normal (forgetting of the first regime)
    "F1": LongScenario("F1", [_blk(2 * H, [1200] * 4, 0, tag="A1"), _blk(2 * H, [1200] * 4, 0, LEFT2, tag="B"),
                              _blk(2 * H, [1200] * 4, 0, tag="A2")]),
    # F3: peak -> off-peak -> peak (does learning the off-peak regime damage the peak regime?)
    "F3": LongScenario("F3", [_blk(2 * H, [1200] * 4, 1, tag="A1"), _blk(2 * H, [500] * 4, 0, tag="B"),
                              _blk(2 * H, [1200] * 4, 1, tag="A2")]),
    # F2: N-S heavy -> E-W heavy -> N-S heavy
    "F2": LongScenario("F2", [_blk(2 * H, [1600, 800, 1600, 800], 1, tag="A1"), _blk(2 * H, [800, 1600, 800, 1600], 1, tag="B"),
                              _blk(2 * H, [1600, 800, 1600, 800], 1, tag="A2")]),
}

# Light-demand test set (defined 18 Dec 2026 after the saturated test set showed no headroom for online learning,
# and committed before any run on it). Off-peak demand and detector faults at light/moderate demand: the regimes
# where the strategy library has headroom over the designed network. Different from the tuning streams
# (tuning_day, tuning_fault at 700 veh/h on A4).
LIGHT = {
    # L1 long off-peak, uniform demand
    "L1": LongScenario("L1", [_blk(6 * H, [500] * 4, 0, tag="offpeak")]),
    # L2 off-peak, N-S heavier with more left turns
    "L2": LongScenario("L2", [_blk(6 * H, [550, 350, 550, 350], 0, LEFT2, tag="offpeak-ns")]),
    # L3 both detectors of A3 fail after 1 h, 500 veh/h
    "L3": LongScenario("L3", [_blk(H, [500] * 4, 0, tag="ok"), _blk(4 * H, [500] * 4, 0, tag="failed")],
                       failures=[(H, 5 * H, "A3_in_0"), (H, 5 * H, "A3_in_1")]),
    # L4 both detectors of A1 fail after 1 h, 750 veh/h
    "L4": LongScenario("L4", [_blk(H, [750] * 4, 0, tag="ok"), _blk(4 * H, [750] * 4, 0, tag="failed")],
                       failures=[(H, 5 * H, "A1_in_0"), (H, 5 * H, "A1_in_1")]),
    # L5 one detector (shared lane of A2) fails after 1 h, 600 veh/h
    "L5": LongScenario("L5", [_blk(H, [600] * 4, 0, tag="ok"), _blk(4 * H, [600] * 4, 0, tag="failed")],
                       failures=[(H, 5 * H, "A2_in_1")]),
    # L6 evening into night: 600 -> 400 -> 250 -> 400 veh/h, 2 h each
    "L6": LongScenario("L6", [_blk(2 * H, [600] * 4, 0, tag="evening"), _blk(2 * H, [400] * 4, 0, tag="late"),
                              _blk(2 * H, [250] * 4, 0, tag="night"), _blk(2 * H, [400] * 4, 0, tag="early")]),
}


def all_scenarios(R=6):
    d = {f"R-{s}": repeated(s, R) for s in ("S1", "S2", "S3", "S4", "S5", "S6", "S7")}
    d.update(UNSEEN_LONG); d.update(DAYS); d.update(FORGET); d.update(LIGHT)
    return d
