"""TraCI/libsumo environment for the IS 2018 single intersection.

All controllers share one interface: at each decision point the controller returns
(phase, green_seconds). Phase k (0..3) gives green to approach A{k+1}. A change of phase
inserts the intergreen (3 s yellow + 2 s all-red = 5 s, as FX(120)/FX(240) in the paper).
Controllers that pick the same phase again simply extend it (no intergreen).
"""
import os, tempfile, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

try:
    import libsumo as traci   # fast, in-process
except ImportError:           # pragma: no cover
    import traci

from sumo import SUMO_HOME
from scenarios.scenarios import APPROACHES, TURNS, Scenario, write_routes

ROOT = Path(__file__).resolve().parents[1]
NET = ROOT / "network" / "is2018.net.xml"
TLS = "C"
YELLOW, ALLRED = 3, 2
IN_LANES = [f"{a}_in_{l}" for a in APPROACHES for l in (0, 1)]
OUT_LANES = [f"{a}_out_{l}" for a in APPROACHES for l in (0, 1)]
# movements: (approach, turn) -> in-lane, out-edge
MOVES = [(a, t) for a in APPROACHES for t in ("r", "s", "l")]
MOVE_LANE = {(a, t): f"{a}_in_{0 if t == 'r' else 1}" for a, t in MOVES}
MOVE_OUT = {(a, t): f"{TURNS[a][t]}_out" for a, t in MOVES}
PHASE_MOVES = {k: [m for m in MOVES if m[0] == a] for k, a in enumerate(APPROACHES)}
LANE_LEN = 389.6  # in-lane length (400 m approach minus junction)


class TSCEnv:
    def __init__(self, scenario: Scenario, seed: int = 0, workdir=None, gui=False,
                 queue_sample=5, native_program=None, extra_args=()):
        self.sc = scenario
        self.seed = seed
        self.work = Path(workdir or tempfile.mkdtemp(prefix="tsc_"))
        self.work.mkdir(parents=True, exist_ok=True)
        self.queue_sample = queue_sample
        self.native_program = native_program    # e.g. path to an actuated tls program
        self.extra_args = list(extra_args)
        self.gui = gui

    # ------------------------------------------------------------------ lifecycle
    def start(self):
        self.rou = self.work / f"{self.sc.name}_s{self.seed}_{os.getpid()}.rou.xml"
        self.n_generated = write_routes(self.sc, self.rou, self.seed)
        self.tripinfo = self.work / f"trip_{self.sc.name}_s{self.seed}_{os.getpid()}.xml"
        binary = os.path.join(SUMO_HOME, "bin", "sumo-gui" if self.gui else "sumo")
        args = [binary, "-n", str(NET), "-r", str(self.rou), "--step-length", "1",
                "--seed", str(self.seed), "--no-step-log", "true", "--no-warnings", "true",
                "--time-to-teleport", "-1", "--tripinfo-output", str(self.tripinfo),
                "--tripinfo-output.write-unfinished", "true",
                "--tripinfo-output.write-undeparted", "true", "--duration-log.disable", "true",
                "--end", str(self.sc.duration)]
        if self.native_program:
            args += ["-a", str(self.native_program)]
        args += self.extra_args
        traci.start(args)
        self.t = 0
        self.phase = 0
        self.in_green = True
        self._green_states, self._yellow_states = self._build_states()
        if not self.native_program:
            traci.trafficlight.setRedYellowGreenState(TLS, self._green_states[0])
        self._breakdown = {}       # lane -> broken-down vehicle (mid-run incidents, block_start > 0)
        self.queue_log = []        # (t, per-approach queue length in veh)
        self.switches = 0
        self.phase_log = []        # (t_start, phase, green_s)
        return self

    def close(self):
        try:
            traci.close()
        except Exception:
            pass

    def _build_states(self):
        links = traci.trafficlight.getControlledLinks(TLS)
        g, y = [], []
        for k, a in enumerate(APPROACHES):
            sg = "".join("G" if l and l[0][0].startswith(f"{a}_in") else "r" for l in links)
            g.append(sg)
            y.append(sg.replace("G", "y"))
        self.allred = "r" * len(links)
        return g, y

    # ------------------------------------------------------------------ stepping
    def done(self):
        return self.t >= self.sc.duration

    def _step(self, n=1, hook=None):
        for _ in range(int(n)):
            if self.done():
                return
            traci.simulationStep()
            self.t += 1
            if self.sc.blocked and self.sc.block_start > 0:
                self._incident()
            if self.t % self.queue_sample == 0:
                self.queue_log.append((self.t, self.true_queues()))
            if hook:
                hook(self)

    def _incident(self):
        """Mid-run lane closure: at block_start the leading vehicle of each blocked lane breaks down
        (speed forced to 0) until block_start + block_duration. If the lane is empty, the next
        vehicle to arrive breaks down."""
        t0, t1 = self.sc.block_start, self.sc.block_start + self.sc.block_duration
        for a in self.sc.blocked:
            for l in self.sc.block_lanes:
                lane = f"{a}_in_{l}"
                v = self._breakdown.get(lane)
                if t0 <= self.t < t1 and v is None:
                    ids = traci.lane.getLastStepVehicleIDs(lane)
                    if ids:
                        v = max(ids, key=traci.vehicle.getLanePosition)
                        traci.vehicle.setSpeed(v, 0.0); traci.vehicle.setColor(v, (255, 0, 0, 255))
                        self._breakdown[lane] = v
                elif self.t == t1 and v is not None:
                    if v in traci.vehicle.getIDList():
                        traci.vehicle.setSpeed(v, -1)
                    self._breakdown[lane] = "done"

    def apply(self, phase: int, green: float, hook=None):
        """Serve `phase` for `green` seconds (intergreen first if the phase changes)."""
        if phase != self.phase:
            traci.trafficlight.setRedYellowGreenState(TLS, self._yellow_states[self.phase])
            self._step(YELLOW, hook)
            traci.trafficlight.setRedYellowGreenState(TLS, self.allred)
            self._step(ALLRED, hook)
            self.phase = phase
            self.switches += 1
        traci.trafficlight.setRedYellowGreenState(TLS, self._green_states[phase])
        self.phase_log.append((self.t, phase, green))
        self._step(green, hook)

    def run_native(self):
        while not self.done():
            self._step(1)

    # ------------------------------------------------------------------ observations
    # failed detectors (scenario S7) read zero for every observation of that lane
    def _failed(self, lane):
        return lane in self.sc.failed_detectors

    def lane_vehicles(self, lane):
        return () if self._failed(lane) else traci.lane.getLastStepVehicleIDs(lane)

    def lane_halting(self, lane):
        return 0 if self._failed(lane) else traci.lane.getLastStepHaltingNumber(lane)

    def lane_count(self, lane):
        return 0 if self._failed(lane) else traci.lane.getLastStepVehicleNumber(lane)

    def lane_wait(self, lane):
        """Mean accumulated waiting time (s) of halted vehicles on the lane (queue delay)."""
        ids = [v for v in self.lane_vehicles(lane) if traci.vehicle.getSpeed(v) < 0.1]
        if not ids:
            return 0.0
        return float(np.mean([traci.vehicle.getAccumulatedWaitingTime(v) for v in ids]))

    def true_queues(self):
        return [max(traci.lane.getLastStepHaltingNumber(f"{a}_in_0"), traci.lane.getLastStepHaltingNumber(f"{a}_in_1"))
                for a in APPROACHES]

    def approach_queues(self):
        return [max(self.lane_halting(f"{a}_in_0"), self.lane_halting(f"{a}_in_1")) for a in APPROACHES]

    def approach_pathogen(self):
        """IS 2018 pathogen per approach: QL = max lane queue (veh), QD = mean queue delay (s)."""
        QL, QD = [], []
        for a in APPROACHES:
            QL.append(max(self.lane_halting(f"{a}_in_0"), self.lane_halting(f"{a}_in_1")))
            QD.append(max(self.lane_wait(f"{a}_in_0"), self.lane_wait(f"{a}_in_1")))
        return np.array(QL, float), np.array(QD, float)

    def movement_counts(self, segment=None, halting_only=False):
        """Vehicles per movement on its incoming lane (optionally within `segment` m of stop line)."""
        out = {m: 0 for m in MOVES}
        for a in APPROACHES:
            for l in (0, 1):
                lane = f"{a}_in_{l}"
                for v in self.lane_vehicles(lane):
                    if v.startswith("incident"):
                        continue
                    if segment is not None and LANE_LEN - traci.vehicle.getLanePosition(v) > segment:
                        continue
                    if halting_only and traci.vehicle.getSpeed(v) >= 0.1:
                        continue
                    route = traci.vehicle.getRoute(v)
                    tgt = route[-1].split("_")[0]
                    t = [k for k, x in TURNS[a].items() if x == tgt][0]
                    out[(a, t)] += 1
        return out

    def out_counts(self):
        return {f"{a}_out": sum(self.lane_count(f"{a}_out_{l}") for l in (0, 1)) for a in APPROACHES}

    def movement_pressure(self):
        """Max-Pressure (Varaiya 2013) per movement: queue on movement minus load downstream."""
        q = self.movement_counts()
        outc = self.out_counts()
        return {m: q[m] - outc[MOVE_OUT[m]] / 2.0 for m in MOVES}

    # ------------------------------------------------------------------ metrics
    def metrics(self):
        tree = ET.parse(self.tripinfo)
        allrows = [t.attrib for t in tree.getroot().iter("tripinfo") if not t.attrib["id"].startswith("incident")]
        rows = [r for r in allrows if float(r["depart"]) >= 0]          # vehicles that entered
        # every generated vehicle: time loss in the network + time waiting to enter
        # (for vehicles never inserted, departDelay = waiting time until the end of the run)
        tot = np.array([float(r["timeLoss"]) + float(r["departDelay"]) for r in allrows]) if allrows else np.zeros(1)
        tl = np.array([float(r["timeLoss"]) for r in rows]) if rows else np.zeros(1)
        dd = np.array([float(r["departDelay"]) for r in rows]) if rows else np.zeros(1)
        wc = np.array([float(r["waitingCount"]) for r in rows]) if rows else np.zeros(1)
        finished = sum(1 for r in rows if float(r["arrival"]) >= 0)
        q = np.array([x[1] for x in self.queue_log]) if self.queue_log else np.zeros((1, 4))
        return {
            "scenario": self.sc.name, "seed": self.seed,
            "generated": self.n_generated, "entered": len(rows), "finished": finished,
            "avg_delay": float(tl.mean()),                     # time loss per vehicle in network (s)
            "avg_delay_incl_insertion": float((tl + dd).mean()),
            "delay_per_generated_veh": float(tot.mean()),
            "n_tripinfo": len(allrows),
            "avg_stops": float(wc.mean()),
            "avg_queue": float(q.mean()),
            "avg_queue_per_approach": q.mean(axis=0).round(2).tolist(),
            "switches": self.switches,
        }
