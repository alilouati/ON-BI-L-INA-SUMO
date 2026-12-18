"""Multi-agent TraCI environment for the corridor/grid networks.

Each signalised intersection J is an Agent. An Agent exposes the same observation API as the
single-intersection TSCEnv of Paper A (virtual lane names "A1_in_0" ... "A4_out", A1..A4 = vehicles
coming from N, E, S, W), so every Paper A controller, strategy and DRL feature runs unchanged at
every intersection. Agents act asynchronously: whenever an agent's green ends, its controller is
asked for (phase, green); a phase change inserts 3 s yellow + 2 s all-red at that intersection only.
"""
import os, tempfile, time, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
try:
    import libsumo as traci
except ImportError:  # pragma: no cover
    import traci
from sumo import SUMO_HOME
from manet.scenarios import MAScenario, write_routes, topo, DIRS, TURN, NETDIR

APPROACHES = ["A1", "A2", "A3", "A4"]
A2D = dict(zip(APPROACHES, DIRS))                 # A1 -> N ...
D2A = {d: a for a, d in A2D.items()}
VTURN = {a: {t: D2A[TURN[A2D[a]][t]] for t in "rsl"} for a in APPROACHES}   # virtual target approach
MOVES = [(a, t) for a in APPROACHES for t in ("r", "s", "l")]
YELLOW, ALLRED = 3, 2
STORAGE = 2 * 380 / 7.5                           # vehicles a 2-lane internal link can store


class Agent:
    """Observation/actuation view of one intersection (TSCEnv-compatible)."""
    def __init__(self, menv, J, nb):
        self.menv, self.J, self.nb = menv, J, nb
        self.inc = {a: f"{nb[A2D[a]]}_{J}" for a in APPROACHES}           # incoming edge per approach
        self.out = {a: f"{J}_{nb[A2D[a]]}" for a in APPROACHES}           # outgoing edge towards a's side
        self.vmap = {}
        for a in APPROACHES:
            for l in (0, 1):
                self.vmap[f"{a}_in_{l}"] = f"{self.inc[a]}_{l}"
                self.vmap[f"{a}_out_{l}"] = f"{self.out[a]}_{l}"
        self.neigh = {a: nb[A2D[a]] for a in APPROACHES if nb[A2D[a]].startswith("J")}
        self.phase, self.switches, self.phase_log = 0, 0, []
        self.stage, self.stage_end, self.pending = "green", 0, None
        self.failed = set()
        self.sc = menv.sc

    # --- TSCEnv-compatible API ---------------------------------------------------------------
    @property
    def t(self):
        return self.menv.t

    def real(self, lane):
        return self.vmap.get(lane, lane)

    def lane_length(self, lane):
        return self.menv.lane_len[self.real(lane)]

    def _failed(self, lane):
        return lane in self.failed

    def lane_vehicles(self, lane):
        return () if self._failed(lane) else traci.lane.getLastStepVehicleIDs(self.real(lane))

    def lane_halting(self, lane):
        return 0 if self._failed(lane) else traci.lane.getLastStepHaltingNumber(self.real(lane))

    def lane_count(self, lane):
        return 0 if self._failed(lane) else traci.lane.getLastStepVehicleNumber(self.real(lane))

    def lane_wait(self, lane):
        ids = [v for v in self.lane_vehicles(lane) if traci.vehicle.getSpeed(v) < 0.1]
        if not ids:
            return 0.0
        return float(np.mean([traci.vehicle.getAccumulatedWaitingTime(v) for v in ids]))

    def true_queues(self):
        return [max(traci.lane.getLastStepHaltingNumber(self.real(f"{a}_in_0")),
                    traci.lane.getLastStepHaltingNumber(self.real(f"{a}_in_1"))) for a in APPROACHES]

    def approach_queues(self):
        return [max(self.lane_halting(f"{a}_in_0"), self.lane_halting(f"{a}_in_1")) for a in APPROACHES]

    def approach_pathogen(self):
        QL, QD = [], []
        for a in APPROACHES:
            QL.append(max(self.lane_halting(f"{a}_in_0"), self.lane_halting(f"{a}_in_1")))
            QD.append(max(self.lane_wait(f"{a}_in_0"), self.lane_wait(f"{a}_in_1")))
        return np.array(QL, float), np.array(QD, float)

    def _turn_of(self, v, a):
        """Turn the vehicle makes at this intersection (from its next route edge)."""
        r = traci.vehicle.getRoute(v)
        i = traci.vehicle.getRouteIndex(v)
        if i + 1 >= len(r):
            return "s"
        tgt = r[i + 1]
        for t in "rsl":
            if self.out[VTURN[a][t]] == tgt:
                return t
        return "s"

    def movement_counts(self, segment=None, halting_only=False):
        out = {m: 0 for m in MOVES}
        for a in APPROACHES:
            for l in (0, 1):
                lane = f"{a}_in_{l}"
                L = self.lane_length(lane)
                for v in self.lane_vehicles(lane):
                    if segment is not None and L - traci.vehicle.getLanePosition(v) > segment:
                        continue
                    if halting_only and traci.vehicle.getSpeed(v) >= 0.1:
                        continue
                    out[(a, self._turn_of(v, a))] += 1
        return out

    def out_counts(self):
        return {f"{a}_out": sum(self.lane_count(f"{a}_out_{l}") for l in (0, 1)) for a in APPROACHES}

    def movement_pressure(self):
        q = self.movement_counts()
        outc = self.out_counts()
        return {m: q[m] - outc[f"{VTURN[m[0]][m[1]]}_out"] / 2.0 for m in MOVES}

    # --- coordination signals -------------------------------------------------------------------
    def downstream_occupancy(self):
        """rho[a] = halting vehicles on the outgoing link towards side a / storage (0 at the boundary).
        In the multi-agent system this is the queue the downstream neighbour reports for that link."""
        rho = np.zeros(4)
        for i, a in enumerate(APPROACHES):
            if a in self.neigh:
                h = sum(traci.lane.getLastStepHaltingNumber(f"{self.out[a]}_{l}") for l in (0, 1))
                rho[i] = h / STORAGE
        return rho

    # --- actuation --------------------------------------------------------------------------------
    def set_state(self, kind, k):
        s = {"g": self.menv.green[self.J][k], "y": self.menv.yellow[self.J][k], "r": self.menv.allred[self.J]}[kind]
        traci.trafficlight.setRedYellowGreenState(self.J, s)


class MultiEnv:
    def __init__(self, scenario: MAScenario, seed=0, workdir=None, gui=False, queue_sample=10,
                 native_program=None, extra_args=(), teleport=600, end=None):
        self.sc, self.seed, self.gui = scenario, seed, gui
        self.work = Path(workdir or tempfile.mkdtemp(prefix="ma_"))
        self.work.mkdir(parents=True, exist_ok=True)
        self.queue_sample, self.native_program = queue_sample, native_program
        self.extra_args, self.teleport, self.end = list(extra_args), teleport, end
        self.T = topo(scenario.net)
        self.net = NETDIR / f"{scenario.net}.net.xml"

    def start(self):
        tag = f"{self.sc.name.replace('/', '_')}_s{self.seed}_{os.getpid()}"
        self.rou = self.work / f"{tag}.rou.xml"
        self.n_generated = write_routes(self.sc, self.rou, self.seed)
        self.tripinfo = self.work / f"trip_{tag}.xml"
        binary = os.path.join(SUMO_HOME, "bin", "sumo-gui" if self.gui else "sumo")
        args = [binary, "-n", str(self.net), "-r", str(self.rou), "--step-length", "1",
                "--seed", str(self.seed), "--no-step-log", "true", "--no-warnings", "true",
                "--time-to-teleport", str(self.teleport), "--tripinfo-output", str(self.tripinfo),
                "--tripinfo-output.write-unfinished", "true", "--tripinfo-output.write-undeparted", "true",
                "--duration-log.disable", "true", "--end", str(self.end or self.sc.duration)]
        if self.native_program:
            args += ["-a", str(self.native_program)]
        traci.start(args + self.extra_args)
        self.t = 0
        self.lane_len = {l: traci.lane.getLength(l) for l in traci.lane.getIDList()}
        self.agents = {J: Agent(self, J, self.T["nb"][J]) for J in self.T["tls"]}
        self._build_states()
        if not self.native_program:
            for ag in self.agents.values():
                ag.set_state("g", 0)
        self._broken = {}
        self.queue_log = []          # (t, {J: [4 approach queues]})
        self.link_log = []           # (t, {edge: halting}) for space-time plots
        self.arrived, self.arr_log = 0, []
        self.teleports = 0
        return self

    def close(self):
        try:
            traci.close()
        except Exception:
            pass

    def _build_states(self):
        self.green, self.yellow, self.allred = {}, {}, {}
        for J, ag in self.agents.items():
            links = traci.trafficlight.getControlledLinks(J)
            g = []
            for a in APPROACHES:
                g.append("".join("G" if l and l[0][0].rsplit("_", 1)[0] == ag.inc[a] else "r" for l in links))
            self.green[J] = g
            self.yellow[J] = [s.replace("G", "y") for s in g]
            self.allred[J] = "r" * len(links)

    def done(self):
        return self.t >= self.sc.duration

    # ------------------------------------------------------------------ stepping
    def step(self, controllers=None, hook=None):
        """Advance one second. controllers: {J: controller} (None = native SUMO program)."""
        if controllers:
            for J, ag in self.agents.items():
                if self.t >= ag.stage_end:
                    self._advance(ag, controllers[J])
        traci.simulationStep()
        self.t += 1
        self.arrived += traci.simulation.getArrivedNumber()
        self.teleports += traci.simulation.getStartingTeleportNumber()
        if self.sc.incidents:
            self._incidents()
        if self.t % self.queue_sample == 0:
            self.queue_log.append((self.t, {J: ag.true_queues() for J, ag in self.agents.items()}))
        if self.t % 60 == 0:
            self.arr_log.append((self.t, self.arrived, len(traci.simulation.getPendingVehicles())))
        if hook:
            hook(self)

    def _advance(self, ag, ctrl):
        if ag.stage == "yellow":
            ag.set_state("r", 0); ag.stage, ag.stage_end = "allred", self.t + ALLRED
            return
        if ag.stage == "allred":
            k, g = ag.pending
            ag.phase = k
            ag.set_state("g", k); ag.stage, ag.stage_end = "green", self.t + g
            ag.phase_log.append((self.t, k, g))
            return
        k, g = ctrl.decide(ag)
        k, g = int(k), max(1, int(round(g)))
        if k != ag.phase:
            ag.set_state("y", ag.phase); ag.stage, ag.stage_end = "yellow", self.t + YELLOW
            ag.pending = (k, g); ag.switches += 1
        else:
            ag.set_state("g", k); ag.stage_end = self.t + g
            ag.phase_log.append((self.t, k, g))

    def run(self, controllers=None, hook=None):
        while not self.done():
            self.step(controllers, hook)

    def _incidents(self):
        """At start, the vehicle about to reach the stop line of each blocked lane breaks down there."""
        for inc in self.sc.incidents:
            t0, t1 = inc.start, inc.start + inc.duration
            for l in inc.lanes:
                lane = f"{inc.edge}_{l}"
                v = self._broken.get(lane)
                if t0 <= self.t < t1 and v is None:
                    L = self.lane_len[lane]
                    ids = traci.lane.getLastStepVehicleIDs(lane)
                    if ids:
                        lead = max(ids, key=traci.vehicle.getLanePosition)
                        try:
                            traci.vehicle.setStop(lead, inc.edge, pos=L - 1.0, laneIndex=l, duration=t1 - self.t)
                            traci.vehicle.setColor(lead, (255, 0, 0, 255))
                            self._broken[lane] = lead
                        except Exception:
                            pass          # cannot brake in time; try the next step
                elif self.t >= t1 and v not in (None, "done"):
                    self._broken[lane] = "done"

    # ------------------------------------------------------------------ metrics
    def metrics(self):
        root = ET.parse(self.tripinfo).getroot()
        rows = [t.attrib for t in root.iter("tripinfo")]
        ent = [r for r in rows if float(r["depart"]) >= 0]
        tot = np.array([float(r["timeLoss"]) + float(r["departDelay"]) for r in rows]) if rows else np.zeros(1)
        tl = np.array([float(r["timeLoss"]) for r in ent]) if ent else np.zeros(1)
        wc = np.array([float(r["waitingCount"]) for r in ent]) if ent else np.zeros(1)
        fin = [r for r in ent if float(r["arrival"]) >= 0]
        tt = np.array([float(r["duration"]) for r in fin]) if fin else np.zeros(1)
        Q = np.array([[q for J in sorted(d) for q in d[J]] for _, d in self.queue_log]) if self.queue_log else np.zeros((1, 4))
        return {"scenario": self.sc.name, "seed": self.seed, "generated": self.n_generated,
                "entered": len(ent), "finished": len(fin),
                "delay_per_generated_veh": float(tot.mean()), "avg_delay": float(tl.mean()),
                "avg_travel_time": float(tt.mean()), "avg_stops": float(wc.mean()),
                "avg_queue": float(Q.mean()), "teleports": int(self.teleports),
                "switches": int(sum(a.switches for a in self.agents.values()))}
