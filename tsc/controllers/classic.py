"""Classical baselines. All follow the env contract: decide(env) -> (phase, green_s)."""
import numpy as np
from pathlib import Path
from tsc.env import APPROACHES, PHASE_MOVES, MOVES, MOVE_LANE, YELLOW, ALLRED, LANE_LEN

INTERGREEN = YELLOW + ALLRED


class Controller:
    name = "base"
    native_program = None

    def reset(self, env):
        pass

    def decide(self, env):
        raise NotImplementedError


class FixedTime(Controller):
    """Fixed sequence and fixed greens. FX(120): 25 s green + 5 s intergreen per phase;
    FX(240): 55 s + 5 s (IS 2018 Section 5.2.1)."""
    def __init__(self, greens=(25, 25, 25, 25), order=(0, 1, 2, 3), name=None):
        self.greens, self.order = list(greens), list(order)
        self.name = name or f"FX({sum(greens) + INTERGREEN * len(greens)})"

    def reset(self, env):
        self.k = -1

    def decide(self, env):
        self.k = (self.k + 1) % len(self.order)
        return self.order[self.k], self.greens[self.k]


def webster_plan(rates, split, sat_flow=1700.0, lost_per_phase=INTERGREEN, c_max=180, c_min=60):
    """Webster (1958) optimal cycle and green split from known demand (oracle).
    Critical flow per approach = max(lane flow / s). The shared lane carries S+L, lane 0 carries R.
    Over-saturated demand (Y >= 0.95) is capped at c_max with splits proportional to y_i."""
    y = []
    for q in rates:
        y.append(max(q * split["r"], q * (split["s"] + split["l"])) / sat_flow)
    Y = sum(y)
    L = lost_per_phase * len(rates)
    C = c_max if Y >= 0.95 else min(c_max, max(c_min, (1.5 * L + 5) / (1 - Y)))
    G = C - L
    greens = [max(8.0, round(G * yi / Y)) for yi in y]
    return C, greens


class Webster(FixedTime):
    def __init__(self, scenario, sat_flow=1700.0, c_max=180):
        C, greens = webster_plan(scenario.rates, scenario.split, sat_flow, c_max=c_max)
        super().__init__(greens, name="Webster")
        self.cycle = C


class Actuated(Controller):
    """SUMO's built-in gap-based actuated controller (type="actuated"),
    min green 12 s, max green 60 s, max gap 3 s, detectors placed by SUMO."""
    name = "Actuated"

    def __init__(self, min_dur=12, max_dur=60, max_gap=3.0, workdir=None):
        self.min_dur, self.max_dur, self.max_gap = min_dur, max_dur, max_gap
        self.workdir = workdir

    def program_file(self, env):
        path = Path(env.work) / "actuated.add.xml"
        g, y = env_states()
        lines = ['<additional>', '  <tlLogic id="C" type="actuated" programID="act" offset="0">',
                 f'    <param key="max-gap" value="{self.max_gap}"/>',
                 '    <param key="detector-gap" value="2.0"/>', '    <param key="passing-time" value="2.0"/>']
        for k in range(4):
            lines.append(f'    <phase duration="{self.min_dur}" minDur="{self.min_dur}" maxDur="{self.max_dur}" state="{g[k]}"/>')
            lines.append(f'    <phase duration="{YELLOW}" state="{y[k]}"/>')
            lines.append(f'    <phase duration="{ALLRED}" state="{"r" * len(g[k])}"/>')
        lines += ['  </tlLogic>', '</additional>']
        path.write_text("\n".join(lines) + "\n")
        return path


def env_states():
    # link order of the generated network: 4 links per approach A1..A4
    g = ["".join("G" if i // 4 == k else "r" for i in range(16)) for k in range(4)]
    return g, [s.replace("G", "y") for s in g]


class SOTL(Controller):
    """Self-Organizing Traffic Lights (Gershenson 2005; Cools et al. 2013), LibSignal variant:
    after t_min, switch to the next phase if green lanes hold <= min_green_vehicle queued vehicles
    and red lanes hold > max_red_vehicle (or green is empty while red is not). 1 s decisions."""
    name = "SOTL"

    def __init__(self, t_min=5, min_green_vehicle=3, max_red_vehicle=6):
        self.t_min, self.mg, self.mr = t_min, min_green_vehicle, max_red_vehicle

    def reset(self, env):
        self.elapsed = 0
        self.cur = 0

    def decide(self, env):
        if self.elapsed >= self.t_min:
            q = [env.lane_halting(f"{a}_in_0") + env.lane_halting(f"{a}_in_1") for a in APPROACHES]
            green = q[self.cur]
            red = sum(q) - green
            if (green <= self.mg and red > self.mr) or (green == 0 and red > 0):
                self.cur = (self.cur + 1) % 4
                self.elapsed = 0
        self.elapsed += 1
        return self.cur, 1


class MaxPressure(Controller):
    """Max-Pressure (Varaiya 2013), as in LibSignal/PressLight papers: every Δ s pick the phase
    with the largest sum over its movements of (upstream vehicles - downstream vehicles)."""
    name = "MaxPressure"

    def __init__(self, delta=10):
        self.delta = delta

    def decide(self, env):
        p = env.movement_pressure()
        scores = [sum(p[m] for m in PHASE_MOVES[k]) for k in range(4)]
        return int(np.argmax(scores)), self.delta


class AdvancedMP(Controller):
    """Advanced-MP (Zhang et al., ICML 2022, 'Expression might be enough'):
    efficient pressure from queued vehicles; keep the current phase while its *effective running*
    vehicles (moving vehicles that can reach the stop line within Δ) outnumber the best
    competing phase's efficient pressure; otherwise switch to the max-pressure phase."""
    name = "Advanced-MP"

    def __init__(self, delta=10, speed=13.89):
        self.delta = delta
        self.reach = delta * speed

    def decide(self, env):
        q = env.movement_counts(halting_only=True)
        outc = env.out_counts()
        from tsc.env import MOVE_OUT
        eff = {m: q[m] - outc[MOVE_OUT[m]] / 2.0 for m in MOVES}
        allv = env.movement_counts(segment=self.reach)
        running = {m: allv[m] - env.movement_counts(segment=self.reach, halting_only=True)[m] for m in MOVES}
        score = [sum(eff[m] for m in PHASE_MOVES[k]) for k in range(4)]
        cur = env.phase
        run_cur = sum(running[m] for m in PHASE_MOVES[cur])
        best = int(np.argmax(score))
        if run_cur >= max(score[k] for k in range(4) if k != cur):
            return cur, self.delta
        return best, self.delta


class LQFMWM(Controller):
    """Longest Queue First - Maximal Weight Matching (Wunderlich et al. 2008; Wu et al. 2010),
    as used in IS 2018: weight W = sum_ij Q_ij S_ij; with split phasing the admissible matchings
    are the four approach phases, so the phase with the largest total queue is served for the
    next Δ s (decision interval), with a minimum green of Δ."""
    name = "LQF-MWM"

    def __init__(self, delta=10):
        self.delta = delta

    def decide(self, env):
        q = env.movement_counts(halting_only=True)
        w = [sum(q[m] for m in PHASE_MOVES[k]) for k in range(4)]
        return int(np.argmax(w)), self.delta
