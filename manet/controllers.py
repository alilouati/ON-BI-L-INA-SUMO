"""Controllers for the multi-agent networks. A *factory* builds one controller per intersection:
factory(J, env) -> controller with reset(agent) and decide(agent) -> (phase, green)."""
from pathlib import Path
import numpy as np
from tsc.controllers.classic import (FixedTime, Webster, SOTL, MaxPressure, AdvancedMP, LQFMWM,
                                     Controller, webster_plan)
from bilina.strategies import library, LIB_NAMES, GapActuated
from manet.env import APPROACHES, VTURN, YELLOW, ALLRED

ACT_IDX = LIB_NAMES.index("ACT90")
THETA_RHO = 0.7          # downstream occupancy above which a neighbour reports "congested"


class StrategyCtrl(Controller):
    """A library strategy used as a stand-alone controller."""
    def __init__(self, strat):
        self.st, self.name = strat, strat.name
    def reset(self, env): self.st.start(env)
    def decide(self, env): return self.st.decide(env)


def straight_target(k):
    """Index (0..3) of the side that the straight movement of phase k feeds."""
    return APPROACHES.index(VTURN[APPROACHES[k]]["s"])


def guard(env, k, g, listen, theta=THETA_RHO):
    """Immune co-suppression by neighbours (formal version of the INAMAS 2017 rule): a phase whose
    straight movement feeds a link that a listened-to neighbour reports as congested is suppressed;
    the unsuppressed phase with the longest queue is served instead (if none has demand, keep k)."""
    rho = env.downstream_occupancy()
    blocked = [bool(listen[straight_target(j)]) and rho[straight_target(j)] > theta for j in range(4)]
    if not blocked[k]:
        return k, g
    q = env.approach_queues()
    alt = [j for j in range(4) if not blocked[j] and q[j] > 0]
    if not alt:
        return k, g
    return max(alt, key=lambda j: q[j]), g


class Guarded(Controller):
    def __init__(self, inner, listen, theta=THETA_RHO):
        self.inner, self.listen, self.theta = inner, np.asarray(listen, bool), theta
        self.name = inner.name + "+G"
    def reset(self, env): self.inner.reset(env)
    def decide(self, env):
        k, g = self.inner.decide(env)
        return guard(env, k, g, self.listen, self.theta)


def neighbour_mask(agent):
    return np.array([a in agent.neigh for a in APPROACHES], bool)


# ---------------------------------------------------------------- simple factories
def F(make, name):
    f = lambda J, env: make(J, env)
    f.name = name
    return f


class GreenWave(FixedTime):
    """FX(120) with offsets for the eastbound arterial: the W-approach green (4th phase) starts
    one free-flow travel time (400 m / 13.89 m/s = 29 s) later at each successive intersection."""
    def __init__(self, col, green=25, travel=29):
        super().__init__((green,) * 4, name="GreenWave")
        self.shift = int(col * travel) % (4 * (green + YELLOW + ALLRED))
    def reset(self, env):
        self.k, self.first = -1, True
    def decide(self, env):
        if self.first:
            self.first = False
            if self.shift > 0:
                return 3, self.shift         # hold the previous cycle's last phase to shift the plan
        return super().decide(env)


class NativeActuated:
    """SUMO gap-based actuated program at every intersection (12/60 s, gap 3 s), as in Paper A."""
    name = "Actuated"
    def __init__(self, min_dur=12, max_dur=60, max_gap=3.0):
        self.min_dur, self.max_dur, self.max_gap = min_dur, max_dur, max_gap
    def program_file(self, env):
        import xml.etree.ElementTree as ET
        net = ET.parse(env.net).getroot()
        out = ["<additional>"]
        for tl in net.iter("tlLogic"):
            J = tl.get("id")
            n = len(tl.find("phase").get("state"))
            # link index -> incoming edge from the connections of the net
            inc = {}
            for c in net.iter("connection"):
                if c.get("tl") == J:
                    inc[int(c.get("linkIndex"))] = c.get("from")
            nb = env.T["nb"][J]
            order = [f"{nb[d]}_{J}" for d in ("N", "E", "S", "W")]
            out += [f'  <tlLogic id="{J}" type="actuated" programID="act" offset="0">',
                    f'    <param key="max-gap" value="{self.max_gap}"/>',
                    '    <param key="detector-gap" value="2.0"/>', '    <param key="passing-time" value="2.0"/>']
            for e in order:
                g = "".join("G" if inc.get(i) == e else "r" for i in range(n))
                out.append(f'    <phase duration="{self.min_dur}" minDur="{self.min_dur}" maxDur="{self.max_dur}" state="{g}"/>')
                out.append(f'    <phase duration="{YELLOW}" state="{g.replace("G", "y")}"/>')
                out.append(f'    <phase duration="{ALLRED}" state="{"r" * n}"/>')
            out.append("  </tlLogic>")
        out.append("</additional>")
        p = Path(env.work) / "actuated.add.xml"
        p.write_text("\n".join(out) + "\n")
        return p


class INAMAS(Controller):
    """INAMAS (Darmoul et al. 2017) rebuilt in SUMO: the IS 2018 immune network at every intersection
    (published network, eq. 10 as printed), plus the neighbour rule: antibody cycle entries that send
    flow towards a congested neighbour are removed from the plan."""
    name = "INAMAS"
    def __init__(self, period, listen):
        from ina.ina import INA, ImmuneNetwork
        self.ina = INA(ImmuneNetwork.from_paper(), period, name="INAMAS")
        self.listen = np.asarray(listen, bool)
    def reset(self, env): self.ina.reset(env)
    def decide(self, env):
        for _ in range(8):
            k, g = self.ina.decide(env)
            rho = env.downstream_occupancy()
            s = straight_target(k)
            if not (self.listen[s] and rho[s] > THETA_RHO):
                return k, g
        return k, g


def baseline_factories(scenario, deltas=None):
    """Name -> factory for the non-learning baselines (per-intersection controllers)."""
    d = deltas or {"MP": 60, "AdvMP": 60, "LQF": 60}
    fx = {
        "FX(120)": F(lambda J, e: FixedTime((25,) * 4), "FX(120)"),
        "FX(240)": F(lambda J, e: FixedTime((55,) * 4), "FX(240)"),
        "Webster": F(lambda J, e: FixedTime(webster_plan([max(scenario.rates.values()) * scenario.scale] * 4,
                                                         scenario.split)[1], name="Webster"), "Webster"),
        "GreenWave": F(lambda J, e: GreenWave(int(J[2])), "GreenWave"),
        "Actuated": NativeActuated(),
        "SOTL": F(lambda J, e: SOTL(), "SOTL"),
        "Max-Pressure": F(lambda J, e: MaxPressure(d["MP"]), "Max-Pressure"),
        "Advanced-MP": F(lambda J, e: AdvancedMP(d["AdvMP"]), "Advanced-MP"),
        "MAS-LQF-MWM": F(lambda J, e: LQFMWM(d["LQF"]), "MAS-LQF-MWM"),
        "ACT90": F(lambda J, e: StrategyCtrl(GapActuated(90)), "ACT90"),
        "ACT90+G": F(lambda J, e: Guarded(StrategyCtrl(GapActuated(90)), neighbour_mask(e.agents[J])), "ACT90+G"),
        "INAMAS": F(lambda J, e: INAMAS(scenario.period, neighbour_mask(e.agents[J])), "INAMAS"),
    }
    return fx
