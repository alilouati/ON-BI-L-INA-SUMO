"""Build the IS 2018 single intersection (Louati et al., Inf. Sci. 433-434, Fig. 2) in SUMO.

Four approaches A1=North, A2=East, A3=South, A4=West, each 400 m long.
Each incoming stream has two lanes: lane 0 (kerb side) = right turn only,
lane 1 = shared straight + left.  Each outgoing stream has two lanes.
Signal control: one signal group per approach (split phasing, 4 phases),
so every movement is protected while its approach has green.
"""
import os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
L = 400.0
APPROACHES = {"A1": (0, L), "A2": (L, 0), "A3": (0, -L), "A4": (-L, 0)}  # node coords
# turning targets for an approach: right, straight, left (right-hand traffic)
TURNS = {"A1": {"r": "A4", "s": "A3", "l": "A2"},
         "A2": {"r": "A1", "s": "A4", "l": "A3"},
         "A3": {"r": "A2", "s": "A1", "l": "A4"},
         "A4": {"r": "A3", "s": "A2", "l": "A1"}}


def write_inputs():
    nod = ['<nodes>', '  <node id="C" x="0" y="0" type="traffic_light" tl="C"/>']
    for a, (x, y) in APPROACHES.items():
        nod.append(f'  <node id="{a}" x="{x}" y="{y}" type="priority"/>')
    nod.append('</nodes>')
    edg = ['<edges>']
    for a in APPROACHES:
        edg.append(f'  <edge id="{a}_in" from="{a}" to="C" numLanes="2" speed="13.89"/>')
        edg.append(f'  <edge id="{a}_out" from="C" to="{a}" numLanes="2" speed="13.89"/>')
    edg.append('</edges>')
    con = ['<connections>']
    for a, t in TURNS.items():
        con.append(f'  <connection from="{a}_in" to="{t["r"]}_out" fromLane="0" toLane="0"/>')
        con.append(f'  <connection from="{a}_in" to="{t["s"]}_out" fromLane="1" toLane="1"/>')
        con.append(f'  <connection from="{a}_in" to="{t["s"]}_out" fromLane="1" toLane="0"/>')
        con.append(f'  <connection from="{a}_in" to="{t["l"]}_out" fromLane="1" toLane="1"/>')
    con.append('</connections>')
    (HERE / "is2018.nod.xml").write_text("\n".join(nod) + "\n")
    (HERE / "is2018.edg.xml").write_text("\n".join(edg) + "\n")
    (HERE / "is2018.con.xml").write_text("\n".join(con) + "\n")


def main():
    write_inputs()
    from sumo import SUMO_HOME  # eclipse-sumo wheel
    netconvert = os.path.join(SUMO_HOME, "bin", "netconvert")
    cmd = [netconvert, "-n", str(HERE / "is2018.nod.xml"), "-e", str(HERE / "is2018.edg.xml"),
           "-x", str(HERE / "is2018.con.xml"), "-o", str(HERE / "is2018.net.xml"),
           "--no-turnarounds", "true", "--tls.default-type", "static",
           "--tls.layout", "incoming",          # one phase per approach (split phasing)
           "--tls.yellow.time", "3", "--tls.allred.time", "2",
           "--no-internal-links", "false"]
    subprocess.run(cmd, check=True)
    print("wrote", HERE / "is2018.net.xml")


if __name__ == "__main__":
    main()
