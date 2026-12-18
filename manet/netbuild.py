"""Multi-intersection SUMO networks of Darmoul et al. (2017, TRC 82), Figs. 7 and 8.

N1 corridor: one east-west arterial crossed by three north-south roads (3 signalised intersections,
             8 entries). Used for scenarios S1-S3 and learning scenarios L1-L4.
N2 grid:     two east-west arterials x three north-south roads (6 intersections, 10 entries).
Every intersection has the geometry of Paper A: 4 approaches, 2 lanes per approach (lane 0 = right
only, lane 1 = shared straight + left), split phasing, 3 s yellow + 2 s all-red. All links are
400 m long (TRC 2017 Sec. 7), so the corridor is 1.6 km from the west to the east boundary.
Node ids: J{r}{c} intersections; N{c}, S{c}, W{r}, E{r} boundary nodes. Edge id "{from}_{to}".
"""
import os, subprocess, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NETDIR = HERE.parent / "network"
L = 400.0
DIRS = ["N", "E", "S", "W"]            # approach A1..A4 = vehicles coming FROM N, E, S, W
TURN = {"N": {"r": "W", "s": "S", "l": "E"}, "E": {"r": "N", "s": "W", "l": "S"},
        "S": {"r": "E", "s": "N", "l": "W"}, "W": {"r": "S", "s": "E", "l": "N"}}


def layout(R, C):
    """Returns nodes {id: (x, y, kind)} and nb[J][dir] = neighbour node id in that direction."""
    nodes, nb = {}, {}
    for r in range(R):
        for c in range(C):
            nodes[f"J{r}{c}"] = (c * L, -r * L, "tl")
    for c in range(C):
        nodes[f"N{c}"] = (c * L, L, "b"); nodes[f"S{c}"] = (c * L, -(R - 1) * L - L, "b")
    for r in range(R):
        nodes[f"W{r}"] = (-L, -r * L, "b"); nodes[f"E{r}"] = ((C - 1) * L + L, -r * L, "b")
    for r in range(R):
        for c in range(C):
            J = f"J{r}{c}"
            nb[J] = {"N": f"J{r-1}{c}" if r > 0 else f"N{c}",
                     "S": f"J{r+1}{c}" if r < R - 1 else f"S{c}",
                     "W": f"J{r}{c-1}" if c > 0 else f"W{r}",
                     "E": f"J{r}{c+1}" if c < C - 1 else f"E{r}"}
    return nodes, nb


def topology(R, C):
    nodes, nb = layout(R, C)
    tls = sorted(nb)
    entries = []                       # boundary in-edges, in TRC-style order
    for J in tls:
        for d in DIRS:
            if not nb[J][d].startswith("J"):
                entries.append(f"{nb[J][d]}_{J}")
    return {"R": R, "C": C, "nodes": nodes, "nb": nb, "tls": tls, "entries": entries}


def build(name, R, C):
    T = topology(R, C)
    nodes, nb = T["nodes"], T["nb"]
    nod = ["<nodes>"]
    for n, (x, y, k) in nodes.items():
        t = 'type="traffic_light" tl="%s"' % n if k == "tl" else 'type="priority"'
        nod.append(f'  <node id="{n}" x="{x}" y="{y}" {t}/>')
    nod.append("</nodes>")
    edges = set()
    for J, m in nb.items():
        for d, o in m.items():
            edges.add((o, J)); edges.add((J, o))
    edg = ["<edges>"] + [f'  <edge id="{a}_{b}" from="{a}" to="{b}" numLanes="2" speed="13.89"/>'
                         for a, b in sorted(edges)] + ["</edges>"]
    con = ["<connections>"]
    for J, m in nb.items():
        for d in DIRS:
            fr = f"{m[d]}_{J}"
            t = {k: f"{J}_{m[v]}" for k, v in TURN[d].items()}
            con.append(f'  <connection from="{fr}" to="{t["r"]}" fromLane="0" toLane="0"/>')
            con.append(f'  <connection from="{fr}" to="{t["s"]}" fromLane="1" toLane="1"/>')
            con.append(f'  <connection from="{fr}" to="{t["s"]}" fromLane="1" toLane="0"/>')
            con.append(f'  <connection from="{fr}" to="{t["l"]}" fromLane="1" toLane="1"/>')
    con.append("</connections>")
    base = NETDIR / name
    for ext, txt in (("nod", nod), ("edg", edg), ("con", con)):
        Path(f"{base}.{ext}.xml").write_text("\n".join(txt) + "\n")
    from sumo import SUMO_HOME
    subprocess.run([os.path.join(SUMO_HOME, "bin", "netconvert"), "-n", f"{base}.nod.xml",
                    "-e", f"{base}.edg.xml", "-x", f"{base}.con.xml", "-o", f"{base}.net.xml",
                    "--no-turnarounds", "true", "--tls.default-type", "static", "--tls.layout", "incoming",
                    "--tls.yellow.time", "3", "--tls.allred.time", "2", "--no-internal-links", "false"],
                   check=True)
    T2 = {k: v for k, v in T.items() if k != "nodes"}
    Path(f"{base}.topo.json").write_text(json.dumps(T2, indent=1))
    print("wrote", f"{base}.net.xml", len(T["tls"]), "intersections,", len(T["entries"]), "entries")


NETS = {"N1": (1, 3), "N2": (2, 3)}

if __name__ == "__main__":
    for n, (R, C) in NETS.items():
        build(n, R, C)
