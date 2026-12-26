"""E10 - Extra measurements requested by the RAIT 2027 reviewers (camera-ready). Reuses E1 unchanged.

1. P(full-coverage path) for the SBF mixer on instances A and B at p = 1..3, with the same instances, objective,
   optimiser and seeds as E1 (the P(opt) values are re-computed as a check against results/e1_quantum_cpp.json).
2. A gate-level construction of one SBF mixer layer for instance A, compiled for FakeTorino (optimization level 3),
   to set against the 89 two-qubit gates of one penalty-QUBO layer. Each unordered pair {x, F_c x} of valid paths
   becomes one multi-controlled RX: a CNOT ladder maps the four cell bits of x / F_c x to 0000 / 1000, and the
   rotation on the first cell bit is controlled by the other three cell bits and the eight remaining edge bits.
   The cell terms are applied one after another (first-order product, as for any non-commuting mixer).
3. Wilson 95% intervals for the coverage circuit on ibm_fez (first run 13 Oct, three repeats 26 Oct).

python e10_camera_ready.py  ->  results/e10_camera_ready.json
"""
import json, math
import numpy as np
import e1_quantum_cpp_rao as e1

OUT = {}


def sbf_full(g, w, s, t, blocked, p, best):
    """Same as e1.sbf_qaoa, but also returns P(full-coverage path that avoids the obstacle)."""
    space = sorted(e1.sbf_reachable(g, e1.initial_path(g, s, t, ()), s, t, ()))
    index = {x: i for i, x in enumerate(space)}
    m = len(space)
    H = np.zeros((m, m))
    for x in space:
        for c in range(len(g.cells)):
            y = g.sbf(x, c)
            if y in index:
                H[index[y], index[x]] = 1.0
    evals, evecs = np.linalg.eigh(H)
    obst = np.array([3.0 if (a in blocked or b in blocked) else 0.0 for a, b in g.edges])
    cost = np.array([e1.edge_cost(x, w + obst) - e1.R_COVER * sum(x) for x in space])
    cn = e1.normalise(cost)
    init = np.zeros(m, complex)
    init[index[e1.initial_path(g, s, t, ())]] = 1

    def state(th):
        psi = init.copy()
        for gm, bt in zip(th[:p], th[p:]):
            psi = psi * np.exp(-1j * gm * cn)
            psi = evecs @ (np.exp(-1j * bt * evals) * (evecs.T @ psi))
        return psi

    par = e1.optimise(lambda th: (np.abs(state(th)) ** 2) @ cn, 2 * p, seed=10 + p)
    pr = np.abs(state(par)) ** 2
    full = np.array([g.is_path(x, s, t, blocked) and g.covers_all(x, blocked) for x in space])
    legal = np.array([g.is_path(x, s, t, blocked) for x in space])
    return dict(p=p, P_opt=float(pr[index[best]]), P_full=float(pr[full].sum()),
                P_simple_avoiding_obstacle=float(pr[legal].sum()), n_full_in_space=int(full.sum()),
                subspace=m)


def sbf_gate_count(g, s, t):
    from qiskit import QuantumCircuit, transpile
    from qiskit.circuit.library import RXGate
    from qiskit_ibm_runtime.fake_provider import FakeTorino
    space = sorted(e1.sbf_reachable(g, e1.initial_path(g, s, t, ()), s, t, ()))
    sset = set(space)
    pairs = []
    for c, cell in enumerate(g.cells):
        done = set()
        for x in space:
            y = g.sbf(x, c)
            if y in sset and frozenset((x, y)) not in done:
                done.add(frozenset((x, y)))
                pairs.append((c, x))
    qc = QuantumCircuit(g.E)
    beta = 0.7                                                # any non-trivial angle; gate count does not depend on it
    for c, x in pairs:
        cell = g.cells[c]
        rest = [k for k in range(g.E) if k not in cell]
        flip = [k for k in cell if x[k]] + [k for k in rest if not x[k]]   # map x to all-zero on these bits
        for k in flip:
            qc.x(k)
        for k in cell[1:]:
            qc.cx(cell[0], k)                                 # 0000 / 1111 -> 0000 / 1000
        ctrl = cell[1:] + rest
        for k in ctrl:
            qc.x(k)                                           # control on the zero pattern
        qc.append(RXGate(2 * beta).control(len(ctrl)), ctrl + [cell[0]])
        for k in ctrl:
            qc.x(k)
        for k in cell[1:]:
            qc.cx(cell[0], k)
        for k in flip:
            qc.x(k)
    tq = transpile(qc, backend=FakeTorino(), optimization_level=3, seed_transpiler=7)
    ops = tq.count_ops()
    return dict(valid_paths=len(space), sbf_pairs=len(pairs), qubits=g.E, ancillas=0,
                two_qubit_gates_one_mixer_layer=int(sum(v for k, v in ops.items() if k in ("cz", "cx", "ecr"))),
                depth=int(tq.depth()))


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 5), round(c + h, 5)]


def main():
    ref = json.load(open("results/e1_quantum_cpp.json"))
    for name in ["A_free", "B_obstacle"]:                     # same order as E1, so the module RNG gives the same weights
        g, w, s, t, blocked = e1.make_instance(name)
        assert list(w) == ref[name]["weights"], "instance weights differ from E1"
        _, _, best, _ = e1.dfs_optimum(g, w, s, t, blocked)
        rows = [sbf_full(g, w, s, t, blocked, p, best) for p in (1, 2, 3)]
        for r, r0 in zip(rows, ref[name]["constrained"]):
            r["P_opt_E1"] = r0["P_opt"]
        OUT[name] = dict(sbf=rows, penalty_P_valid_full=[r["P_valid"] for r in ref[name]["penalty"]])
        print(name, [(r["p"], round(r["P_opt"], 4), round(r["P_opt_E1"], 4), round(r["P_full"], 4)) for r in rows])
    g = e1.Grid(3, 3)
    OUT["sbf_gates_A"] = sbf_gate_count(g, g.nid(0, 0), g.nid(2, 2))
    print("SBF gates", OUT["sbf_gates_A"])

    hw1 = json.load(open("results/hw_results.json"))
    first = [c for c in hw1["circuits"] if "coverage" in c["label"]]
    rep = json.load(open("results/hw_repeat.json"))
    rows = []
    for i, c in enumerate(rep["circuits"]):
        k1 = round(first[i]["hardware"]["p_valid"] * 4000) if first else None
        ks = [k1] + c["valid_shots"]
        rows.append(dict(p=i + 1, first_run=k1, first_run_wilson95=wilson(k1, 4000), repeats=c["valid_shots"],
                         repeats_pooled_wilson95=wilson(sum(c["valid_shots"]), 4000 * len(c["valid_shots"])),
                         all_four_pooled=sum(ks) / (4000 * len(ks)),
                         all_four_wilson95=wilson(sum(ks), 4000 * len(ks))))
    OUT["hardware_coverage_B"] = rows
    print(json.dumps(rows, indent=1))
    json.dump(OUT, open("results/e10_camera_ready.json", "w"), indent=1)


if __name__ == "__main__":
    main()
