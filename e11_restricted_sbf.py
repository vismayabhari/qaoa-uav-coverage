"""E11 - SBF mixers restricted to a subset of the 2x2 cells (RAIT 2027 reviewer question 2), instance A.

For every non-empty subset of the four cells of the 3x3 grid: the valid paths reachable from the initial path with
flips of those cells only, how many of them cover every node, the compiled two-qubit gate count of one mixer layer
(same ancilla-free construction and FakeTorino settings as E10), and P(full)/P(opt) at p = 1..3 in ideal simulation
with the E1 objective (2), optimiser and seeds. Reuses E1 and E10 unchanged.

python e11_restricted_sbf.py  ->  results/e11_restricted_sbf.json
"""
import itertools, json
import numpy as np
import e1_quantum_cpp_rao as e1


def reachable(g, start, s, t, cells):
    seen, frontier = {start}, [start]
    while frontier:
        nxt = []
        for x in frontier:
            for c in cells:
                y = g.sbf(x, c)
                if y not in seen and g.is_path(y, s, t, ()):
                    seen.add(y)
                    nxt.append(y)
        frontier = nxt
    return seen


def qaoa_restricted(g, w, s, t, cells, p, best):
    space = sorted(reachable(g, e1.initial_path(g, s, t, ()), s, t, cells))
    index = {x: i for i, x in enumerate(space)}
    m = len(space)
    H = np.zeros((m, m))
    for x in space:
        for c in cells:
            y = g.sbf(x, c)
            if y in index:
                H[index[y], index[x]] = 1.0
    evals, evecs = np.linalg.eigh(H)
    cost = np.array([e1.edge_cost(x, w) - e1.R_COVER * sum(x) for x in space])
    cn = e1.normalise(cost) if np.ptp(cost) > 0 else np.zeros(m)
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
    full = np.array([g.covers_all(x, ()) for x in space])
    return dict(p=p, P_full=float(pr[full].sum()), P_opt=float(pr[index[best]]) if best in index else 0.0)


def gate_count(g, s, t, cells):
    from qiskit import QuantumCircuit, transpile
    from qiskit.circuit.library import RXGate
    from qiskit_ibm_runtime.fake_provider import FakeTorino
    space = sorted(reachable(g, e1.initial_path(g, s, t, ()), s, t, cells))
    sset, pairs = set(space), []
    for c in cells:
        done = set()
        for x in space:
            y = g.sbf(x, c)
            if y in sset and frozenset((x, y)) not in done:
                done.add(frozenset((x, y)))
                pairs.append((c, x))
    qc = QuantumCircuit(g.E)
    for c, x in pairs:                                        # identical construction to e10_camera_ready.sbf_gate_count
        cell = g.cells[c]
        rest = [k for k in range(g.E) if k not in cell]
        flip = [k for k in cell if x[k]] + [k for k in rest if not x[k]]
        for k in flip:
            qc.x(k)
        for k in cell[1:]:
            qc.cx(cell[0], k)
        ctrl = cell[1:] + rest
        for k in ctrl:
            qc.x(k)
        qc.append(RXGate(1.4).control(len(ctrl)), ctrl + [cell[0]])
        for k in ctrl:
            qc.x(k)
        for k in cell[1:]:
            qc.cx(cell[0], k)
        for k in flip:
            qc.x(k)
    if not pairs:
        return 0, 0
    tq = transpile(qc, backend=FakeTorino(), optimization_level=3, seed_transpiler=7)
    return len(pairs), int(sum(v for k, v in tq.count_ops().items() if k in ("cz", "cx", "ecr")))


def main():
    ref = json.load(open("results/e1_quantum_cpp.json"))
    g, w, s, t, blocked = e1.make_instance("A_free")
    assert list(w) == ref["A_free"]["weights"]
    _, _, best, _ = e1.dfs_optimum(g, w, s, t, blocked)
    rows = []
    for k in range(1, len(g.cells) + 1):
        for cells in itertools.combinations(range(len(g.cells)), k):
            space = reachable(g, e1.initial_path(g, s, t, ()), s, t, cells)
            n_full = sum(g.covers_all(x, ()) for x in space)
            pairs, gates = gate_count(g, s, t, cells)
            q = [qaoa_restricted(g, w, s, t, cells, p, best) for p in (1, 2, 3)] if len(space) > 1 else []
            rows.append(dict(cells=list(cells), n_cells=k, reachable=len(space), reachable_full=int(n_full),
                             best_reachable=best in space, pairs=pairs, two_qubit_gates=gates, qaoa=q))
            print(cells, len(space), n_full, pairs, gates, [round(r["P_full"], 3) for r in q])
    json.dump(dict(instance="A_free", rows=rows), open("results/e11_restricted_sbf.json", "w"), indent=1)


if __name__ == "__main__":
    main()
