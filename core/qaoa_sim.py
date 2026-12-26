"""Shared tools: QUBO handling, a fast statevector QAOA simulator, and a Qiskit
circuit builder for noisy runs on fake IBM backends.

Bit convention: for basis index i, variable k has value (i >> k) & 1.
"""
import numpy as np


# ---------------------------------------------------------------- QUBO utils
class QUBO:
    """f(x) = sum_i h[i] x_i + sum_{i<j} J[(i,j)] x_i x_j + const,  x in {0,1}^n"""

    def __init__(self, n):
        self.n = n
        self.h = np.zeros(n)
        self.J = {}
        self.const = 0.0

    def add_linear(self, i, w):
        self.h[i] += w

    def add_quad(self, i, j, w):
        if i == j:                     # x_i^2 = x_i
            self.h[i] += w
            return
        key = (min(i, j), max(i, j))
        self.J[key] = self.J.get(key, 0.0) + w

    def add_squared_penalty(self, idx, coefs, target, P):
        """Adds P * (sum_k coefs[k] x_idx[k] - target)^2."""
        for a, ca in zip(idx, coefs):
            self.add_linear(a, P * (ca * ca - 2 * target * ca))
        for u in range(len(idx)):
            for v in range(u + 1, len(idx)):
                self.add_quad(idx[u], idx[v], 2 * P * coefs[u] * coefs[v])
        self.const += P * target * target

    def all_costs(self):
        """Cost of every bitstring (length 2^n vector)."""
        N = 1 << self.n
        idx = np.arange(N)
        X = ((idx[:, None] >> np.arange(self.n)) & 1).astype(float)
        c = X @ self.h + self.const
        for (i, j), w in self.J.items():
            c += w * X[:, i] * X[:, j]
        return c

    def to_ising(self):
        """x = (1 - z)/2.  Returns (lin, quad, offset) for E = sum lin_i z_i + sum quad_ij z_i z_j + offset."""
        lin = -self.h / 2.0
        offset = self.const + self.h.sum() / 2.0
        quad = {}
        for (i, j), w in self.J.items():
            quad[(i, j)] = w / 4.0
            lin[i] -= w / 4.0
            lin[j] -= w / 4.0
            offset += w / 4.0
        return lin, quad, offset


def bits(i, n):
    return [(i >> k) & 1 for k in range(n)]


# ------------------------------------------------- fast statevector simulator
def _apply_rx_all(psi, n, beta):
    """Applies exp(-i beta X) to every qubit."""
    c, s = np.cos(beta), -1j * np.sin(beta)
    psi = psi.reshape([2] * n)
    for ax in range(n):
        psi = np.moveaxis(psi, ax, 0)
        a, b = psi[0].copy(), psi[1].copy()
        psi[0] = c * a + s * b
        psi[1] = s * a + c * b
        psi = np.moveaxis(psi, 0, ax)
    return psi.reshape(-1)


def qaoa_state(costs, gammas, betas, mixer="x", init=None):
    """Standard (X) mixer or Grover mixer QAOA on a diagonal cost vector."""
    N = len(costs)
    n = int(np.log2(N))
    psi = np.full(N, 1 / np.sqrt(N), dtype=complex) if init is None else init.astype(complex)
    plus = np.full(N, 1 / np.sqrt(N), dtype=complex)
    for g, b in zip(gammas, betas):
        psi = psi * np.exp(-1j * g * costs)
        if mixer == "x":
            psi = _apply_rx_all(psi, n, b)
        elif mixer == "grover":       # exp(-i b |+><+|) = I + (e^{-ib} - 1)|+><+|
            psi = psi + (np.exp(-1j * b) - 1) * plus * (plus.conj() @ psi)
        else:
            raise ValueError(mixer)
    return psi


def qaoa_probs(costs, params, mixer="x"):
    p = len(params) // 2
    psi = qaoa_state(costs, params[:p], params[p:], mixer)
    return np.abs(psi) ** 2


def expectation(costs, params, shots=None, rng=None, mixer="x"):
    """Exact <C>, or a shot-sampled estimate when shots is given."""
    pr = qaoa_probs(costs, params, mixer)
    if shots is None:
        return float(pr @ costs)
    rng = rng or np.random.default_rng()
    s = rng.choice(len(costs), size=shots, p=pr / pr.sum())
    return float(costs[s].mean())


def normalise(costs):
    """Scales costs so gamma lives in a similar range for every problem."""
    span = costs.max() - costs.min()
    return costs / span if span > 0 else costs


# ------------------------------------------------- Qiskit circuit (for noise)
def qaoa_circuit(lin, quad, gammas, betas, n, scale=1.0):
    """QAOA circuit for an Ising Hamiltonian, measured on all qubits."""
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for g, b in zip(gammas, betas):
        for (i, j), w in quad.items():
            if abs(w) > 1e-12:
                qc.rzz(2 * g * w * scale, i, j)
        for i in range(n):
            if abs(lin[i]) > 1e-12:
                qc.rz(2 * g * lin[i] * scale, i)
        for i in range(n):
            qc.rx(2 * b, i)
    qc.measure_all()
    return qc


def counts_to_probs(counts, n):
    """Qiskit bitstrings are little-endian: last char is qubit 0."""
    pr = np.zeros(1 << n)
    tot = sum(counts.values())
    for k, v in counts.items():
        pr[int(k.replace(" ", ""), 2)] += v / tot
    return pr
