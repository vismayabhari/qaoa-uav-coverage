# QAOA for Single-UAV Coverage Path Planning

Code and data for the paper

> B. M. Vismaya, S. Rajarajeswari and S. Chaudhari, "QAOA for Single-UAV Coverage Path Planning: Penalty QUBOs
> Versus Feasibility-Preserving Mixers Under NISQ Constraints," accepted at the 7th International Conference on
> Recent Advances in Information Technology (RAIT 2027), IIT (ISM) Dhanbad, March 2027.

The study re-implements the feasibility-preserving simultaneous-bit-flip (SBF) mixer QAOA of Rao et al. for coverage
path planning, builds the penalty QUBO on the same grid-edge encoding, compares the two on the same event (a
full-coverage path), reproduces four NISQ QAOA studies under IBM device noise models, and runs the circuits on the
156-qubit IBM processor `ibm_fez`.

## Contents

| File | What it produces | Paper |
|---|---|---|
| `core/grid.py` | Grid-edge encoding, valid-path checks, SBF moves | Sec. III-A |
| `core/qaoa_sim.py` | QUBO builder, NumPy statevector QAOA, Qiskit circuit | Sec. III |
| `e1_quantum_cpp_rao.py` | SBF mixer vs penalty QUBO on instances A and B, penalty sweep, DFS/SA baselines | Table I, Figs. 1–3 |
| `e10_camera_ready.py` | *P*(full) for the SBF mixer, ancilla-free SBF mixer gate count, Wilson intervals for hardware | Table I, Secs. IV-A, IV-F, IV-H |
| `e11_restricted_sbf.py` | SBF mixers restricted to subsets of the 2×2 cells: reach, gate count, *P*(full) | Table III |
| `e5_revision.py` | 19-instance benchmark, cycle-penalty formulations and their compiled gate counts | Sec. IV-B, Table II |
| `e3_qaoa_method_papers.py` | Reproductions of the four NISQ studies (noise vs depth, optimizers, angle transfer, fair sampling) | Table IV, Fig. 4 |
| `run_on_ibm.py` | Dry run on a fake IBM device, submission and collection of the hardware jobs | Table V |
| `hw_repeat.py` | Three repeated hardware runs of the coverage circuits | Sec. IV-H, Fig. 5 |
| `paper_figures.py` | Figures 1–4 of the paper from `results/*.json` | Figs. 1–4 |
| `fig5_hardware.py` | Hardware results on two days with Wilson 95% intervals | Fig. 5 |
| `results/` | All numbers reported in the paper, including raw hardware counts and job IDs | |

Reference labels inside the scripts follow an earlier draft: `[1]/[21]` = Rao et al. (paper refs [2], [12]),
`[16]` = Hatwar et al. ([18]), `[17]` = Niu and Todri-Sanial ([24]), `[18]` = Pelofske et al. ([21]).

## Reproducing the results

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt   # Windows: .venv\Scripts\pip
python e1_quantum_cpp_rao.py        # results/e1_quantum_cpp.json
python e10_camera_ready.py          # results/e10_camera_ready.json (re-uses e1, a few minutes)
python e11_restricted_sbf.py        # results/e11_restricted_sbf.json
python e5_revision.py all           # results/e5_revision.json, results/e5_summary.json
python e3_qaoa_method_papers.py     # results/e3_qaoa_methods.json
python paper_figures.py             # figures/ (Figs. 1-4)
python fig5_hardware.py             # figures/fig5_hardware.png
```

All simulations use fixed seeds. Shot sampling on the FakeTorino noise model and on hardware is not seeded, so those
values vary between runs by about the shot noise.

### IBM hardware (optional)

```bash
python run_on_ibm.py setup      # asks for your own IBM Quantum API key (hidden input) and stores it locally
python run_on_ibm.py dry-run    # free, local
python run_on_ibm.py submit     # uses QPU time
python run_on_ibm.py collect
```

No credentials are included in this repository. The hardware results reported in the paper are in `results/hw_*.json`.

Tested with Python 3.12, Qiskit 2.5, Qiskit Aer 0.17 and Qiskit IBM Runtime 0.50.

## License

MIT, see `LICENSE`.
