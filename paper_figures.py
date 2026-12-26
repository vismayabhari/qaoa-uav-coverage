"""Single-column (3.45 in) figures for the IEEE paper, built from results/*.json."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from core.grid import Grid
from e1_quantum_cpp_rao import build_qubo, _degree_ok

S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"
INK2, GRID = "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 9.5, "axes.titlesize": 9.5, "axes.labelsize": 9.5, "legend.fontsize": 8.5,
                     "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "lines.linewidth": 1.4, "lines.markersize": 4})
W = 3.45
e1 = json.load(open("results/e1_quantum_cpp.json"))
e3 = json.load(open("results/e3_qaoa_methods.json"))


def save(fig, name):
    fig.tight_layout(pad=0.3)
    fig.savefig(f"figures/{name}.png", dpi=300)
    plt.close(fig)


# Fig. 1: optimal path vs degree-feasible subtour
g = Grid(3, 3)
A = e1["A_free"]
w = np.array(A["weights"]); s, t = g.nid(0, 0), g.nid(2, 2)
q = build_qubo(g, w, s, t, (), 2.0)
c = q.all_costs()
X = (np.arange(len(c))[:, None] >> np.arange(g.E)) & 1
cheat = [i for i in np.argsort(c) if _degree_ok(g, X[i], s, t, ()) and not g.is_path(X[i], s, t)][0]
fig, axs = plt.subplots(1, 2, figsize=(W, 1.55))
for ax, bits, title, col, ls in ((axs[0], A["best_path_bits"], "(a) optimal path", S1, "-"),
                                 (axs[1], X[cheat], "(b) path + separate loop", S2, "-")):
    for k, (a, b) in enumerate(g.edges):
        (r1, c1), (r2, c2) = g.nodes[a], g.nodes[b]
        on = bits[k]
        ax.plot([c1, c2], [r1, r2], color=col if on else GRID, lw=2.6 if on else 0.8, ls=ls, zorder=1)
    for v, (r, cc) in enumerate(g.nodes):
        ax.scatter(cc, r, s=28, color="black" if v in (s, t) else "white", edgecolor="black", lw=0.8, zorder=2)
    ax.text(-0.15, -0.28, "s", fontsize=7); ax.text(2.08, 2.25, "t", fontsize=7)
    ax.set(xlim=(-0.4, 2.4), ylim=(2.45, -0.45), aspect="equal"); ax.axis("off")
    ax.set_title(title, y=-0.2)
save(fig, "fig1_subtour")

# Fig. 2: P(optimal) vs depth, both instances
fig, axs = plt.subplots(1, 2, figsize=(W, 1.75), sharey=True)
for ax, key, title in zip(axs, ["A_free", "B_obstacle"], ["(a) no obstacle", "(b) centre obstacle"]):
    for meth, col, mk, lab in (("constrained", S1, "o", "SBF mixer"), ("penalty", S2, "s", "penalty QUBO")):
        rows = e1[key][meth]
        ax.plot([r["p"] for r in rows], [r["P_opt"] for r in rows], marker=mk, color=col, label=lab)
    ax.set(xlabel="QAOA depth p", xticks=[1, 2, 3], ylim=(0, 1))
    ax.set_title(title, y=-0.55)
axs[0].set_ylabel("P(optimal path)")
axs[0].legend(loc="upper left")
save(fig, "fig2_popt")

# Fig. 3: penalty sweep
fig, ax = plt.subplots(figsize=(W, 1.85))
for key, col, mk, lab in (("A_free", S1, "o", "no obstacle"), ("B_obstacle", S3, "s", "centre obstacle")):
    sw = e1[key]["penalty_sweep"]
    ax.plot([r["P"] for r in sw], [r["P_valid"] for r in sw], marker=mk, color=col, label=lab)
    bad = [r for r in sw if not r["ground_state_valid"]]
    ax.scatter([r["P"] for r in bad], [r["P_valid"] for r in bad], marker="x", color="black", s=30, zorder=3)
ax.scatter([], [], marker="x", color="black", label="ground state invalid")
ax.set(xscale="log", xlabel="penalty weight P", ylabel="P(full-coverage path)")
ax.set_xticks([0.25, 0.5, 1, 2, 4, 8]); ax.set_xticklabels(["0.25", "0.5", "1", "2", "4", "8"]); ax.minorticks_off()
ax.legend(loc="upper left")
save(fig, "fig3_penalty")

# Fig. 4: noise vs depth
d16 = e3["[16]"]
fig, axs = plt.subplots(1, 2, figsize=(W, 2.25), sharey=True)
for ax, name, title in zip(axs, ["chain-7", "moebius-6"], ["(a) chain, 7 nodes", "(b) Möbius ladder, 6 nodes"]):
    rows = d16[name]["rows"]
    ps = [r["p"] for r in rows]
    ax.plot(ps, [r["ar_ideal"] for r in rows], marker="o", color=S1, label="noiseless")
    ax.plot(ps, [r["ar_noisy"] for r in rows], marker="s", color=S2, label="device noise model")
    ax.axhline(d16[name]["random_guess_ar"], color=INK2, lw=0.8, ls="--")
    ax.set(xlabel="QAOA depth p", xticks=ps, ylim=(0.4, 1.02))
    ax.set_title(title, y=-0.55)
axs[0].set_ylabel("approximation ratio")
axs[0].text(1, 0.515, "random", fontsize=8, color=INK2)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2)
fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.9))
fig.savefig("figures/fig4_noise.png", dpi=300)
plt.close(fig)
print("paper figures written")
