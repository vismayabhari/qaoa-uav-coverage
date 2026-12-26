"""Fig. 5: coverage circuit (instance B, penalty QUBO) - noiseless, FakeTorino and ibm_fez on two days, Wilson 95% CIs."""
import json, math, sys, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
root = os.path.dirname(os.path.abspath(__file__)); out = os.path.join(root, "figures", "fig5_hardware.png")
S1, S2, S3, S4 = "#2a78d6", "#eb6834", "#1baf7a", "#8a5cd1"
INK2, GRID = "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 9.5, "axes.labelsize": 9.5, "legend.fontsize": 8.5, "xtick.labelsize": 8.5,
                     "ytick.labelsize": 8.5, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "lines.linewidth": 1.4, "lines.markersize": 4})
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h
e10 = json.load(open(os.path.join(root, "results", "e10_camera_ready.json")))["hardware_coverage_B"]
ps = [1, 2, 3]
noiseless = [5.8, 14.1, 14.3]; fake = [3.4, 6.0, 4.0]
k1 = [r["first_run"] for r in e10]; kr = [sum(r["repeats"]) for r in e10]; nr = [4000 * len(r["repeats"]) for r in e10]
fig, ax = plt.subplots(figsize=(3.45, 2.45))
ax.plot(ps, noiseless, marker="o", color=S1, label="noiseless")
ax.plot(ps, fake, marker="s", color=S2, label="FakeTorino noise model")
for ks, ns, col, mk, lab, dx in ((k1, [4000] * 3, S3, "^", "ibm_fez, 13 Oct (1 run)", -0.06),
                                 (kr, nr, S4, "D", "ibm_fez, 26 Oct (3 runs pooled)", 0.06)):
    y = [100 * k / n for k, n in zip(ks, ns)]
    lo = [100 * (k / n - wilson(k, n)[0]) for k, n in zip(ks, ns)]
    hi = [100 * (wilson(k, n)[1] - k / n) for k, n in zip(ks, ns)]
    ax.errorbar([p + dx for p in ps], y, yerr=[lo, hi], marker=mk, color=col, label=lab, capsize=2.5, lw=1.4)
ax.set(xlabel="QAOA depth p", ylabel="P(full-coverage path) (%)", xticks=ps, ylim=(0, 16))
h, l = ax.get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=2, handlelength=1.5, columnspacing=0.8, fontsize=7.8)
fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.8))
fig.savefig(out, dpi=300)
print("fig5 written")
