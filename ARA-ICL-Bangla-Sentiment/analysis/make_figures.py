#!/usr/bin/env python3
"""Paper figures from outputs/analysis (run analysis/run_analysis.py first) and outputs/predictions."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "outputs", "analysis"))
SRC = os.path.abspath(os.path.join(HERE, "..", "outputs"))
OUT = os.path.abspath(os.path.join(HERE, "..", "outputs", "figures"))
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 12, "axes.titlesize": 13,
                     "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12,
                     "legend.fontsize": 11, "savefig.dpi": 400, "axes.linewidth": 0.8})
MODELS = ["Qwen2.5-7B", "Gemma-2-2B", "Llama-3.2-3B"]
STRATS = ["Zero-shot", "Random", "BM25", "MiniLM", "BanglaBERT", "Hybrid", "ARA-ICL"]
COL = {"Qwen2.5-7B": "#1f5fa8", "Gemma-2-2B": "#d9822b", "Llama-3.2-3B": "#3a8d4f"}
ov = pd.read_csv(os.path.join(RES, "A_overall_metrics_recomputed.csv"))
get = lambda m, s, c: float(ov[(ov.Model == m) & (ov.Strategy == s)][c].iloc[0])

def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)

# ------------------------------------------------------------------ Fig 1: framework
def box(ax, x, y, w, h, text, fc, ec="#333333", fs=11, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.003,rounding_size=0.01",
                                fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", wrap=True)
def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.1, color="#222222"))
def panel(ax, x, y, w, h, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.005,rounding_size=0.01",
                                fc="none", ec="#555555", lw=0.9, ls=(0, (4, 3))))
    ax.text(x + 0.01, y + h - 0.012, title, ha="left", va="top", fontsize=12, fontweight="bold")

fig, ax = plt.subplots(figsize=(11, 9.6)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
Y, B, G, P, O = "#fde9c9", "#d6e6f7", "#d9eedb", "#e7dcf0", "#fff4cc"
panel(ax, 0.01, 0.855, 0.98, 0.135, "(a) Data preparation")
box(ax, 0.03, 0.875, 0.2, 0.07, "Bangla drama-review corpus\n11,807 comments", Y, fs=10.5)
box(ax, 0.28, 0.875, 0.2, 0.07, "Cleaning, exact-duplicate\nremoval, normalisation", Y)
box(ax, 0.53, 0.875, 0.2, 0.07, "10,700 samples\nstratified 80/20 split", Y)
box(ax, 0.78, 0.875, 0.19, 0.07, "Train 8,560 (retrieval pool)\nTest 2,140 (evaluation only)", Y, fs=10)
for a, b in [(0.23, 0.28), (0.48, 0.53), (0.73, 0.78)]:
    arrow(ax, a, 0.91, b, 0.91)
panel(ax, 0.01, 0.62, 0.98, 0.22, "(b) Retrieval: top-20 candidates per test query from the training pool only")
box(ax, 0.03, 0.70, 0.215, 0.075, "BM25 (lexical)\nwhitespace tokens", B)
box(ax, 0.265, 0.70, 0.215, 0.075, "MiniLM (dense)\ncosine similarity", B)
box(ax, 0.50, 0.70, 0.215, 0.075, "BanglaBERT (contextual)\ncosine similarity", B)
box(ax, 0.745, 0.635, 0.225, 0.15, "Hybrid fusion (Eq. 3)\nmin–max normalise each\nretriever's top-20, average\n(weights 1/3), re-rank", B)
for x in (0.1375, 0.3725, 0.6075):
    ax.plot([x, x], [0.70, 0.665], color="#222", lw=1.0)
ax.plot([0.1375, 0.6075], [0.665, 0.665], color="#222", lw=1.0)
arrow(ax, 0.6075, 0.665, 0.745, 0.665)
ax.text(0.03, 0.645, "Fixed-k baselines use the top-4 of each ranking (BM25, MiniLM, BanglaBERT, Hybrid)",
        fontsize=10, style="italic")
panel(ax, 0.01, 0.255, 0.60, 0.35, "(c) ARA-ICL: confidence-gated demonstration budget")
box(ax, 0.04, 0.495, 0.54, 0.055, "Hybrid top-20 scores  s₁ ≥ s₂ ≥ … ≥ s₂₀  (only the hybrid ranking is used)", G, fs=10.5)
box(ax, 0.04, 0.39, 0.54, 0.075,
    "Retrieval confidence (Eq. 4)\nc(q) = 0.4·s₁ + 0.3·mean(s₁…s₅) + 0.2·(s₁ − s₂) + 0.1·Var(s₁…s₂₀)", G, fs=10.5)
box(ax, 0.04, 0.27, 0.54, 0.09,
    "Shot-count rule (Eq. 5): higher confidence → fewer demonstrations\nk = 2 if c ≥ 0.85;  4 if c ≥ 0.70;  6 if c ≥ 0.55;  8 otherwise\n(observed: k = 8 for 96.9 %, k = 6 for 3.1 %; k = 2, 4 never reached)", G, fs=10.5)
arrow(ax, 0.31, 0.495, 0.31, 0.468); arrow(ax, 0.31, 0.39, 0.31, 0.363)
ax.plot([0.857, 0.857], [0.632, 0.612], color="#222", lw=1.0); ax.plot([0.857, 0.53], [0.612, 0.612], color="#222", lw=1.0)
arrow(ax, 0.53, 0.612, 0.53, 0.553)
panel(ax, 0.63, 0.255, 0.36, 0.35, "(d) Prompting and inference")
box(ax, 0.65, 0.465, 0.32, 0.075, "Unified instruction prompt (Fig. 2)\ntop-k(q) hybrid demonstrations", O, fs=10.5)
arrow(ax, 0.585, 0.315, 0.645, 0.49)
box(ax, 0.65, 0.345, 0.32, 0.09, "One instruction-tuned LLM per run\n(alternatives, evaluated separately)\n4-bit NF4, greedy decoding", P, fs=10.5)
arrow(ax, 0.81, 0.462, 0.81, 0.438)
box(ax, 0.655, 0.275, 0.095, 0.045, "Qwen2.5-7B", P, fs=9.5)
box(ax, 0.762, 0.275, 0.095, 0.045, "Gemma-2-2B", P, fs=9.5)
box(ax, 0.869, 0.275, 0.098, 0.045, "Llama-3.2-3B", P, fs=9.5)
panel(ax, 0.01, 0.02, 0.98, 0.215, "(e) Evaluation")
box(ax, 0.03, 0.06, 0.22, 0.11, "Label parsing\n(unparseable output\n= error)", "#eeeeee", fs=10.5)
box(ax, 0.28, 0.06, 0.22, 0.11, "Accuracy, macro/weighted\nP-R-F1, confusion matrices,\nlatency", "#eeeeee", fs=10.5)
box(ax, 0.53, 0.06, 0.22, 0.11, "95 % bootstrap CIs,\nMcNemar tests\n(Holm-adjusted)", "#eeeeee", fs=10.5)
box(ax, 0.78, 0.06, 0.19, 0.11, "Near-duplicate-\nfiltered test split\n(n = 1,881)", "#eeeeee", fs=10.5)
for a, b in [(0.25, 0.28), (0.50, 0.53), (0.75, 0.78)]:
    arrow(ax, a, 0.115, b, 0.115)
arrow(ax, 0.81, 0.272, 0.81, 0.175)
save(fig, "fig1_framework.png")

# ------------------------------------------------------------------ Fig 3: accuracy heatmap (recomputed)
M = np.array([[get(m, s, "Accuracy") * 100 for s in STRATS] for m in MODELS])
fig, ax = plt.subplots(figsize=(10, 3.6))
im = ax.imshow(M, cmap="YlGnBu", vmin=78, vmax=92, aspect="auto")
for i in range(3):
    for j in range(7):
        v = M[i, j]; ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=12,
                             color="white" if v > 86.5 else "black")
ax.set_xticks(range(7)); ax.set_xticklabels(STRATS); ax.set_yticks(range(3)); ax.set_yticklabels(MODELS)
cb = fig.colorbar(im, ax=ax, pad=0.015); cb.set_label("Accuracy (%)")
save(fig, "fig3_heatmap_accuracy.png")

# ------------------------------------------------------------------ Fig 4: metric heatmap (macro)
rows, lab = [], []
for m in MODELS:
    for s in STRATS:
        rows.append([get(m, s, c) * 100 for c in ("Accuracy", "Macro P", "Macro R", "Macro F1")]); lab.append(f"{m} · {s}")
R = np.array(rows)
fig, ax = plt.subplots(figsize=(7.6, 10.5))
im = ax.imshow(R, cmap="YlGnBu", vmin=74, vmax=93, aspect="auto")
for i in range(R.shape[0]):
    for j in range(4):
        ax.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center", fontsize=11, color="white" if R[i, j] > 87.5 else "black")
ax.set_xticks(range(4)); ax.set_xticklabels(["Accuracy", "Macro-P", "Macro-R", "Macro-F1"])
ax.set_yticks(range(len(lab))); ax.set_yticklabels(lab, fontsize=11)
for k in (6.5, 13.5):
    ax.axhline(k, color="white", lw=3)
cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.05); cb.set_label("Score (%)")
save(fig, "fig4_heatmap_metrics.png")

# ------------------------------------------------------------------ Fig 5: macro-F1 bars with 95% CI
fig, ax = plt.subplots(figsize=(10, 4.6)); x = np.arange(7); w = 0.27
for i, m in enumerate(MODELS):
    v = np.array([get(m, s, "Macro F1") for s in STRATS]) * 100
    lo = v - np.array([get(m, s, "F1 CI low") for s in STRATS]) * 100
    hi = np.array([get(m, s, "F1 CI high") for s in STRATS]) * 100 - v
    ax.bar(x + (i - 1) * w, v, w, yerr=[lo, hi], capsize=2.5, label=m, color=COL[m], edgecolor="white",
           error_kw=dict(lw=0.9, ecolor="#222"))
ax.set_xticks(x); ax.set_xticklabels(STRATS); ax.set_ylabel("Macro-F1 (%)"); ax.set_ylim(72, 94)
ax.yaxis.grid(True, ls="--", alpha=0.4); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(ncol=3, frameon=False, loc="upper left")
save(fig, "fig5_macrof1_ci.png")

# ------------------------------------------------------------------ Fig 6: confusion matrices
cm = pd.read_csv(os.path.join(RES, "A_confusion_matrices.csv"))
sel = [("Qwen2.5-7B", "BM25"), ("Gemma-2-2B", "BM25"), ("Llama-3.2-3B", "Random"),
       ("Qwen2.5-7B", "ARA-ICL"), ("Gemma-2-2B", "ARA-ICL"), ("Llama-3.2-3B", "ARA-ICL")]
fig, axes = plt.subplots(2, 3, figsize=(12, 7.2))
for ax, (m, s) in zip(axes.ravel(), sel):
    d = cm[(cm.Model == m) & (cm.Strategy == s)].set_index("True")
    A = d.loc[["Negative", "Positive"], ["Pred Negative", "Pred Positive", "Invalid"]].values
    ax.imshow(A / A.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(3):
            ax.text(j, i, f"{A[i, j]}\n({A[i, j] / A[i].sum() * 100:.1f}%)", ha="center", va="center", fontsize=11,
                    color="white" if A[i, j] / A[i].sum() > 0.6 else "black")
    ax.set_xticks(range(3)); ax.set_xticklabels(["Negative", "Positive", "Invalid"])
    ax.set_yticks(range(2)); ax.set_yticklabels(["Negative", "Positive"])
    ax.set_title(f"{m} · {s}"); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
fig.tight_layout()
save(fig, "fig6_confusion_matrices.png")

# ------------------------------------------------------------------ Fig 7: confidence analysis
conf = np.load(os.path.join(RES, "D_conf.npy"))
q = pd.read_csv(os.path.join(RES, "D_accuracy_by_confidence_quintile.csv"))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1, 1.15]})
a1.hist(conf, bins=45, color="#7a9cc6", edgecolor="white")
a1.axvline(0.55, color="#c0392b", ls="--", lw=1.4); a1.text(0.555, a1.get_ylim()[1] * 0.85, "τ = 0.55\n(k = 6 above,\n k = 8 below)",
                                                            color="#c0392b", fontsize=11)
a1.set_xlabel("Retrieval confidence c(q)"); a1.set_ylabel("Number of test queries"); a1.set_title("(a) Distribution of c(q)")
xq = np.arange(1, 6)
for m in MODELS:
    a2.plot(xq, q[f"{m} ARA acc"] * 100, marker="o", color=COL[m], label=f"{m} (ARA-ICL accuracy)")
a2.plot(xq, q["Neighbour agreement (top-8)"] * 100, marker="s", ls="--", color="#555", label="Label agreement of top-8 neighbours")
a2.set_xticks(xq); a2.set_xticklabels([f"Q{i}\n{r}" for i, r in zip(xq, q["c(q) range"])], fontsize=10)
a2.set_xlabel("c(q) quintile (range)"); a2.set_ylabel("%"); a2.set_title("(b) Accuracy by confidence quintile")
a2.yaxis.grid(True, ls="--", alpha=0.4); a2.legend(frameon=False, fontsize=10, loc="upper left")
for a in (a1, a2):
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
fig.tight_layout()
save(fig, "fig7_confidence_analysis.png")

# ------------------------------------------------------------------ Fig 8: latency
def load_pred(mk, sk):
    for name in (f"{mk}_{sk}.csv",):
        p = os.path.join(SRC, "predictions", name)
        if os.path.exists(p):
            return pd.read_csv(p, encoding="utf-8-sig")
mk = {"Qwen2.5-7B": "qwen", "Gemma-2-2B": "gemma", "Llama-3.2-3B": "llama"}
sk = {"Zero-shot": "zero", "Random": "random", "BM25": "bm25", "MiniLM": "minilm", "BanglaBERT": "banglabert",
      "Hybrid": "hybrid", "ARA-ICL": "ara_icl"}
eff = pd.read_csv(os.path.join(RES, "F_latency_vs_prompt_length.csv"))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
pos = np.arange(7)
for i, m in enumerate(MODELS):
    data = [load_pred(mk[m], sk[s]).inference_time.values for s in STRATS]
    bp = a1.boxplot(data, positions=pos + (i - 1) * 0.27, widths=0.22, patch_artist=True, showfliers=False)
    for b in bp["boxes"]:
        b.set(facecolor=COL[m], alpha=0.75)
    for med in bp["medians"]:
        med.set(color="black")
a1.set_xticks(pos); a1.set_xticklabels(STRATS); a1.set_ylabel("Inference time per sample (s)")
a1.set_title("(a) Per-sample latency (outliers hidden)")
a1.legend([Line2D([0], [0], color=COL[m], lw=8) for m in MODELS], MODELS, frameon=False, loc="upper left")
mk_s = {"Zero-shot": "o", "Random": "v", "BM25": "s", "MiniLM": "^", "BanglaBERT": "D", "Hybrid": "P", "ARA-ICL": "*"}
for m in MODELS:
    e = eff[eff.Model == m]
    xs = np.linspace(50, 950, 10); a2.plot(xs, e["intercept (s)"].iloc[0] + e["slope (ms/token)"].iloc[0] / 1000 * xs,
                                           color=COL[m], lw=1, alpha=0.6)
    for _, r in e.iterrows():
        a2.scatter(r["Mean prompt tokens"], r["Observed mean time (s)"], marker=mk_s[r.Strategy], s=90 if r.Strategy == "ARA-ICL" else 45,
                   color=COL[m], edgecolor="black", lw=0.5, zorder=3)
a2.set_xlabel("Mean prompt length (model tokens)"); a2.set_ylabel("Mean inference time (s)")
a2.set_title("(b) Latency vs. prompt length")
a2.legend([Line2D([0], [0], marker=mk_s[s], color="grey", ls="", markersize=8) for s in STRATS], STRATS,
          frameon=False, fontsize=10, loc="upper left")
for a in (a1, a2):
    a.yaxis.grid(True, ls="--", alpha=0.4); a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
fig.tight_layout()
save(fig, "fig8_latency.png")

# ------------------------------------------------------------------ Fig 9: accuracy vs latency (no overlapping labels)
fig, ax = plt.subplots(figsize=(8.6, 5.4))
for m in MODELS:
    for s in STRATS:
        ax.scatter(get(m, s, "Mean time (s)"), get(m, s, "Accuracy") * 100, marker=mk_s[s],
                   s=170 if s == "ARA-ICL" else 75, color=COL[m], edgecolor="black", lw=0.6, zorder=3)
ax.annotate("Qwen2.5-7B · BM25", xy=(get("Qwen2.5-7B", "BM25", "Mean time (s)"), get("Qwen2.5-7B", "BM25", "Accuracy") * 100),
            xytext=(0.75, 91.6), fontsize=11, arrowprops=dict(arrowstyle="->", lw=0.8))
ax.set_xlabel("Mean inference time per sample (s)"); ax.set_ylabel("Accuracy (%)")
ax.yaxis.grid(True, ls="--", alpha=0.4); ax.xaxis.grid(True, ls="--", alpha=0.4); ax.set_axisbelow(True)
h1 = [Line2D([0], [0], marker="o", color=COL[m], ls="", markersize=9) for m in MODELS]
h2 = [Line2D([0], [0], marker=mk_s[s], color="grey", markeredgecolor="black", ls="", markersize=9) for s in STRATS]
l1 = ax.legend(h1, MODELS, title="Model (colour)", frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.0))
ax.add_artist(l1)
ax.legend(h2, STRATS, title="Strategy (marker)", frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
save(fig, "fig9_accuracy_vs_latency.png")
print("figures ->", OUT)
