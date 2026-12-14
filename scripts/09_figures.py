"""
09_figures.py

Generates all manuscript figures at 600 dpi, as vector PDFs and PNGs, into
figures/. RSC accepts .tif, .eps or .pdf at 600 dpi or greater; submit the
PDFs.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA = Path("data")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 600, "savefig.dpi": 600,
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.bbox": "tight",
})


def save(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{stem}.{ext}")
    plt.close(fig)
    print(f"  wrote figures/{stem}.png and .pdf")


# ---------------------------------------------------------------- Figure 1
def figure1():
    df = pd.read_csv(DATA / "htert_curated_dataset.csv")
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.6))
    ax[0].hist(df["pIC50"], bins=30, color="#4878A8", edgecolor="white")
    med = df["pIC50"].median()
    ax[0].axvline(med, color="#C44E52", ls="--", lw=2)
    ax[0].set_ylim(0, ax[0].get_ylim()[1] * 1.15)
    ax[0].annotate(f"median {med:.2f}", xy=(med, ax[0].get_ylim()[1] * 0.95),
                   xytext=(6, 0), textcoords="offset points", color="#C44E52")
    ax[0].set_xlabel("pIC$_{50}$  ($-$log$_{10}$ IC$_{50}$ [M])")
    ax[0].set_ylabel("Compounds")
    ax[0].set_title(f"hTERT IC$_{{50}}$ potency distribution (n={len(df)})")

    cov = df["n_measurements"].clip(upper=5).value_counts().sort_index()
    labels = [str(int(i)) if i < 5 else "5+" for i in cov.index]
    ax[1].bar(labels, cov.values, color="#6ACC65", edgecolor="white")
    ax[1].set_xlabel("Measurements per compound")
    ax[1].set_ylabel("Compounds")
    ax[1].set_title("Replicate coverage")
    save(fig, "fig1_data_curation_summary")


# ---------------------------------------------------------------- Figure 2
def figure2():
    mat = pd.read_csv(DATA / "benchmark_matrix.csv", index_col=0)
    mat = mat[["Fingerprint", "Descriptor", "Union"]]
    sel = json.load(open(DATA / "selected_model.json"))
    order = mat.max(axis=1).sort_values(ascending=False).index
    mat = mat.loc[order]

    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    im = ax.imshow(mat.values, cmap="viridis", aspect="auto")
    ax.set_xticks(range(mat.shape[1]), mat.columns)
    ax.set_yticks(range(mat.shape[0]), mat.index)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.values[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center",
                    color="white" if v < mat.values.max() * 0.6 else "black")
    ri = list(mat.index).index(sel["algorithm"])
    ci = list(mat.columns).index(sel["features"])
    ax.add_patch(plt.Rectangle((ci - .5, ri - .5), 1, 1,
                               fill=False, edgecolor="#C44E52", lw=3))
    ax.set_title("Algorithm $\\times$ feature-set benchmark\n"
                 "identical tuning budget per cell (red box = selected)")
    fig.colorbar(im, ax=ax, label="Best cross-validated $R^2$")
    save(fig, "fig2_benchmark_heatmap")


# ---------------------------------------------------------------- Figure 3
def figure3():
    obs = np.load(DATA / "y_test_true.npy")
    pred = np.load(DATA / "y_test_pred.npy")
    perm = np.load(DATA / "yscramble_fixed.npy")
    s = json.load(open(DATA / "validation_summary.json"))

    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.8))
    ax[0].scatter(obs, pred, s=26, alpha=.65, color="#4878A8",
                  edgecolor="none")
    lims = [min(obs.min(), pred.min()) - .2, max(obs.max(), pred.max()) + .2]
    ax[0].plot(lims, lims, ls="--", color="grey", lw=1)
    ax[0].set_xlim(lims); ax[0].set_ylim(lims)
    ax[0].set_xlabel("Observed pIC$_{50}$")
    ax[0].set_ylabel("Predicted pIC$_{50}$")
    ax[0].set_title(f"Held-out test set (n={len(obs)})")
    h = s["held_out"]
    ax[0].text(.04, .96, f"$R^2$ = {h['R2']:.3f}\nRMSE = {h['RMSE']:.3f}\n"
                         f"MAE = {h['MAE']:.3f}",
               transform=ax[0].transAxes, va="top",
               bbox=dict(boxstyle="round", fc="white", ec="grey"))

    ys = s["yscramble_fixed"]
    ax[1].hist(perm, bins=35, color="#AAAAAA", edgecolor="white",
               label=f"Permuted labels (n={ys['n_permutations']})")
    ax[1].axvline(h["R2"], color="#C44E52", lw=2.5,
                  label=f"True model ($R^2$={h['R2']:.3f})")
    ax[1].set_xlabel("Held-out $R^2$")
    ax[1].set_ylabel("Count")
    ax[1].set_title(f"y-scrambling null (p = 1/{len(perm) + 1})")
    ax[1].set_ylim(0, ax[1].get_ylim()[1] * 1.4)
    ax[1].legend(loc="upper center", frameon=False)
    save(fig, "fig3_validation_report")


# ---------------------------------------------------------------- Figure 4
def figure4():
    imp = pd.read_csv(DATA / "feature_importance.csv").head(15)
    direc = pd.read_csv(DATA / "feature_direction.csv")

    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.8))
    fig.subplots_adjust(wspace=0.6)
    colors = ["#DD8452" if k == "Fingerprint bit" else "#4878A8"
              for k in imp["Kind"]]
    ypos = np.arange(len(imp))[::-1]
    ax[0].barh(ypos, imp["Importance"], xerr=imp["Std"],
               color=colors, error_kw=dict(lw=.8, ecolor="grey"))
    ax[0].set_yticks(ypos, imp["Feature"])
    ax[0].set_xlabel("Permutation importance ($\\Delta R^2$)")
    ax[0].set_title("Top 15 features (held-out test)")
    ax[0].legend(handles=[
        plt.Rectangle((0, 0), 1, 1, color="#4878A8", label="Descriptor"),
        plt.Rectangle((0, 0), 1, 1, color="#DD8452", label="Fingerprint bit")],
        loc="lower right", frameon=False)

    d = direc.sort_values("spearman_rho", ascending=False)
    yp = np.arange(len(d))[::-1]
    ax[1].barh(yp, d["spearman_rho"],
               color=["#999999" if pv >= 0.05
                      else ("#55A868" if v > 0 else "#C44E52")
                      for v, pv in zip(d["spearman_rho"], d["p"])])
    ax[1].set_yticks(yp, d["Feature"])
    ax[1].axvline(0, color="black", lw=.8)
    ax[1].set_xlabel("Spearman $\\rho$ with pIC$_{50}$")
    ax[1].set_title("Direction of leading descriptors\n"
                    "(green higher potency, red lower, grey $p \\geq 0.05$)")
    save(fig, "fig4_feature_importance")


# ---------------------------------------------------------------- Figure 5
def figure5():
    df = pd.read_csv(DATA / "prospective_predictions.csv")
    df = df.sort_values("Pred_pIC50", ascending=True)
    cmap = {"In (training)": "#55A868", "In": "#4878A8", "Out": "#C44E52"}
    colors = [cmap.get(s, "#999999") for s in df["Domain_p5"]]

    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ypos = np.arange(len(df))
    ax.barh(ypos, df["Pred_pIC50"], color=colors)
    ax.set_yticks(ypos, df["Compound"])
    ax.set_xlabel("Predicted pIC$_{50}$  (higher = more potent)")
    ax.set_xlim(0, 8)

    for i, r in enumerate(df.itertuples()):
        ax.text(7.8, i, f"{r.Pred_IC50_nM:,.0f} nM",
                va="center", ha="right", fontsize=7)
        if pd.notna(r.Measured_pIC50):
            ax.plot(r.Measured_pIC50, i, marker="D", color="black",
                    markersize=7, zorder=5)
            ax.plot([r.Pred_pIC50, r.Measured_pIC50], [i, i],
                    ls=":", color="black", lw=1, zorder=4)

    names = {"In (training)": "In training set", "In": "In domain",
             "Out": "Out of domain"}
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=names[l])
               for l, c in cmap.items()]
    handles.append(plt.Line2D([], [], marker="D", color="black", ls="none",
                              label="Measured pIC$_{50}$"))
    # Legend outside the axes so it cannot overlap the nM labels.
    ax.legend(handles=handles, loc="upper left",
              bbox_to_anchor=(1.02, 1), frameon=False)
    ax.set_title("Predicted hTERT inhibitory potency for the six compounds\n"
                 "(out-of-fold predictions for training-set compounds)")
    save(fig, "fig5_predictions_plot")


# ------------------------------------------------------- Figure S1 (new)
def figureS1():
    p = DATA / "S4_ad_reliability_curve.csv"
    if not p.exists():
        return
    rel = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(4.9, 3.4))
    centres = (rel["sim_low"] + rel["sim_high"]) / 2
    ax.plot(centres, rel["RMSE"], marker="o", linestyle="none",
            color="#4878A8")
    ax.set_xticks(centres, [f"{lo:.1f}-{hi:.1f}" for lo, hi in
                            zip(rel["sim_low"], rel["sim_high"])])
    for x, r in zip(centres, rel.itertuples()):
        ax.annotate(f"n={r.n}", (x, r.RMSE), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8)
    ax.set_xlabel("Maximum Tanimoto similarity to the training set")
    ax.set_ylabel("Held-out RMSE (pIC$_{50}$ units)")
    ax.set_title("Does the similarity-based applicability domain\n"
                 "track prediction reliability?")
    save(fig, "figS1_ad_reliability")


if __name__ == "__main__":
    for fn in (figure1, figure2, figure3, figure4, figure5, figureS1):
        try:
            fn()
        except FileNotFoundError as exc:
            print(f"  skipped {fn.__name__}: missing input ({exc})")
    print("\nAll figures at 600 dpi in figures/. Submit the PDFs to RSC.")
