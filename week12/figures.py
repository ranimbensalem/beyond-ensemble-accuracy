"""Figures and summary tables of the report, built only from the saved CSV files."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from week12.common import CONFIG, FIG, OUT, ROOT, corrected_ttest
from week12.leakage import add_prediction

BLUE, ORANGE, AQUA, GRAY, INK = "#257de0", "#f47230", "#00b894", "#b8b8b8", "#444444"
plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.grid": True, "grid.color": "#ececec", "axes.axisbelow": True, "legend.frameon": False,
    "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK, "savefig.dpi": 200})

# Accuracy (%) published in Table 3 of Mahajan et al. (2024).
MODELS = ["Classical Bagging", "Decision Tree", "Dagging", "Random Forest", "Extra Trees", "Random Subspace",
          "Classical Boosting", "AdaBoost", "CatBoost", "XGBoost", "LightGBM", "LogitBoost",
          "Classical Stacking", "Two-Level Stacking", "Multi-Level Stacking"]
PAPER = {"D10": [85, 85, 85, 85, 85, 85, 80, 85, 85, 85, 85, 85, 97, 85, 85],
         "D11": [69, 69, 72, 72, 72, 71, 66, 68, 69, 72, 69, 70, 72, 67, 72]}
# Meaning of the 19 columns of D11 (UCI documentation).
D11_NAMES = {0: "image quality", 1: "pre-screening", 16: "macula-disc distance", 17: "optic disc diameter",
             18: "AM/FM class", **{i: f"microaneurysms a={0.5 + (i - 2) / 10:.1f}" for i in range(2, 8)},
             **{i: f"exudates {i - 7}" for i in range(8, 16)}}


def feature_name(dataset, f):
    return D11_NAMES[int(f)] if dataset == "D11" else str(f)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def baseline_table():
    rows = []
    for d in CONFIG["datasets"]:
        r = pd.read_csv(ROOT / "results" / f"{d}.csv")
        s = r[r.protocol == "strict"].groupby(["model", "family"]).mean(numeric_only=True).reset_index()
        std = r[r.protocol == "strict"].groupby("model").accuracy.std()
        t = s.drop(columns="split").assign(
            dataset=d, accuracy_std=s.model.map(std), paper=s.model.map(dict(zip(MODELS, np.array(PAPER[d]) / 100))),
            paperlike=s.model.map(r[r.protocol == "paperlike"].set_index("model").accuracy))
        # is the model different from the best one? (corrected paired test)
        acc = r[r.protocol == "strict"].pivot(index="split", columns="model", values="accuracy")
        best = acc.mean().idxmax()
        t["p_vs_best"] = [np.nan if m == best else corrected_ttest(acc[best], acc[m])[1] for m in t.model]
        rows.append(t.sort_values("accuracy", ascending=False))
    out = pd.concat(rows)
    out.to_csv(OUT / "baseline_summary.csv", index=False)
    return out


def patients_table():
    """The 16 models on D10: strict (319 rows) against one row per patient (238 rows)."""
    a = pd.read_csv(ROOT / "results" / "D10.csv")
    a = a[a.protocol == "strict"].groupby("model")
    b = pd.read_csv(OUT / "leakage_patients.csv").groupby("model")
    t = pd.DataFrame({"exact_319": a.accuracy.mean(), "patients_238": b.accuracy.mean(),
                      "patients_std": b.accuracy.std(), "patients_recall": b.recall.mean(),
                      "patients_f1": b.f1.mean(), "patients_roc_auc": b.roc_auc.mean(),
                      "paper": pd.Series(dict(zip(MODELS, np.array(PAPER["D10"]) / 100)))})
    t.sort_values("patients_238", ascending=False).to_csv(OUT / "d10_patients_summary.csv", index_label="model")


def fig_baseline(t):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 5))
    for ax, d in zip(axes, CONFIG["datasets"]):
        s = t[t.dataset == d].sort_values("accuracy")
        pos = np.arange(len(s))
        ax.errorbar(s.accuracy, pos, xerr=s.accuracy_std, fmt="o", color=BLUE, ms=6, lw=1.3, label="ours, strict (mean ± std)")
        ax.scatter(s.paperlike, pos, marker="s", s=28, color=ORANGE, label="ours, paper-like", zorder=3)
        ax.scatter(s.paper, pos, marker="D", s=26, color=INK, label="paper, Table 3", zorder=3)
        ax.set_yticks(pos, s.model)
        ax.set_xlabel("accuracy")
        ax.set_title(d)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncols=3, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    fig.savefig(FIG / "baseline.png", bbox_inches="tight")
    plt.close(fig)


def leakage_tables():
    f = pd.read_csv(OUT / "leakage_designs.csv")
    clean = f[(f.rows == "clean") & (f.cleaning == "train only")]
    m = f.groupby(["dataset", "rows", "cv", "cleaning", "model"]).mean(numeric_only=True).reset_index()
    m = add_prediction(m.drop(columns="split"), clean, ("dataset", "model"))
    m.to_csv(OUT / "leakage_designs_summary.csv", index=False)
    d = pd.read_csv(OUT / "leakage_dose.csv")
    dm = d.groupby(["share", "cv", "model"]).mean(numeric_only=True).reset_index().drop(columns=["split", "seed"])
    dm = add_prediction(dm, d[(d.share == 0) & (d.cv == "random")])
    dm.to_csv(OUT / "leakage_dose_summary.csv", index=False)
    return m, dm


def fig_leakage(m, dm):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), width_ratios=[1.05, 1])
    ax = axes[0]
    s = m[(m.dataset == "D10") & (m.cleaning == "train only")]

    def get(rows, cv):
        return s[(s.rows == rows) & (s.cv == cv)].set_index("model").accuracy
    clean = get("clean", "random").sort_values()
    pos = np.arange(len(clean))
    ax.hlines(pos, clean, get("all", "random")[clean.index], color="#dddddd", lw=2)
    for rows, cv, color, mark, label in [
            ("all", "random", ORANGE, "s", "951 rows, random split"),
            ("exact", "random", AQUA, "^", "319 rows, exact copies removed"),
            ("clean", "random", BLUE, "o", "238 rows, one per patient")]:
        ax.scatter(get(rows, cv)[clean.index], pos, color=color, marker=mark, s=36, label=label, zorder=3)
    ax.set_yticks(pos, clean.index)
    ax.set_xlabel("accuracy")
    ax.set_title("D10: the same models on three versions of the file", pad=46)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.05, 1.0), fontsize=8)
    ax = axes[1]
    for name, color in [("Random Forest", BLUE), ("LogitBoost", ORANGE), ("ANN (MLP)", AQUA)]:
        for cv, ls in [("random", "-"), ("grouped", ":")]:
            q = dm[(dm.model == name) & (dm.cv == cv)]
            ax.plot(q.share, q.accuracy, color=color, ls=ls, marker="o", ms=4, lw=2,
                    label=name if cv == "random" else None)
    ax.plot([], [], color=INK, ls=":", label="copies kept on one side")
    ax.set_xlabel("share of artificial copies in the table")
    ax.set_ylabel("accuracy")
    ax.set_title("D11: adding copies creates accuracy")
    ax.legend(fontsize=8)
    save(fig, "leakage")


def fig_prediction(m, dm):
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    a = dm[(dm.cv == "random") & (dm.share > 0)]
    b = m[(m.dataset == "D10") & (m.rows == "all") & (m.cv == "random") & (m.cleaning == "train only")]
    ax.plot([0.6, 1], [0.6, 1], color=GRAY, lw=1)
    ax.scatter(a.predicted, a.accuracy, color=BLUE, s=26, label="D11, artificial copies")
    ax.scatter(b.predicted, b.accuracy, color=ORANGE, marker="s", s=30, label="D10, real copies")
    ax.set_xlabel("predicted accuracy (exposure formula)")
    ax.set_ylabel("measured accuracy")
    ax.legend()
    save(fig, "leakage_prediction")


def fig_single_split():
    r = pd.read_csv(OUT / "leakage_single_split.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.8))
    for ax, d in zip(axes, CONFIG["datasets"]):
        q = r[r.dataset == d]
        names = q.groupby("model").accuracy.median().sort_values().index
        bp = ax.boxplot([q[q.model == n].accuracy for n in names], vert=False, whis=(0, 100), patch_artist=True, widths=0.5)
        for box in bp["boxes"]:
            box.set(facecolor="#cfe1f8", edgecolor=BLUE)
        for line in bp["medians"]:
            line.set(color=BLUE, lw=2)
        ax.scatter([dict(zip(MODELS, PAPER[d]))[n] / 100 for n in names], range(1, len(names) + 1),
                   color=INK, marker="D", s=26, zorder=3, label="paper, Table 3")
        ax.set_yticks(range(1, len(names) + 1), names)
        ax.set_xlabel("accuracy of one 80/20 split (100 seeds, min to max)")
        ax.set_title(d)
    axes[0].legend(fontsize=8, loc="lower right", bbox_to_anchor=(1, 1), borderpad=0)
    save(fig, "single_split")


def tuning_table():
    r = pd.read_csv(OUT / "tuning.csv")
    rows = []
    for (d, n), g in r.groupby(["dataset", "model"]):
        acc = g.pivot(index="split", columns="method", values="accuracy")
        for m in ["Default", "Grid", "Random", "Optuna"]:
            q = g[g.method == m]
            diff, p = (0, np.nan) if m == "Default" else corrected_ttest(acc[m], acc["Default"])
            rows.append(dict(dataset=d, model=n, method=m, accuracy=q.accuracy.mean(), std=q.accuracy.std(),
                             roc_auc=q.roc_auc.mean(), recall=q.recall.mean(), gain=diff, p_value=p,
                             inner_minus_outer=(q.inner_accuracy - q.accuracy).mean(), seconds=q.search_time.mean()))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "tuning_summary.csv", index=False)
    return t


def fig_tuning(t):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3), sharey=True)
    style = {"Default": (INK, "D"), "Grid": (BLUE, "o"), "Random": (ORANGE, "s"), "Optuna": (AQUA, "^")}
    names = CONFIG["tuning"]["models"][::-1]
    for ax, d in zip(axes, CONFIG["datasets"]):
        for k, (m, (color, mark)) in enumerate(style.items()):
            q = t[(t.dataset == d) & (t.method == m)].set_index("model").loc[names]
            ax.scatter(q.accuracy, np.arange(len(names)) + 0.24 - 0.16 * k, color=color, marker=mark, s=34, label=m)
        ax.set_yticks(range(len(names)), names)
        ax.set_xlabel("accuracy, mean over 10 outer test folds")
        ax.set_title(d)
    axes[0].legend(fontsize=8, ncols=2, loc="center left", bbox_to_anchor=(0.02, 0.42))
    save(fig, "tuning")


def robustness_table():
    r = pd.read_csv(OUT / "robustness.csv")
    t = r.groupby(["dataset", "problem", "level", "model"]).mean(numeric_only=True).drop(columns="split").reset_index()
    t.to_csv(OUT / "robustness_summary.csv", index=False)
    return t


def fig_robustness(t):
    colors = {"Extra Trees": BLUE, "Classical Stacking": ORANGE, "Decision Tree": AQUA}
    titles = {"noise": "noise on the test features", "missing": "erased test cells", "labels": "wrong training labels"}
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 5), sharey="row")
    for i, d in enumerate(CONFIG["datasets"]):
        for j, p in enumerate(titles):
            ax = axes[i, j]
            q = t[(t.dataset == d) & (t.problem == p)]
            for n in sorted(CONFIG["robustness"]["models"], key=lambda n: n in colors):
                s = q[q.model == n]
                ax.plot(s.level, s.accuracy, color=colors.get(n, GRAY), lw=2 if n in colors else 1.2, marker="o", ms=3,
                        label=n if n in colors else None)
            ax.set_title(f"{d}: {titles[p]}", fontsize=9)
            ax.set_xlabel("level" + (" (x std)" if p == "noise" else " (share)"))
        axes[i, 0].set_ylabel("accuracy")
    axes[0, 0].plot([], [], color=GRAY, label="other models")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.legend(h, l, loc="upper center", ncols=4)
    fig.savefig(FIG / "robustness.png")
    plt.close(fig)


def fig_improvements():
    t = pd.read_csv(OUT / "improvements_tests.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
    for ax, d in zip(axes, CONFIG["datasets"]):
        q = t[(t.dataset == d)].pivot(index="model", columns="metric", values="difference")
        q = q.loc[t[t.dataset == d].model.unique()[::-1]]
        pos = np.arange(len(q))
        ax.axvline(0, color=INK, lw=1)
        ax.scatter(q.accuracy, pos + 0.1, color=BLUE, s=34, label="accuracy")
        ax.scatter(q.recall, pos - 0.1, color=ORANGE, marker="s", s=30, label="recall")
        ax.set_yticks(pos, q.index.str.replace("without early stopping", "(long training)"), fontsize=8)
        ax.set_xlabel("difference with its baseline")
        ax.set_title(d)
    axes[0].legend(fontsize=8, loc="lower right")
    save(fig, "improvements")


def fig_xai():
    t = pd.read_csv(OUT / "xai_importance.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for ax, d in zip(axes, CONFIG["datasets"]):
        q = t[t.dataset == d].sort_values("shap").tail(10)
        ax.barh([feature_name(d, f) for f in q.feature], q.shap, xerr=q.shap_std_folds, color=BLUE, height=0.6,
                error_kw=dict(ecolor=INK, lw=1))
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("mean |SHAP value| (± std between folds)")
        ax.set_title(f"{d}: top 10 features, CatBoost")
    save(fig, "xai_shap")


def error_table():
    """Who does CatBoost get wrong? D10 by age group, D11 by microaneurysm count."""
    a = pd.read_csv(OUT / "xai_errors_D10.csv")
    b = pd.read_csv(OUT / "xai_errors_D11.csv")
    b["group"] = pd.qcut(b["2"], 4, labels=["fewest lesions", "few", "many", "most lesions"]).astype(str)
    rows = []
    for d, df in [("D10", a.assign(group=a.Age)), ("D11", b)]:
        for g, q in df.groupby("group"):
            rows.append(dict(dataset=d, group=g, patients=len(q), sick=q.true.mean(),
                             accuracy=(q.true == q.predicted).mean(),
                             recall=q.predicted[q.true == 1].mean(), false_alarms=q.predicted[q.true == 0].mean()))
    pd.DataFrame(rows).to_csv(OUT / "xai_error_groups.csv", index=False)


def main():
    fig_baseline(baseline_table())
    patients_table()
    m, dm = leakage_tables()
    fig_leakage(m, dm)
    fig_prediction(m, dm)
    fig_single_split()
    fig_tuning(tuning_table())
    fig_robustness(robustness_table())
    fig_improvements()
    fig_xai()
    error_table()


if __name__ == "__main__":
    main()
