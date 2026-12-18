"""فاز ۳ — شکل‌ها و جدول‌های benchmark و تحلیل خطا از خروجی‌های src/train_eval.py.

اجرا:  python -m src.error_analysis
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.anomaly_candidates import HOLIDAY_NOTES
from src.config import load_config
from src.models import metrics

sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
ORDER = ["persistence_24", "seasonal_naive", "zone_how_mean", "ridge", "ridge_log", "poisson_glm", "random_forest", "hgb_poisson"]
LABEL = {"persistence_24": "persistence (t−24h)", "seasonal_naive": "seasonal naive (t−168h)", "zone_how_mean": "zone × hour-of-week mean",
         "ridge": "Ridge (raw y)", "ridge_log": "Ridge (log target)", "poisson_glm": "Poisson GLM",
         "random_forest": "Random forest", "hgb_poisson": "HistGBM (Poisson)"}
COLORS = {"persistence_24": "#bbbbbb", "seasonal_naive": "#999999", "zone_how_mean": "#666666", "ridge": "#8da0cb",
          "ridge_log": "#b3b3d9", "poisson_glm": "#4c72b0", "random_forest": "#55a868", "hgb_poisson": "#c44e52"}


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("  ", path.name)


def fig_rolling(tables, figs):
    cv = pd.read_csv(tables / "rolling_cv_best.csv")
    cv["model"] = cv["family"]
    present = [m for m in ORDER if m in set(cv["model"])]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for ax, metric in zip(axes, ["MAE", "wMAPE_pct"]):
        for m in present:
            g = cv[cv["model"] == m].sort_values("fold")
            ax.plot(g["fold"], g[metric], marker="o", color=COLORS[m], label=LABEL[m], lw=1.5 if m in ("hgb_poisson", "zone_how_mean") else 1)
        ax.set_xticks(sorted(cv["fold"].unique()))
        ax.set_xticklabels([f"fold {f}\n→ {c[5:]}" for f, c in cv.drop_duplicates("fold").sort_values("fold")[["fold", "cutoff"]].to_numpy()], fontsize=8)
        ax.set_ylabel(metric)
        ax.set_title(f"Rolling-origin {metric} per fold (best config of each family)")
    axes[1].legend(fontsize=7, loc="upper right")
    save(fig, figs / "fig01_rolling_folds.png")


def fig_search(tables, figs):
    s = pd.read_csv(tables / "hparam_search_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    h = s[s["family"] == "hgb_poisson"].copy()
    cfgs = h["config"].map(json.loads)
    h["learning_rate"] = cfgs.map(lambda c: c["learning_rate"])
    h["max_leaf_nodes"] = cfgs.map(lambda c: c["max_leaf_nodes"])
    h["min_samples_leaf"] = cfgs.map(lambda c: c["min_samples_leaf"])
    sc = axes[0].scatter(h["max_leaf_nodes"], h["MAE_mean"], c=h["learning_rate"], cmap="viridis", s=50 + h["min_samples_leaf"] / 2)
    axes[0].errorbar(h["max_leaf_nodes"], h["MAE_mean"], yerr=h["MAE_std"], fmt="none", ecolor="grey", alpha=0.5)
    fig.colorbar(sc, ax=axes[0], label="learning rate")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xlabel("max_leaf_nodes (marker size ~ min_samples_leaf)")
    axes[0].set_ylabel("mean MAE across folds (± std)")
    axes[0].set_title("HistGBM random search (12 trials)")
    for ax, fam in zip(axes[1:], ["ridge", "poisson_glm"]):
        g = s[s["family"] == fam].copy()
        g["alpha"] = g["config"].map(lambda c: json.loads(c)["alpha"])
        g = g.sort_values("alpha")
        ax.errorbar(g["alpha"], g["MAE_mean"], yerr=g["MAE_std"], marker="o", capsize=3, color=COLORS[fam])
        ax.set_xscale("log")
        ax.set_xlabel("alpha (L2)")
        ax.set_ylabel("mean MAE across folds")
        ax.set_title(f"{LABEL[fam]}: regularisation")
    save(fig, figs / "fig02_hparam_search.png")


def fig_test(tables, figs):
    bs = pd.read_csv(tables / "test_bootstrap.csv")
    bs = bs.set_index("model").reindex([m for m in ORDER if m in bs["model"].values]).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for ax, (m, lo, hi, lab) in zip(axes, [("MAE_mean", "MAE_ci_low", "MAE_ci_high", "MAE (trips / zone-hour)"),
                                           ("wMAPE_mean", "wMAPE_ci_low", "wMAPE_ci_high", "wMAPE (%)")]):
        y = np.arange(len(bs))
        ax.barh(y, bs[m], color=[COLORS[x] for x in bs["model"]], xerr=[bs[m] - bs[lo], bs[hi] - bs[m]], capsize=3)
        ax.set_yticks(y)
        ax.set_yticklabels([LABEL[x] for x in bs["model"]], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel(lab)
        ax.set_title(f"Test set (16–31 Mar): {lab} with 95% day-block bootstrap CI")
        for i, (v, h) in enumerate(zip(bs[m], bs[hi])):
            ax.text(h, i, f"  {v:.2f}", va="center", fontsize=8)
    save(fig, figs / "fig03_test_metrics_ci.png")


def fig_subgroups(tables, figs):
    sg = pd.read_csv(tables / "test_subgroups.csv")
    models = ["zone_how_mean", "poisson_glm", "random_forest", "hgb_poisson"]
    groups = [("zone_cluster", "zone cluster (−1 = low-demand)"), ("day_type", "day type"), ("hour_band", "hour band"), ("borough", "borough")]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, (grp, title) in zip(axes.ravel(), groups):
        g = sg[(sg["group"] == grp) & (sg["model"].isin(models))]
        piv = g.pivot(index="value", columns="model", values="wMAPE_pct")[models]
        if grp == "hour_band":
            piv = piv.loc[["0-5", "6-9", "10-15", "16-19", "20-23"]]
        if grp == "borough":
            piv = piv.loc[[v for v in ["Manhattan", "Queens", "Brooklyn", "Bronx"] if v in piv.index]]
        piv.plot.bar(ax=ax, color=[COLORS[m] for m in models], width=0.8)
        ax.set_title(f"Test wMAPE by {title}")
        ax.set_ylabel("wMAPE (%)")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=0)
        ax.legend([LABEL[m] for m in models], fontsize=7)
    save(fig, figs / "fig04_subgroups.png")


def fig_residuals(pred, tables, figs, cfg):
    p = pred.copy()
    p["pickup_hour"] = pd.to_datetime(p["pickup_hour"])
    best = "pred_hgb_poisson"
    p["resid"] = p[best] - p["y"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    ax = axes[0]
    hb = ax.hexbin(p[best].clip(0, 800), p["resid"].clip(-250, 250), gridsize=50, bins="log", cmap="Blues")
    ax.axhline(0, color="red", lw=0.8)
    ax.set_xlabel("predicted (HistGBM)")
    ax.set_ylabel("residual = predicted − actual")
    ax.set_title("Residuals vs prediction (test)")
    fig.colorbar(hb, ax=ax, label="log10(count)")
    ax = axes[1]
    bins = [0, 1, 2, 5, 10, 20, 50, 100, 200, 400, 800, 2000]
    p["pbin"] = pd.cut(p[best], bins, include_lowest=True)
    cal = p.groupby("pbin", observed=True).agg(pred=(best, "mean"), actual=("y", "mean"), n=("y", "size"))
    ax.plot(cal["pred"], cal["actual"], marker="o", color=COLORS["hgb_poisson"])
    ax.plot([0.5, 1000], [0.5, 1000], color="grey", ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("mean predicted (bin)")
    ax.set_ylabel("mean actual")
    ax.set_title("Calibration of HistGBM predictions")
    ax = axes[2]
    p["how"] = p["dow"] * 24 + p["hour"]
    for m in ["zone_how_mean", "poisson_glm", "hgb_poisson"]:
        e = (p[f"pred_{m}"] - p["y"]).abs().groupby(p["how"]).mean()
        ax.plot(e.index, e.values, color=COLORS[m], lw=1.2, label=LABEL[m])
    for d in range(1, 7):
        ax.axvline(24 * d, color="grey", lw=0.5)
    ax.set_xticks(np.arange(0, 168, 24) + 12)
    ax.set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set_ylabel("MAE")
    ax.set_title("Test MAE by hour of week")
    ax.legend(fontsize=8)
    save(fig, figs / "fig05_residuals_calibration.png")
    cal.round(3).to_csv(tables / "calibration_hgb.csv")


def fig_examples(pred, figs, cfg):
    zones = pd.read_csv(cfg["dataset"]["zone_lookup"]).set_index("LocationID")
    p = pred.copy()
    p["pickup_hour"] = pd.to_datetime(p["pickup_hour"])
    fig, axes = plt.subplots(3, 1, figsize=(12, 9.5), sharex=True)
    for ax, z in zip(axes, [161, 132, 7]):
        g = p[(p["PULocationID"] == z) & (p["pickup_hour"] < "2019-03-24")].sort_values("pickup_hour")
        ax.plot(g["pickup_hour"], g["y"], color="black", lw=1.4, label="actual")
        ax.plot(g["pickup_hour"], g["pred_zone_how_mean"], color=COLORS["zone_how_mean"], lw=1, ls="--", label="zone × hour-of-week mean")
        ax.plot(g["pickup_hour"], g["pred_poisson_glm"], color=COLORS["poisson_glm"], lw=1, label="Poisson GLM")
        ax.plot(g["pickup_hour"], g["pred_hgb_poisson"], color=COLORS["hgb_poisson"], lw=1.2, label="HistGBM")
        ax.set_title(f"{zones.loc[z, 'Zone']} ({z}) — first test week")
        ax.set_ylabel("pickups / hour")
        ax.legend(fontsize=7, loc="upper left", ncol=4)
    save(fig, figs / "fig06_examples.png")


def worst_errors(pred, tables, cfg):
    zones = pd.read_csv(cfg["dataset"]["zone_lookup"]).set_index("LocationID")
    p = pred.copy()
    p["pickup_hour"] = pd.to_datetime(p["pickup_hour"])
    p["zone"] = p["PULocationID"].map(zones["Zone"])
    p["error"] = p["pred_hgb_poisson"] - p["y"]
    p["abs_error"] = p["error"].abs()
    p["date"] = p["pickup_hour"].dt.strftime("%Y-%m-%d")
    p["note"] = p["date"].map(HOLIDAY_NOTES).fillna("")
    worst = p.sort_values("abs_error", ascending=False).head(25)[["pickup_hour", "zone", "y", "pred_hgb_poisson", "error", "note"]]
    worst.round(1).to_csv(tables / "worst_errors_hgb.csv", index=False)
    # سهم خطای مطلق کل بر حسب روز و بر حسب ناحیه
    by_day = p.groupby("date").agg(abs_error_sum=("abs_error", "sum"), y_sum=("y", "sum"), bias=("error", "mean"))
    by_day["wMAPE_pct"] = 100 * by_day["abs_error_sum"] / by_day["y_sum"]
    by_day["note"] = by_day.index.map(HOLIDAY_NOTES).fillna("")
    by_day.round(3).to_csv(tables / "error_by_day_hgb.csv")
    by_zone = p.groupby(["PULocationID", "zone"]).agg(abs_error_sum=("abs_error", "sum"), y_sum=("y", "sum"), bias=("error", "mean"), n=("y", "size"))
    by_zone["share_of_total_abs_error_pct"] = 100 * by_zone["abs_error_sum"] / by_zone["abs_error_sum"].sum()
    by_zone["wMAPE_pct"] = 100 * by_zone["abs_error_sum"] / by_zone["y_sum"].replace(0, np.nan)
    by_zone.sort_values("abs_error_sum", ascending=False).round(3).head(30).to_csv(tables / "error_by_zone_hgb.csv")
    # الگوی سیستماتیک: سوگیری بر حسب نوع روز و ساعت
    p["day_type"] = np.select([p["is_holiday"] == 1, p["is_weekend"] == 1], ["holiday", "weekend"], "weekday")
    sysb = p.groupby(["day_type", "hour"])["error"].mean().unstack(0).round(3)
    sysb.to_csv(tables / "bias_by_daytype_hour_hgb.csv")
    return worst


def fig_importance(tables, figs):
    imp = pd.read_csv(tables / "permutation_importance_hgb.csv").head(15)
    ab = pd.read_csv(tables / "ablation_hgb.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [1.4, 1]})
    axes[0].barh(imp["feature"], imp["importance_MAE_increase"], xerr=imp["std"], color=COLORS["hgb_poisson"])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("increase in test MAE when feature is permuted")
    axes[0].set_title("Permutation importance (HistGBM, top 15)")
    axes[1].bar(ab["feature_subset"], ab["MAE"], color="#8da0cb")
    for i, v in enumerate(ab["MAE"]):
        axes[1].text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_ylabel("test MAE")
    axes[1].set_title("Feature-group ablation (HistGBM)")
    save(fig, figs / "fig07_importance_ablation.png")


def main():
    cfg = load_config("phase3")
    tables, figs = cfg["tables_dir"], cfg["figures_dir"]
    figs.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv(cfg["phase_processed_dir"] / "predictions_test.csv.gz")
    fig_rolling(tables, figs)
    fig_search(tables, figs)
    fig_test(tables, figs)
    fig_subgroups(tables, figs)
    fig_residuals(pred, tables, figs, cfg)
    fig_examples(pred, figs, cfg)
    worst = worst_errors(pred, tables, cfg)
    fig_importance(tables, figs)
    print(worst.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
