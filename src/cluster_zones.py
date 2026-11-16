"""فاز ۲ — کاهش بُعد (PCA) و خوشه‌بندی نواحی بر اساس پروفایل تقاضای ۱۶۸ ساعته.

ایده: هر ناحیه با بردار ۱۶۸تایی «سهم هر ساعتِ هفته از کل تقاضای ناحیه» (روی بازه‌ی آموزش) نمایش داده
می‌شود؛ پس شکل الگو مقایسه می‌شود، نه اندازه‌ی ناحیه. PCA دو هدف دارد: (۱) مصورسازی دوبعدی، (۲) کاهش
نویز قبل از k-means (خوشه‌بندی روی چند مؤلفه‌ی اول). تعداد خوشه با silhouette + پایداری انتخاب می‌شود و
پایداری با تغییر seed، زیرنمونه‌ی روزها، نوع مقیاس‌بندی و روش (سلسله‌مراتبی) سنجیده می‌شود.

خروجی‌ها: data/processed/phase2/zone_clusters.csv، جدول‌ها در reports/phase2/tables/ و شکل‌ها در figures/phase2/.
اجرا:  python -m src.cluster_zones
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

from src.config import load_config
from src.features import load_grid, split_masks

sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# نام‌گذاری خوشه‌ها بعد از دیدن پروفایل‌ها (بخش تفسیر گزارش)؛ کلید = شماره‌ی خوشه‌ی مرجع
CLUSTER_NAMES = {
    0: "core/commercial (evening peak)",       # هسته‌ی منهتن + فرودگاه‌ها؛ قله‌ی ۱۸
    1: "residential/commuter (morning peak)",  # مناطق بیرونی و شمال منهتن؛ قله‌ی ۷–۸ صبح
    2: "nightlife (late-night peak)",          # ویلیج، LES، ویلیامزبرگ؛ قله‌ی ۲۲ تا ۱ بامداد
}


def zone_profiles(grid: pd.DataFrame, mask: np.ndarray, min_mean: float):
    """پروفایل ۱۶۸تایی سهم تقاضا برای نواحی با میانگین ≥ min_mean سفر در ساعت (روی بازه‌ی داده‌شده)."""
    g = grid[mask]
    eligible = g.columns[g.mean() >= min_mean]
    how = g.index.dayofweek * 24 + g.index.hour
    prof = g[eligible].groupby(how).mean().T            # نواحی × ۱۶۸
    prof = prof.reindex(columns=range(168)).fillna(0)
    share = prof.div(prof.sum(axis=1), axis=0)
    return share, prof


def representations(share: pd.DataFrame, prof: pd.DataFrame, n_pc: int):
    """سه مقیاس‌بندی مختلف برای بررسی پایداری + PCA روی نمایش اصلی."""
    reps = {
        "share": share.to_numpy(),                                                   # نمایش اصلی
        "zscore": ((share - share.mean()) / share.std().replace(0, 1)).to_numpy(),  # هر ساعتِ هفته استاندارد
        "log_counts": np.log1p(prof.to_numpy()),                                      # بدون نرمال‌سازی اندازه
    }
    pca = PCA(n_components=n_pc, random_state=0).fit(reps["share"])
    reps["pca"] = pca.transform(reps["share"])
    return reps, pca


def kmeans_labels(X, k, seed, n_init=10):
    return KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit_predict(X)


def main():
    cfg = load_config("phase2")
    fc, cc = cfg["features"], cfg["clustering"]
    out, tables, figs = cfg["phase_processed_dir"], cfg["tables_dir"], cfg["figures_dir"]
    figs.mkdir(parents=True, exist_ok=True)
    zones = pd.read_csv(cfg["dataset"]["zone_lookup"]).set_index("LocationID")

    grid = load_grid(cfg)
    masks = split_masks(grid.index, cfg["split"])
    share, prof = zone_profiles(grid, masks["train"], fc["min_zone_mean_trips_per_hour"])
    print(f"نواحی واجد شرایط: {len(share)} از {grid.shape[1]}")
    reps, pca = representations(share, prof, cc["n_pca_components"])
    X = reps["pca"]

    # ---------- PCA ----------
    ev = pd.DataFrame({"component": np.arange(1, cc["n_pca_components"] + 1),
                       "explained_variance_ratio": pca.explained_variance_ratio_,
                       "cumulative": np.cumsum(pca.explained_variance_ratio_)})
    ev.round(4).to_csv(tables / "pca_explained_variance.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(ev["component"], 100 * ev["explained_variance_ratio"], color="#4c72b0")
    axes[0].plot(ev["component"], 100 * ev["cumulative"], marker="o", color="#dd8452", label="cumulative")
    axes[0].set_xlabel("principal component")
    axes[0].set_ylabel("% variance explained")
    axes[0].set_title("PCA of 168-hour demand-share profiles")
    axes[0].legend()
    for i, c in enumerate(["#4c72b0", "#dd8452"]):
        load = pca.components_[i].reshape(7, 24)
        axes[1].plot(np.arange(168), pca.components_[i], color=c, lw=1, label=f"PC{i+1} loadings")
    for d in range(1, 7):
        axes[1].axvline(24 * d, color="grey", lw=0.5)
    axes[1].set_xticks(np.arange(0, 168, 24) + 12)
    axes[1].set_xticklabels(DOW)
    axes[1].set_title("Loadings of the first two components over the week")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(figs / "fig01_pca_variance_loadings.png", dpi=150)
    plt.close(fig)

    # ---------- انتخاب k ----------
    rows = []
    kmin, kmax = cc["k_range"]
    for k in range(kmin, kmax + 1):
        lab = kmeans_labels(X, k, seed=0)
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
        aris = [adjusted_rand_score(lab, kmeans_labels(X, k, seed=s, n_init=1)) for s in range(1, cc["n_seeds"] + 1)]
        rows.append({"k": k, "silhouette_pca": silhouette_score(X, lab), "silhouette_share": silhouette_score(reps["share"], lab),
                     "inertia": km.inertia_, "seed_ARI_mean": np.mean(aris), "seed_ARI_min": np.min(aris),
                     "smallest_cluster": np.bincount(lab).min()})
    sel = pd.DataFrame(rows)
    sel.round(4).to_csv(tables / "kmeans_k_selection.csv", index=False)
    print(sel.round(3).to_string(index=False))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    axes[0].plot(sel["k"], sel["silhouette_pca"], marker="o", label="on PCA-10")
    axes[0].plot(sel["k"], sel["silhouette_share"], marker="s", label="on raw 168-d shares")
    axes[0].set_title("Silhouette vs k")
    axes[0].set_xlabel("k")
    axes[0].legend()
    axes[1].plot(sel["k"], sel["inertia"], marker="o")
    axes[1].set_title("Inertia (elbow)")
    axes[1].set_xlabel("k")
    axes[2].plot(sel["k"], sel["seed_ARI_mean"], marker="o", label="mean ARI across 20 seeds")
    axes[2].plot(sel["k"], sel["seed_ARI_min"], marker="s", label="min ARI")
    axes[2].set_title("Stability to initialization")
    axes[2].set_xlabel("k")
    axes[2].set_ylim(0, 1.05)
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(figs / "fig02_k_selection.png", dpi=150)
    plt.close(fig)

    # قاعده‌ی انتخاب: بالاترین silhouette بین kهایی که ARI میانگینشان ≥ ۰٫۸ است و کوچک‌ترین خوشه ≥ ۴ ناحیه دارد
    ok = sel[(sel["seed_ARI_mean"] >= 0.8) & (sel["smallest_cluster"] >= 4)]
    k_best = int(ok.sort_values("silhouette_pca", ascending=False)["k"].iloc[0])
    print("k انتخاب‌شده:", k_best)
    ref = kmeans_labels(X, k_best, seed=0)

    # ---------- پایداری ----------
    stab = []
    for s in range(1, cc["n_seeds"] + 1):
        stab.append({"test": "seed", "ARI": adjusted_rand_score(ref, kmeans_labels(X, k_best, seed=s, n_init=1))})
    train_days = np.unique(grid.index[masks["train"]].normalize())
    rng = np.random.default_rng(cfg["processing"]["seed"])
    for s in range(cc["n_subsamples"]):
        days = rng.choice(train_days, size=int(cc["subsample_fraction"] * len(train_days)), replace=False)
        m = masks["train"] & grid.index.normalize().isin(days)
        sh_s, pr_s = zone_profiles(grid, m, fc["min_zone_mean_trips_per_hour"])
        common = share.index.intersection(sh_s.index)
        Xs = PCA(n_components=cc["n_pca_components"], random_state=0).fit_transform(sh_s.loc[common].to_numpy())
        lab_s = kmeans_labels(Xs, k_best, seed=s)
        stab.append({"test": "subsample_days", "ARI": adjusted_rand_score(pd.Series(ref, index=share.index).loc[common], lab_s)})
    for name in ["share", "zscore", "log_counts"]:
        lab = kmeans_labels(reps[name], k_best, seed=0)
        stab.append({"test": f"scaling_{name}", "ARI": adjusted_rand_score(ref, lab)})
    agg = AgglomerativeClustering(n_clusters=k_best, linkage="ward").fit_predict(X)
    stab.append({"test": "method_ward", "ARI": adjusted_rand_score(ref, agg)})
    # سه ماه کامل به‌جای فقط آموزش (آیا الگو در مارس هم همان است؟)
    sh_all, pr_all = zone_profiles(grid, np.ones(len(grid), dtype=bool), fc["min_zone_mean_trips_per_hour"])
    common = share.index.intersection(sh_all.index)
    Xa = PCA(n_components=cc["n_pca_components"], random_state=0).fit_transform(sh_all.loc[common].to_numpy())
    stab.append({"test": "period_full_3_months", "ARI": adjusted_rand_score(pd.Series(ref, index=share.index).loc[common], kmeans_labels(Xa, k_best, seed=0))})
    stab = pd.DataFrame(stab)
    summ = stab.groupby("test")["ARI"].agg(["mean", "min", "max", "count"]).round(3)
    summ.to_csv(tables / "cluster_stability.csv")
    print(summ.to_string())
    fig, ax = plt.subplots(figsize=(8, 3.8))
    order = ["seed", "subsample_days", "scaling_share", "scaling_zscore", "scaling_log_counts", "method_ward", "period_full_3_months"]
    sns.stripplot(data=stab, x="test", y="ARI", order=order, ax=ax, size=5, jitter=0.2)
    ax.axhline(1, color="grey", lw=0.6)
    ax.set_ylim(-0.05, 1.1)
    ax.set_xlabel("")
    ax.set_title(f"Stability of the k={k_best} zone clustering (ARI vs reference solution)")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(figs / "fig03_cluster_stability.png", dpi=150)
    plt.close(fig)

    # ---------- تفسیر ----------
    labels = pd.Series(ref, index=share.index, name="cluster")
    # شماره‌گذاری خوشه‌ها بر اساس تعداد نواحی (بزرگ‌ترین = ۰) تا در اجراهای مختلف ثابت باشد
    order_map = {old: new for new, old in enumerate(labels.value_counts().index)}
    labels = labels.map(order_map)
    prof_w = share.to_numpy().reshape(len(share), 7, 24)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    palette = sns.color_palette("tab10", k_best)
    for c in range(k_best):
        idx = np.where(labels.to_numpy() == c)[0]
        wd = prof_w[idx][:, :5, :].mean(axis=(0, 1)) * 7     # سهم ساعت در روز کاری (×۷ برای مقیاس روزانه)
        we = prof_w[idx][:, 5:, :].mean(axis=(0, 1)) * 7
        name = CLUSTER_NAMES.get(c, f"cluster {c}")
        axes[0].plot(range(24), wd, color=palette[c], lw=2, label=f"{name} (n={len(idx)})")
        axes[1].plot(range(24), we, color=palette[c], lw=2)
    axes[0].set_title("Weekday mean profile per cluster")
    axes[1].set_title("Weekend mean profile per cluster")
    for ax in axes:
        ax.set_xlabel("hour of day")
        ax.set_xticks(range(0, 24, 3))
    axes[0].set_ylabel("share of the zone's daily pickups")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figs / "fig04_cluster_profiles.png", dpi=150)
    plt.close(fig)

    # پراکندگی PCA با رنگ خوشه و borough
    zinfo = zones.reindex(share.index)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for c in range(k_best):
        m = labels.to_numpy() == c
        axes[0].scatter(X[m, 0], X[m, 1], color=palette[c], s=28, label=CLUSTER_NAMES.get(c, f"cluster {c}"))
    axes[0].set_title("Zones in PC1–PC2, colored by cluster")
    axes[0].legend(fontsize=8)
    for b, col in zip(["Manhattan", "Queens", "Brooklyn", "Bronx"], ["#4c72b0", "#dd8452", "#55a868", "#c44e52"]):
        m = (zinfo["Borough"] == b).to_numpy()
        axes[1].scatter(X[m, 0], X[m, 1], color=col, s=28, label=b)
    axes[1].set_title("Same zones, colored by borough")
    axes[1].legend(fontsize=8)
    for z in [161, 132, 138, 79, 236, 87, 255, 7, 43, 230]:
        if z in share.index:
            i = share.index.get_loc(z)
            axes[0].annotate(zones.loc[z, "Zone"][:18], (X[i, 0], X[i, 1]), fontsize=6.5, alpha=0.8)
    for ax in axes:
        ax.set_xlabel(f"PC1 ({100 * pca.explained_variance_ratio_[0]:.0f}%)")
        ax.set_ylabel(f"PC2 ({100 * pca.explained_variance_ratio_[1]:.0f}%)")
    fig.tight_layout()
    fig.savefig(figs / "fig05_pca_scatter.png", dpi=150)
    plt.close(fig)

    # دندروگرام سلسله‌مراتبی (روش دوم)
    fig, ax = plt.subplots(figsize=(13, 4.2))
    Z = linkage(X, method="ward")
    dendrogram(Z, labels=[zones.loc[z, "Zone"][:14] for z in share.index], leaf_font_size=5, ax=ax, color_threshold=0)
    ax.set_title("Ward hierarchical clustering of zone profiles (PCA-10 space)")
    fig.tight_layout()
    fig.savefig(figs / "fig06_dendrogram.png", dpi=150)
    plt.close(fig)

    # جدول خلاصه‌ی خوشه‌ها
    zsum = pd.DataFrame({"cluster": labels, "Borough": zinfo["Borough"], "Zone": zinfo["Zone"],
                         "mean_trips_per_hour": grid[masks["train"]][share.index].mean()})
    zsum["cluster_name"] = zsum["cluster"].map(lambda c: CLUSTER_NAMES.get(c, f"cluster {c}"))
    prof_df = pd.DataFrame(prof_w.reshape(len(share), -1), index=share.index)
    wd_peak = prof_w[:, :5, :].mean(axis=1).argmax(axis=1)
    we_peak = prof_w[:, 5:, :].mean(axis=1).argmax(axis=1)
    night = prof_w[:, :, [0, 1, 2, 3]].sum(axis=(1, 2))
    zsum["weekday_peak_hour"] = wd_peak
    zsum["weekend_peak_hour"] = we_peak
    zsum["night_share_0_3"] = night
    zsum = zsum.sort_values(["cluster", "mean_trips_per_hour"], ascending=[True, False])
    zsum.round(4).to_csv(tables / "zone_cluster_assignments.csv")
    summary = zsum.groupby("cluster").agg(n_zones=("Zone", "size"), total_trips_per_hour=("mean_trips_per_hour", "sum"),
                                          median_weekday_peak=("weekday_peak_hour", "median"),
                                          median_weekend_peak=("weekend_peak_hour", "median"),
                                          mean_night_share=("night_share_0_3", "mean"),
                                          share_manhattan=("Borough", lambda b: (b == "Manhattan").mean()),
                                          top_zones=("Zone", lambda z: " | ".join(z.head(5))))
    summary["cluster_name"] = summary.index.map(lambda c: CLUSTER_NAMES.get(c, f"cluster {c}"))
    summary.round(3).to_csv(tables / "cluster_summary.csv")
    print(summary.drop(columns="top_zones").round(3).to_string())

    # خروجی برای مهندسی ویژگی: همه‌ی نواحی؛ نواحی کم‌تقاضا برچسب -1 (گروه «کم‌تقاضا»)
    allz = pd.DataFrame(index=grid.columns)
    allz.index.name = "PULocationID"
    allz["cluster"] = labels.reindex(allz.index).fillna(-1).astype(int)
    allz["cluster_name"] = allz["cluster"].map(lambda c: CLUSTER_NAMES.get(c, "low-demand" if c == -1 else f"cluster {c}"))
    allz.to_csv(out / "zone_clusters.csv")
    print("ذخیره شد:", out / "zone_clusters.csv")


if __name__ == "__main__":
    main()
