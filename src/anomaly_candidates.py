"""فاز ۲ — خوشه‌بندی روزها (بازه‌های زمانی) و نامزدهای ناهنجاری.

۱) خوشه‌بندی ۹۰ روز بر اساس پروفایل ۲۴ ساعته‌ی سهم تقاضای شهر (k-means، انتخاب k با silhouette) و
   فاصله‌ی هر روز تا مرکز خوشه‌اش به‌عنوان «روزهای غیرمعمول».
۲) نامزدهای ناهنجاری در سطح (ناحیه، ساعت): انحراف استانداردشده از الگوی (ناحیه، ساعتِ هفته) که میانگین و
   انحراف معیارش فقط روی آموزش برآورد شده؛ بزرگ‌ترین |z|ها فهرست و دسته‌بندی می‌شوند.
۳) نامزدهای ناهنجاری سطح سفر از نمونه‌ی ۲٪: زمان، کرایه و سرعت غیرمعمول، با تفکیک «خطای داده» از «رخداد واقعی».

خروجی‌ها: جدول‌ها در reports/phase2/tables/ و شکل‌ها در figures/phase2/.
اجرا:  python -m src.anomaly_candidates
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from src.config import load_config
from src.features import load_grid, split_masks

sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
HOLIDAY_NOTES = {"2019-01-01": "سال نو", "2019-01-21": "تعطیلی MLK + سرمای شدید", "2019-02-18": "روز رؤسای جمهور",
                 "2019-01-20": "توفان زمستانی (یکشنبه)", "2019-03-03": "برف (یکشنبه)", "2019-03-04": "برف (دوشنبه)",
                 "2019-02-20": "برف (چهارشنبه)", "2019-03-16": "رژه‌ی سنت پاتریک", "2019-03-10": "تغییر ساعت تابستانی"}


def day_clustering(grid, cfg, figs, tables):
    city = grid.sum(axis=1, min_count=1)
    city = city.interpolate(limit=1)                      # ساعت DST
    days = city.groupby(city.index.normalize())
    prof = days.apply(lambda s: s.to_numpy() / s.sum())   # هر روز: ۲۴ سهم
    P = np.vstack(prof.to_numpy())
    dates = prof.index
    rows = []
    for k in range(2, 7):
        lab = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(P)
        rows.append({"k": k, "silhouette": silhouette_score(P, lab)})
    sel = pd.DataFrame(rows)
    k = int(sel.sort_values("silhouette", ascending=False)["k"].iloc[0])
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(P)
    lab = km.labels_
    dist = np.linalg.norm(P - km.cluster_centers_[lab], axis=1)
    df = pd.DataFrame({"date": dates, "dow": dates.day_name().str[:3], "cluster": lab, "dist_to_centroid": dist,
                       "total_trips": days.sum().to_numpy()})
    df["note"] = df["date"].dt.strftime("%Y-%m-%d").map(HOLIDAY_NOTES).fillna("")
    comp = pd.crosstab(df["cluster"], df["dow"])[["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]]
    comp.to_csv(tables / "day_cluster_composition.csv")
    sel.round(4).to_csv(tables / "day_cluster_k_selection.csv", index=False)
    df.sort_values("dist_to_centroid", ascending=False).round(4).to_csv(tables / "day_clusters.csv", index=False)
    print(f"خوشه‌بندی روزها: k={k}\n", comp.to_string())
    print(df.sort_values("dist_to_centroid", ascending=False).head(10).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1, 1.6]})
    palette = sns.color_palette("Set2", k)
    for c in range(k):
        m = lab == c
        label = f"cluster {c}: " + ", ".join(f"{d}×{n}" for d, n in comp.loc[c].items() if n > 0)
        axes[0].plot(range(24), P[m].mean(axis=0), color=palette[c], lw=2, label=label)
    axes[0].set_xlabel("hour of day")
    axes[0].set_ylabel("share of the day's trips")
    axes[0].set_title("Day-type clusters (citywide 24-h profiles)")
    axes[0].legend(fontsize=7)
    axes[1].bar(df["date"], df["dist_to_centroid"], color=[palette[c] for c in lab], width=0.8)
    top = df.sort_values("dist_to_centroid", ascending=False).head(6)
    for _, r in top.iterrows():
        axes[1].annotate(r["date"].strftime("%b %d") + (" " + r["dow"]), (r["date"], r["dist_to_centroid"]),
                         fontsize=7, rotation=60, ha="left", va="bottom")
    axes[1].set_title("Distance of each day to its cluster centroid (bar color = cluster)")
    axes[1].set_ylabel("distance")
    fig.tight_layout()
    fig.savefig(figs / "fig07_day_clusters.png", dpi=150)
    plt.close(fig)
    return df


def demand_anomalies(grid, cfg, masks, figs, tables):
    train = grid[masks["train"]]
    how_all = grid.index.dayofweek * 24 + grid.index.hour
    how_tr = train.index.dayofweek * 24 + train.index.hour
    mu = train.groupby(how_tr).mean()
    sd = train.groupby(how_tr).std().clip(lower=1.0)   # کف ۱ سفر برای نواحی کم‌تقاضا
    expected = mu.reindex(how_all); expected.index = grid.index
    spread = sd.reindex(how_all); spread.index = grid.index
    z = (grid - expected) / spread
    long = z.stack().rename("z").reset_index()
    long.columns = ["pickup_hour", "PULocationID", "z"]
    long["y"] = grid.stack().to_numpy()
    long["expected"] = expected.stack().to_numpy()
    zones = pd.read_csv(cfg["dataset"]["zone_lookup"]).set_index("LocationID")
    long["Zone"] = long["PULocationID"].map(zones["Zone"])
    long["in_train"] = long["pickup_hour"].isin(train.index)
    thr = cfg["anomaly"]["residual_z_threshold"]
    cand = long[long["z"].abs() >= thr].copy()
    cand["date"] = cand["pickup_hour"].dt.strftime("%Y-%m-%d")
    cand["note"] = cand["date"].map(HOLIDAY_NOTES).fillna("")
    cand["direction"] = np.where(cand["z"] > 0, "spike", "drop")
    top = cand.reindex(cand["z"].abs().sort_values(ascending=False).index).head(cfg["anomaly"]["top_n"])
    top.assign(z=top["z"].round(2), expected=top["expected"].round(2)).to_csv(tables / "demand_anomaly_candidates_top.csv", index=False)
    per_day = cand.groupby("date").agg(n_zone_hours=("z", "size"), n_drops=("direction", lambda d: (d == "drop").sum()),
                                       n_spikes=("direction", lambda d: (d == "spike").sum()))
    per_day["note"] = per_day.index.map(HOLIDAY_NOTES).fillna("")
    per_day.sort_values("n_zone_hours", ascending=False).to_csv(tables / "demand_anomaly_candidates_per_day.csv")
    print(f"ناحیه‌ساعت‌های با |z| ≥ {thr}: {len(cand):,} از {len(long):,}")
    print(per_day.sort_values("n_zone_hours", ascending=False).head(10).to_string())

    fig, axes = plt.subplots(2, 1, figsize=(12, 7))
    daily = cand.groupby(["date", "direction"]).size().unstack(fill_value=0)
    daily.index = pd.to_datetime(daily.index)
    daily = daily.reindex(pd.date_range(grid.index[0].normalize(), grid.index[-1].normalize()), fill_value=0)
    axes[0].bar(daily.index, daily.get("drop", 0), color="#c44e52", label="drops (z ≤ −4)")
    axes[0].bar(daily.index, daily.get("spike", 0), bottom=daily.get("drop", 0), color="#4c72b0", label="spikes (z ≥ 4)")
    axes[0].set_title("Number of (zone, hour) cells per day that deviate ≥ 4 SD from the zone × hour-of-week pattern (pattern fitted on train)")
    axes[0].legend()
    # نمونه: Midtown Center در روز رژه و ساعت DST
    for ax, (zid, lo, hi, title) in zip([axes[1]], [(161, "2019-03-16", "2019-03-17 23:00", "Midtown Center (161): St Patrick's parade Saturday vs expected")]):
        y = grid.loc[lo:hi, zid]
        ax.plot(y.index, y.values, color="black", lw=1.5, label="actual")
        ax.plot(y.index, expected.loc[lo:hi, zid].values, color="#dd8452", lw=1.2, ls="--", label="expected (zone × hour-of-week mean, train)")
        ax.fill_between(y.index, (expected - 2 * spread).loc[lo:hi, zid].values, (expected + 2 * spread).loc[lo:hi, zid].values,
                        color="#dd8452", alpha=0.15, label="±2 SD")
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figs / "fig08_demand_anomalies.png", dpi=150)
    plt.close(fig)
    return top


def trip_anomalies(cfg, figs, tables):
    s = pd.read_csv(cfg["dataset"]["processed_dir"] / "sample_trips.csv.gz", parse_dates=["tpep_pickup_datetime"])
    a = cfg["audit"]
    cats = {
        "negative_amounts": s["fare_amount"] < 0,
        "fare_over_200_short_trip": (s["fare_amount"] > 200) & (s["trip_distance"] < 2),
        "speed_over_80mph": s["speed_mph"] > a["max_speed_mph"],
        "duration_over_3h_under_1mi": (s["duration_min"] > a["max_trip_minutes"]) & (s["trip_distance"] < 1),
        "zero_distance_positive_fare": (s["trip_distance"] == 0) & (s["fare_amount"] > 10),
        "jfk_flat_rate_52": (s["RatecodeID"] == 2) & (s["fare_amount"] == 52),
        "long_trip_over_30mi_standard_rate": (s["RatecodeID"] == 1) & (s["trip_distance"] > 30),
    }
    verdict = {
        "negative_amounts": "خطای داده نیست؛ رکورد برگشت/اصلاح (همه‌ی مبالغ هم‌زمان منفی) — از سری تقاضا حذف نمی‌شود، از تحلیل مبلغ حذف می‌شود",
        "fare_over_200_short_trip": "خطای ورود دستی یا نرخ توافقی ثبت‌نشده — حذف از تحلیل کرایه",
        "speed_over_80mph": "خطای timestamp یا مسافت (ناممکن فیزیکی) — حذف در نسخه‌ی سخت‌گیرانه",
        "duration_over_3h_under_1mi": "تاکسی‌متر خاموش نشده — زمان پایان بی‌اعتبار، زمان شروع معتبر",
        "zero_distance_positive_fare": "مسافت ثبت نشده (GPS) ولی سفر واقعی بوده — فقط مسافت بی‌اعتبار",
        "jfk_flat_rate_52": "رخداد واقعی: نرخ ثابت JFK؛ هر قاعده‌ی پرت‌یابی باید RatecodeID را کنترل کند",
        "long_trip_over_30mi_standard_rate": "عمدتاً واقعی (سفر به حومه با نرخ استاندارد)؛ باید با مدت و کرایه سازگار باشد",
    }
    rows = []
    for name, m in cats.items():
        rows.append({"candidate_type": name, "n_in_sample": int(m.sum()), "pct_of_sample": round(100 * m.mean(), 3),
                     "median_fare": s.loc[m, "fare_amount"].median(), "median_distance": s.loc[m, "trip_distance"].median(),
                     "median_duration_min": s.loc[m, "duration_min"].median(), "verdict": verdict[name]})
    pd.DataFrame(rows).to_csv(tables / "trip_anomaly_candidates.csv", index=False)
    print(pd.DataFrame(rows)[["candidate_type", "n_in_sample", "pct_of_sample"]].to_string(index=False))
    ex = s[cats["speed_over_80mph"] | cats["fare_over_200_short_trip"] | cats["duration_over_3h_under_1mi"]].head(12)
    ex[["tpep_pickup_datetime", "tpep_dropoff_datetime", "PULocationID", "DOLocationID", "trip_distance", "duration_min",
        "speed_mph", "fare_amount", "RatecodeID", "payment_type"]].to_csv(tables / "trip_anomaly_examples.csv", index=False, float_format="%.2f")

    fig, ax = plt.subplots(figsize=(8, 5))
    ok = s[~s["hard_problem"]]
    ax.scatter(ok["trip_distance"].clip(0, 40), ok["fare_amount"].clip(-10, 300), s=2, alpha=0.15, color="grey", label="trips (2% sample)")
    for name, col in [("speed_over_80mph", "#c44e52"), ("fare_over_200_short_trip", "#dd8452"), ("jfk_flat_rate_52", "#55a868")]:
        m = cats[name]
        ax.scatter(s.loc[m, "trip_distance"].clip(0, 40), s.loc[m, "fare_amount"].clip(-10, 300), s=8, color=col, label=name)
    ax.set_xlabel("trip distance (miles, clipped at 40)")
    ax.set_ylabel("fare amount ($, clipped at 300)")
    ax.set_title("Trip-level anomaly candidates in the fare–distance plane")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(figs / "fig09_trip_anomalies.png", dpi=150)
    plt.close(fig)


def main():
    cfg = load_config("phase2")
    figs, tables = cfg["figures_dir"], cfg["tables_dir"]
    grid = load_grid(cfg)
    masks = split_masks(grid.index, cfg["split"])
    day_clustering(grid, cfg, figs, tables)
    demand_anomalies(grid, cfg, masks, figs, tables)
    trip_anomalies(cfg, figs, tables)


if __name__ == "__main__":
    main()
