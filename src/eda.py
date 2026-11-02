"""فاز ۱ — تحلیل اکتشافی (EDA) روی خروجی‌های src/audit.py.

ورودی‌ها (data/processed/): hourly_zone_counts، od_pairs، sample_trips + جدول نواحی.
خروجی‌ها: شکل‌ها در figures/phase1/ و چند جدول در reports/phase1/tables/.

برچسب‌های داخل شکل‌ها انگلیسی است (محدودیت فونت فارسی در matplotlib)؛ توضیح فارسی هر شکل در گزارش آمده است.

اجرا:  python -m src.eda
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import load_config

sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
BOROUGH_ORDER = ["Manhattan", "Queens", "Brooklyn", "Bronx", "Staten Island", "EWR", "Unknown"]


def load_inputs(cfg):
    proc = cfg["dataset"]["processed_dir"]
    hz = pd.read_csv(proc / "hourly_zone_counts.csv.gz", parse_dates=["pickup_hour"])
    od = pd.read_csv(proc / "od_pairs.csv.gz")
    sample = pd.read_csv(proc / "sample_trips.csv.gz", parse_dates=["tpep_pickup_datetime", "tpep_dropoff_datetime"])
    zones = pd.read_csv(cfg["dataset"]["zone_lookup"])
    zones["Borough"] = zones["Borough"].fillna("Unknown").replace({"N/A": "Unknown"})
    return hz, od, sample, zones


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("  ", path.name)


# ----------------------------------------------------------------------------- زمانی
def temporal_figures(hz, fig_dir, tables_dir):
    city = hz.groupby("pickup_hour")["trips"].sum()
    full_index = pd.date_range("2019-01-01", "2019-03-31 23:00", freq="h")
    city = city.reindex(full_index, fill_value=0)
    df = city.rename("trips").to_frame()
    df["date"] = df.index.date
    df["hour"] = df.index.hour
    df["dow"] = df.index.dayofweek
    df["weekend"] = df["dow"] >= 5

    # 1) سفرهای روزانه
    daily = df.groupby("date")["trips"].sum()
    daily.index = pd.to_datetime(daily.index)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(daily.index, daily.values, marker="o", ms=3, lw=1.2, color="#1f77b4")
    wk = daily[daily.index.dayofweek >= 5]
    ax.scatter(wk.index, wk.values, color="#d62728", s=18, zorder=3, label="weekend")
    ax.set_title("Daily yellow-taxi trips, Jan–Mar 2019 (all records in window)")
    ax.set_ylabel("trips per day")
    ax.legend(loc="lower right")
    ax.set_ylim(bottom=0)
    save(fig, fig_dir / "fig01_daily_trips.png")
    daily.rename("trips").to_csv(tables_dir / "daily_trips.csv")

    # 2) پروفایل ساعتی: روز کاری در برابر آخر هفته
    prof = df.groupby(["weekend", "hour"])["trips"].mean().unstack(0)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(prof.index, prof[False], marker="o", label="weekday (Mon–Fri)")
    ax.plot(prof.index, prof[True], marker="s", label="weekend (Sat–Sun)")
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("hour of day")
    ax.set_ylabel("mean trips per hour (citywide)")
    ax.set_title("Average hourly demand profile")
    ax.legend()
    ax.set_ylim(bottom=0)
    save(fig, fig_dir / "fig02_hourly_profile.png")

    # 3) heatmap ساعت × روز هفته
    hm = df.groupby(["dow", "hour"])["trips"].mean().unstack(1)
    hm.index = DOW
    fig, ax = plt.subplots(figsize=(11, 3.8))
    sns.heatmap(hm, cmap="viridis", ax=ax, cbar_kws={"label": "mean trips / hour"})
    ax.set_title("Mean hourly trips by day of week and hour (Jan–Mar 2019)")
    ax.set_xlabel("hour of day")
    ax.set_ylabel("")
    save(fig, fig_dir / "fig03_hour_dow_heatmap.png")
    hm.round(0).to_csv(tables_dir / "hour_dow_mean_trips.csv")

    # 4) دو هفته‌ی نمونه از سری ساعتی
    zoom = city["2019-02-04":"2019-02-17 23:00"]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(zoom.index, zoom.values, lw=1)
    for d in pd.date_range("2019-02-04", "2019-02-18", freq="D"):
        ax.axvline(d, color="grey", lw=0.5, alpha=0.5)
    ax.set_title("Citywide hourly trips, two sample weeks (4–17 Feb 2019)")
    ax.set_ylabel("trips per hour")
    ax.set_ylim(bottom=0)
    save(fig, fig_dir / "fig04_hourly_two_weeks.png")

    # 5) خودهمبستگی سری ساعتی تا ۸ روز
    x = city.values.astype(float)
    x = x - x.mean()
    lags = np.arange(0, 24 * 8 + 1)
    acf = np.array([np.sum(x[: len(x) - k] * x[k:]) / np.sum(x * x) for k in lags])
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(lags, acf, lw=1.2)
    for k in (24, 48, 72, 96, 120, 144, 168):
        ax.axvline(k, color="grey", lw=0.6, ls="--")
    ax.set_xlabel("lag (hours)")
    ax.set_ylabel("autocorrelation")
    ax.set_title("Autocorrelation of citywide hourly trips (dashed = multiples of 24h; 168h = one week)")
    save(fig, fig_dir / "fig05_acf_hourly.png")
    pd.DataFrame({"lag_h": [1, 2, 3, 6, 12, 24, 48, 168], "acf": acf[[1, 2, 3, 6, 12, 24, 48, 168]]}).round(3).to_csv(
        tables_dir / "acf_selected_lags.csv", index=False)

    # ساعت‌هایی که سفر صفر یا بسیار کم ثبت شده (کاندید داده‌ی ناقص)
    low = df[df["trips"] < 0.2 * df.groupby(["dow", "hour"])["trips"].transform("median")]
    low[["trips"]].to_csv(tables_dir / "low_count_hours.csv")
    return daily


# ----------------------------------------------------------------------------- تک‌متغیره
def univariate_figures(sample, cat_counts, fig_dir, tables_dir):
    s = sample
    cols = {
        "trip_distance": ("trip distance (miles)", (0, 25)),
        "duration_min": ("trip duration (minutes)", (0, 90)),
        "fare_amount": ("fare amount ($)", (0, 80)),
        "tip_amount": ("tip amount, card payments only ($)", (0, 15)),
        "total_amount": ("total amount ($)", (0, 100)),
        "speed_mph": ("average speed (mph)", (0, 50)),
    }
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, (c, (label, rng)) in zip(axes.ravel(), cols.items()):
        v = s[c] if c != "tip_amount" else s.loc[s["payment_type"] == 1, c]
        v = v.dropna()
        clipped = ((v < rng[0]) | (v > rng[1])).mean() * 100
        ax.hist(v.clip(*rng), bins=60, color="#4c72b0")
        ax.set_xlabel(label)
        ax.set_title(f"{c}  (median={v.median():.2f}; {clipped:.1f}% outside shown range)", fontsize=9)
        ax.set_ylabel("trips (2% sample)")
    save(fig, fig_dir / "fig06_univariate_hist.png")

    # chandak summary با quantileها از نمونه
    q = s[list(cols) + ["passenger_count"]].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).T
    q.round(2).to_csv(tables_dir / "numeric_quantiles_sample.csv")

    # دسته‌ای‌ها از شمارش کل داده
    labels = {
        "payment_type": {"1": "credit card", "2": "cash", "3": "no charge", "4": "dispute", "5": "unknown", "6": "voided"},
        "RatecodeID": {"1": "standard", "2": "JFK", "3": "Newark", "4": "Nassau/Westchester", "5": "negotiated", "6": "group", "99": "99 (invalid)"},
        "VendorID": {"1": "CMT (1)", "2": "VeriFone (2)", "4": "4 (other)"},
        "passenger_count": None,
    }
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, (c, lab) in zip(axes, labels.items()):
        cnt = pd.Series(cat_counts[c])
        cnt.index = cnt.index.astype(str)
        if c == "passenger_count":
            cnt.index = cnt.index.str.replace(".0", "", regex=False)
            cnt = cnt.loc[sorted(cnt.index, key=lambda k: float(k) if k != "NA" else 99)]
        else:
            cnt.index = [lab.get(k.replace(".0", ""), k) for k in cnt.index]
        share = 100 * cnt / cnt.sum()
        share.plot.bar(ax=ax, color="#55a868")
        ax.set_title(c)
        ax.set_ylabel("% of trips")
        ax.tick_params(axis="x", rotation=45)
        for i, v in enumerate(share.values):
            if v >= 0.5:
                ax.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
    save(fig, fig_dir / "fig07_categorical_shares.png")


# ----------------------------------------------------------------------------- چندمتغیره
def multivariate_figures(sample, fig_dir, tables_dir):
    s = sample[~sample["hard_problem"]].copy()
    std = s[s["RatecodeID"] == 1]

    # مسافت در برابر کرایه (نرخ استاندارد) + سفرهای JFK
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ax = axes[0]
    hb = ax.hexbin(std["trip_distance"].clip(0, 25), std["fare_amount"].clip(0, 80), gridsize=60, bins="log", cmap="Blues")
    xs = np.linspace(0, 25, 50)
    ax.plot(xs, 2.5 + 2.5 * xs, color="red", lw=1, label="metered rate, no waiting: $2.50 + $2.50/mile")
    ax.set_xlabel("trip distance (miles)")
    ax.set_ylabel("fare amount ($)")
    ax.set_title("Distance vs fare, standard rate (RatecodeID=1)")
    ax.legend(loc="upper left", fontsize=8)
    fig.colorbar(hb, ax=ax, label="log10(count)")
    ax = axes[1]
    jfk = s[s["RatecodeID"] == 2]
    ax.hist(jfk["fare_amount"].clip(0, 100), bins=50, color="#dd8452")
    ax.set_title(f"JFK flat-rate trips (RatecodeID=2), n={len(jfk):,}")
    ax.set_xlabel("fare amount ($)")
    save(fig, fig_dir / "fig08_distance_fare.png")

    # مسافت در برابر مدت
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ax = axes[0]
    hb = ax.hexbin(std["trip_distance"].clip(0, 25), std["duration_min"].clip(0, 90), gridsize=60, bins="log", cmap="Greens")
    ax.set_xlabel("trip distance (miles)")
    ax.set_ylabel("duration (minutes)")
    ax.set_title("Distance vs duration (standard rate)")
    fig.colorbar(hb, ax=ax, label="log10(count)")
    # سرعت میانه بر حسب ساعت روز
    ax = axes[1]
    s["hour"] = s["tpep_pickup_datetime"].dt.hour
    s["weekend"] = s["tpep_pickup_datetime"].dt.dayofweek >= 5
    med = s.groupby(["weekend", "hour"])["speed_mph"].median().unstack(0)
    ax.plot(med.index, med[False], marker="o", label="weekday")
    ax.plot(med.index, med[True], marker="s", label="weekend")
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("pickup hour")
    ax.set_ylabel("median speed (mph)")
    ax.set_title("Median trip speed by hour (congestion signal)")
    ax.legend()
    save(fig, fig_dir / "fig09_distance_duration_speed.png")
    med.round(2).to_csv(tables_dir / "median_speed_by_hour.csv")

    # انعام بر حسب نوع پرداخت و ساعت
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    pt = s[s["payment_type"].isin([1, 2])].copy()
    pt["tip_pct"] = 100 * pt["tip_amount"] / pt["fare_amount"].replace(0, np.nan)
    pt["payment"] = pt["payment_type"].map({1: "card", 2: "cash"})
    sns.boxplot(data=pt, x="payment", y="tip_pct", ax=ax, showfliers=False)
    ax.set_ylabel("tip as % of fare")
    ax.set_title("Recorded tip by payment type (cash tips are not recorded)")
    ax = axes[1]
    card = pt[pt["payment"] == "card"]
    card.groupby("hour")["tip_pct"].median().plot(ax=ax, marker="o")
    ax.set_xlabel("pickup hour")
    ax.set_ylabel("median tip % (card)")
    ax.set_title("Median card tip % by hour of day")
    save(fig, fig_dir / "fig10_tip_payment.png")

    # همبستگی‌های عددی
    num = s[["trip_distance", "duration_min", "fare_amount", "tip_amount", "tolls_amount", "total_amount", "passenger_count", "speed_mph"]]
    corr = num.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Spearman correlation (2% sample, hard problems removed)")
    save(fig, fig_dir / "fig11_correlation.png")
    corr.round(3).to_csv(tables_dir / "spearman_correlation.csv")


# ----------------------------------------------------------------------------- مکانی
def spatial_figures(hz, od, zones, fig_dir, tables_dir):
    zinfo = zones.set_index("LocationID")
    pu = hz.groupby("PULocationID")["trips"].sum().sort_values(ascending=False)
    pu_df = pu.rename("trips").to_frame().join(zinfo[["Borough", "Zone"]])
    pu_df["share_pct"] = 100 * pu_df["trips"] / pu_df["trips"].sum()
    pu_df["cum_share_pct"] = pu_df["share_pct"].cumsum()
    pu_df.to_csv(tables_dir / "pickup_zones_ranked.csv")

    # 12) بیست ناحیه‌ی اول
    top = pu_df.head(20)
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = top["Borough"].map({"Manhattan": "#4c72b0", "Queens": "#dd8452", "Brooklyn": "#55a868"}).fillna("grey")
    ax.barh(top["Zone"] + " (" + top["Borough"].str[:3] + ")", top["share_pct"], color=colors)
    ax.invert_yaxis()
    ax.set_xlabel("% of all pickups")
    ax.set_title("Top 20 pickup zones (Jan–Mar 2019)")
    save(fig, fig_dir / "fig12_top_pickup_zones.png")

    # 13) تمرکز: سهم تجمعی + سهم borough
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    ax.plot(np.arange(1, len(pu_df) + 1), pu_df["cum_share_pct"], lw=2)
    for k, ytxt in zip((10, 20, 50), (10, 25, 40)):
        ax.axvline(k, color="grey", ls="--", lw=0.7)
        ax.text(k + 3, ytxt, f"top {k} zones: {pu_df['cum_share_pct'].iloc[k-1]:.0f}% of pickups", fontsize=8)
    ax.set_xlabel("zones ranked by pickups")
    ax.set_ylabel("cumulative % of pickups")
    ax.set_title("Concentration of pickups across zones")
    ax = axes[1]
    bor = pu_df.groupby("Borough")["trips"].sum()
    do = od.groupby("DOLocationID")["trips"].sum().rename("trips").to_frame().join(zinfo[["Borough"]])
    bor_do = do.groupby("Borough")["trips"].sum()
    bdf = pd.DataFrame({"pickup": 100 * bor / bor.sum(), "dropoff": 100 * bor_do / bor_do.sum()}).reindex(BOROUGH_ORDER).fillna(0)
    bdf.plot.bar(ax=ax)
    ax.set_ylabel("% of trips")
    ax.set_title("Share of pickups / dropoffs by borough")
    ax.tick_params(axis="x", rotation=30)
    save(fig, fig_dir / "fig13_zone_concentration_borough.png")
    bdf.round(2).to_csv(tables_dir / "borough_shares.csv")

    # 14) جریان borough به borough
    odb = od.join(zinfo["Borough"].rename("PU_b"), on="PULocationID").join(zinfo["Borough"].rename("DO_b"), on="DOLocationID")
    mat = odb.groupby(["PU_b", "DO_b"])["trips"].sum().unstack().reindex(index=BOROUGH_ORDER, columns=BOROUGH_ORDER).fillna(0)
    share = 100 * mat / mat.values.sum()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(share, annot=True, fmt=".1f", cmap="YlOrRd", ax=ax, cbar_kws={"label": "% of all trips"})
    ax.set_xlabel("dropoff borough")
    ax.set_ylabel("pickup borough")
    ax.set_title("Origin–destination flow between boroughs")
    save(fig, fig_dir / "fig14_od_borough_matrix.png")
    share.round(2).to_csv(tables_dir / "od_borough_share.csv")

    # 15) پراکندگی تقاضا بین نواحی: میانگین ساعتی و درصد ساعت‌های صفر
    n_hours = 24 * 90
    zstats = pd.DataFrame({
        "mean_trips_per_hour": pu / n_hours,
        "hours_with_trips": hz.groupby("PULocationID").size(),
    })
    zstats["zero_hour_pct"] = 100 * (1 - zstats["hours_with_trips"] / n_hours)
    zstats = zstats.join(zinfo[["Borough", "Zone"]])
    zstats.to_csv(tables_dir / "zone_sparsity.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    ax.hist(np.log10(zstats["mean_trips_per_hour"].clip(lower=1e-3)), bins=40, color="#8172b3")
    ax.set_xlabel("log10(mean pickups per hour)")
    ax.set_ylabel("number of zones")
    ax.set_title("Zones differ by 4+ orders of magnitude in demand")
    ax = axes[1]
    ax.hist(zstats["zero_hour_pct"], bins=40, color="#8172b3")
    ax.set_xlabel("% of hours with zero pickups")
    ax.set_ylabel("number of zones")
    ax.set_title("Sparsity of the target per zone")
    save(fig, fig_dir / "fig15_zone_sparsity.png")

    # 16) پروفایل ساعتی نرمال‌شده‌ی چند ناحیه‌ی نمونه (انگیزه‌ی خوشه‌بندی فاز ۲)
    examples = {"Midtown Center": 161, "JFK Airport": 132, "East Village": 79, "Upper East Side North": 236,
                "Williamsburg (North Side)": 255, "Financial District North": 87}
    sub = hz[hz["PULocationID"].isin(examples.values())].copy()
    sub["hour"] = sub["pickup_hour"].dt.hour
    sub["weekend"] = sub["pickup_hour"].dt.dayofweek >= 5
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, wk in zip(axes, [False, True]):
        for name, zid in examples.items():
            p = sub[(sub["PULocationID"] == zid) & (sub["weekend"] == wk)].groupby("hour")["trips"].mean()
            p = p.reindex(range(24), fill_value=0)
            ax.plot(p.index, p / p.sum(), marker=".", label=name)
        ax.set_title("weekend" if wk else "weekday")
        ax.set_xlabel("hour of day")
        ax.set_xticks(range(0, 24, 3))
    axes[0].set_ylabel("share of the zone's daily pickups")
    axes[0].legend(fontsize=8)
    fig.suptitle("Normalized hourly demand profiles of example zones")
    save(fig, fig_dir / "fig16_zone_profiles.png")

    # 17) سری زمانی روزانه‌ی چند ناحیه
    sub2 = hz[hz["PULocationID"].isin([161, 132, 79])].copy()
    sub2["date"] = sub2["pickup_hour"].dt.floor("D")
    d = sub2.groupby(["date", "PULocationID"])["trips"].sum().unstack()
    names = {zid: name for name, zid in examples.items()}
    d.columns = [f"{names[z]} ({z})" for z in d.columns]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    d.plot(ax=ax, lw=1.2)
    ax.set_ylabel("pickups per day")
    ax.set_title("Daily pickups in three example zones")
    ax.set_ylim(bottom=0)
    save(fig, fig_dir / "fig17_zone_daily.png")


# ----------------------------------------------------------------------------- جریان داده
def data_flow_figure(fig_dir):
    """نمودار ساده‌ی اجزای داده و مسیر پردازش فاز ۱."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    def box(x, y, w, h, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=color, ec="#333", lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, color="#333", lw=1))

    box(0.2, 2.6, 2.6, 1.6, "TLC yellow trip records\n3 monthly files (2019-01..03)\n22.5M rows x 18 columns\n1 row = 1 trip", "#dbe9f6")
    box(0.2, 0.4, 2.6, 1.2, "taxi_zone_lookup.csv\n265 rows: LocationID ->\nZone, Borough\n(also joined in EDA)", "#dbe9f6")
    box(3.6, 1.6, 2.4, 1.9, "src/audit.py\nchunked pass (1M rows)\nparse timestamps,\nderive duration & speed,\nquality flags, hashes", "#fde9c9")
    box(6.9, 3.2, 2.3, 1.1, "hourly_zone_counts\n(pickup_hour, PULocationID)\n302k rows", "#e2f0d9")
    box(6.9, 1.85, 2.3, 1.1, "od_pairs\n(PU zone, DO zone)\n41.6k rows", "#e2f0d9")
    box(6.9, 0.5, 2.3, 1.1, "sample_trips (2%)\n450k trips, all columns\n+ derived + flags", "#e2f0d9")
    box(10.0, 2.6, 1.9, 1.5, "src/eda.py\nfigures + tables\n(temporal, spatial)", "#f6dbe9")
    box(10.0, 0.6, 1.9, 1.5, "src/baseline.py\ndense grid\n2160 h x 261 zones", "#f6dbe9")
    arrow(2.8, 3.4, 3.6, 2.9)
    arrow(2.8, 1.0, 3.6, 2.2)
    arrow(6.0, 2.9, 6.9, 3.7)
    arrow(6.0, 2.5, 6.9, 2.4)
    arrow(6.0, 2.1, 6.9, 1.1)
    arrow(9.2, 3.7, 10.0, 3.4)
    arrow(9.2, 2.4, 10.0, 3.1)
    arrow(9.2, 1.0, 10.0, 2.8)
    arrow(9.2, 3.6, 10.0, 1.5)
    ax.set_title("Phase-1 data flow: raw files -> one chunked audit pass -> small aggregates -> EDA / baselines", fontsize=10)
    save(fig, fig_dir / "fig00_data_flow.png")


# ----------------------------------------------------------------------------- کیفیت
def quality_figure(tables_dir, fig_dir):
    flags = pd.read_csv(tables_dir / "quality_flags.csv", index_col=0)
    flags = flags.drop(index=["total_rows"]).sort_values("pct", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(flags.index, flags["pct"], color="#c44e52")
    for i, v in enumerate(flags["pct"]):
        ax.text(v, i, f" {v:.2f}%", va="center", fontsize=8)
    ax.set_xlabel("% of all rows")
    ax.set_title("Data-quality checks on the full 3-month subset")
    ax.set_xscale("symlog", linthresh=0.01)
    save(fig, fig_dir / "fig18_quality_flags.png")


def main():
    cfg = load_config("phase1")
    fig_dir, tables_dir = cfg["figures_dir"], cfg["tables_dir"]
    fig_dir.mkdir(parents=True, exist_ok=True)
    hz, od, sample, zones = load_inputs(cfg)
    with open(tables_dir / "categorical_counts.json", encoding="utf-8") as f:
        cat_counts = json.load(f)
    print("نمودار جریان داده")
    data_flow_figure(fig_dir)
    print("شکل‌های زمانی")
    temporal_figures(hz, fig_dir, tables_dir)
    print("شکل‌های تک‌متغیره")
    univariate_figures(sample, cat_counts, fig_dir, tables_dir)
    print("شکل‌های چندمتغیره")
    multivariate_figures(sample, fig_dir, tables_dir)
    print("شکل‌های مکانی")
    spatial_figures(hz, od, zones, fig_dir, tables_dir)
    print("شکل کیفیت")
    quality_figure(tables_dir, fig_dir)


if __name__ == "__main__":
    main()
