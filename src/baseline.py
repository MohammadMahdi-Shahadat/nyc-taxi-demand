"""فاز ۱ — تعریف و محاسبه‌ی خط مبنا برای پیش‌بینی تقاضای ساعتی هر ناحیه.

هدف: y(z, h) = تعداد سفرهای شروع‌شده از ناحیه‌ی z در ساعت h.
جدول متراکم (همه‌ی نواحی × همه‌ی ساعت‌های ۱ ژانویه تا ۳۱ مارس) ساخته می‌شود و ساعت‌های بدون سفر صفر می‌گیرند.

دو خط مبنا (PROJECT_CARD بخش ۸):
  * seasonal_naive : ŷ(z, h) = y(z, h − 168)  (همان ساعت هفته‌ی قبل)
  * zone_how_mean  : میانگین y برای (ناحیه، روز هفته، ساعت) روی بازه‌ی آموزش

ارزیابی روی بازه‌های اعتبارسنجی و آزمون (تقسیم زمانی configs/phase1.yaml) با MAE، RMSE، wMAPE؛
جداگانه برای ۲۰ ناحیه‌ی پرتقاضا و بقیه.

اجرا:  python -m src.baseline
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import load_config


def dense_grid(hz: pd.DataFrame) -> pd.DataFrame:
    """جدول (ساعت × ناحیه) با صفر برای ساعت‌های بدون سفر. نواحی 264/265 (نامشخص) حذف می‌شوند."""
    hz = hz[~hz["PULocationID"].isin([264, 265])]
    hours = pd.date_range("2019-01-01", "2019-03-31 23:00", freq="h")
    grid = hz.pivot(index="pickup_hour", columns="PULocationID", values="trips").reindex(hours).fillna(0)
    return grid.astype(int)


def metrics(y: pd.DataFrame, yhat: pd.DataFrame) -> dict:
    err = (yhat - y).to_numpy().ravel()
    yv = y.to_numpy().ravel()
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "wMAPE_pct": float(100 * np.sum(np.abs(err)) / np.sum(yv)),
    }


def evaluate(grid: pd.DataFrame, cfg: dict):
    sp = cfg["split"]
    train = grid.loc[sp["train_start"]: sp["train_end"] + " 23:00"]
    top20 = grid.sum().sort_values(ascending=False).index[:20]
    rest = [z for z in grid.columns if z not in top20]

    # خط مبنای ۱: همان ساعت هفته‌ی قبل
    naive = grid.shift(168)

    # خط مبنای ۲: میانگین ناحیه × ساعتِ هفته روی آموزش
    how = train.index.dayofweek * 24 + train.index.hour
    means = train.groupby(how).mean()
    full_how = grid.index.dayofweek * 24 + grid.index.hour
    how_mean = means.reindex(full_how)
    how_mean.index = grid.index

    rows = []
    for split in ["val", "test"]:
        lo, hi = sp[f"{split}_start"], sp[f"{split}_end"] + " 23:00"
        y = grid.loc[lo:hi]
        for name, pred in [("seasonal_naive", naive), ("zone_how_mean", how_mean)]:
            p = pred.loc[lo:hi]
            for scope, cols in [("all_zones", grid.columns), ("top20_zones", top20), ("other_zones", rest)]:
                m = metrics(y[cols], p[cols])
                rows.append({"split": split, "baseline": name, "scope": scope, **m})
            # نسخه‌ی شهری: جمع همه‌ی نواحی در هر ساعت
            m = metrics(y.sum(axis=1).to_frame(), p.sum(axis=1).to_frame())
            rows.append({"split": split, "baseline": name, "scope": "citywide_total", **m})
    res = pd.DataFrame(rows)
    return res, naive, how_mean, top20


def main():
    cfg = load_config("phase1")
    proc, tables, figs = cfg["dataset"]["processed_dir"], cfg["tables_dir"], cfg["figures_dir"]
    hz = pd.read_csv(proc / "hourly_zone_counts.csv.gz", parse_dates=["pickup_hour"])
    grid = dense_grid(hz)
    print(f"جدول متراکم: {grid.shape[0]} ساعت × {grid.shape[1]} ناحیه؛ سهم سلول‌های صفر: {(grid == 0).mean().mean():.1%}")

    res, naive, how_mean, top20 = evaluate(grid, cfg)
    res = res.round(3)
    res.to_csv(tables / "baseline_results.csv", index=False)
    print(res.to_string(index=False))

    # شکل: یک هفته‌ی آزمون در ناحیه‌ی Midtown Center (161) و یک ناحیه‌ی کم‌تقاضا
    sp = cfg["split"]
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for ax, zid, name in zip(axes, [161, 7], ["Midtown Center (161)", "Astoria (7)"]):
        lo, hi = sp["test_start"], pd.Timestamp(sp["test_start"]) + pd.Timedelta(days=7)
        y = grid.loc[lo:hi, zid]
        ax.plot(y.index, y.values, color="black", lw=1.3, label="actual")
        ax.plot(y.index, naive.loc[lo:hi, zid].values, color="#dd8452", lw=1, label="seasonal naive (t-168h)")
        ax.plot(y.index, how_mean.loc[lo:hi, zid].values, color="#4c72b0", lw=1, ls="--", label="zone × hour-of-week mean")
        ax.set_title(name)
        ax.set_ylabel("pickups / hour")
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle("Baselines vs actual, first test week (16–23 Mar 2019)")
    fig.tight_layout()
    fig.savefig(figs / "fig19_baseline_example.png", dpi=150)
    plt.close(fig)
    print("   fig19_baseline_example.png")


if __name__ == "__main__":
    main()
