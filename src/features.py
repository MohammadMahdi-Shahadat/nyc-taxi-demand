"""فاز ۲ — جدول متراکم (ساعت × ناحیه)، تقسیم زمانی و مهندسی ویژگی.

ورودی:  data/processed/phase2/hourly_zone_counts_minimal.csv.gz  (خروجی src.preprocess)
        data/processed/phase2/zone_trip_stats_train.csv
        data/processed/phase2/zone_clusters.csv                  (خروجی src.cluster_zones؛ اختیاری)
خروجی: data/processed/phase2/features_{train,val,test}.csv.gz   (یک ردیف = یک (ساعت، ناحیه))
        data/processed/phase2/scaling_params_train.csv
        reports/phase2/tables/feature_list.csv                   فهرست ویژگی‌ها و منطق هر کدام

قاعده‌ی ضدنشت: افق پیش‌بینی ۲۴ ساعت است؛ هر ویژگی پویا فقط از مقادیر تا ساعت t-24 ساخته می‌شود و هر
آماره‌ی سطح ناحیه فقط روی بازه‌ی آموزش محاسبه می‌شود.

اجرا:  python -m src.features
"""

import numpy as np
import pandas as pd

from src.config import load_config

# ----------------------------------------------------------------------------- فهرست ویژگی‌ها
FEATURES = [
    # (نام، گروه، چه اطلاعاتی اضافه می‌کند، چرا بدون نشت است)
    ("hour", "زمانی", "ساعت شبانه‌روز (۰–۲۳)؛ چرخه‌ی روزانه‌ی تقاضا (شکل ۲ فاز ۱)", "از تقویم معلوم است"),
    ("dow", "زمانی", "روز هفته (۰=دوشنبه)؛ چرخه‌ی هفتگی", "از تقویم معلوم است"),
    ("is_weekend", "زمانی", "شنبه/یکشنبه؛ رژیم متفاوت شبانه", "از تقویم معلوم است"),
    ("hour_of_week", "زمانی", "ساعتِ هفته (۰–۱۶۷)؛ تعامل ساعت × روز هفته در یک متغیر", "از تقویم معلوم است"),
    ("month", "زمانی", "ماه (۱–۳)؛ تغییر فصلی آرام", "از تقویم معلوم است"),
    ("hour_sin", "زمانی/چرخه‌ای", "sin(2π·hour/24)؛ پیوستگی ۲۳→۰ را حفظ می‌کند", "از تقویم معلوم است"),
    ("hour_cos", "زمانی/چرخه‌ای", "cos(2π·hour/24)", "از تقویم معلوم است"),
    ("dow_sin", "زمانی/چرخه‌ای", "sin(2π·dow/7)؛ پیوستگی یکشنبه→دوشنبه", "از تقویم معلوم است"),
    ("dow_cos", "زمانی/چرخه‌ای", "cos(2π·dow/7)", "از تقویم معلوم است"),
    ("is_holiday", "زمانی", "تعطیل رسمی فدرال (۱ ژانویه، ۲۱ ژانویه، ۱۸ فوریه)؛ افت تقاضای شبیه یکشنبه", "تقویم تعطیلات از قبل معلوم است"),
    ("day_after_holiday", "زمانی", "روز بعد از تعطیل؛ بازگشت تدریجی تقاضا", "تقویم تعطیلات از قبل معلوم است"),
    ("time_index", "زمانی", "ساعت‌های گذشته از شروع بازه؛ روند خطی آرام", "از تقویم معلوم است"),
    ("lag_24", "تاریخچه", "تقاضای همان ساعت دیروز", "t−24 ≥ افق"),
    ("lag_48", "تاریخچه", "تقاضای همان ساعت پریروز", "t−48"),
    ("lag_72", "تاریخچه", "سه روز قبل", "t−72"),
    ("lag_168", "تاریخچه", "همان ساعت هفته‌ی قبل (خط مبنای فصلی)", "t−168"),
    ("lag_336", "تاریخچه", "همان ساعت دو هفته قبل", "t−336؛ در هفته‌ی اول آموزش موجود نیست (NaN ساختاری)"),
    ("roll_mean_24", "تاریخچه", "میانگین ۲۴ ساعت منتهی به t−24؛ سطح تقاضای اخیر ناحیه", "پنجره کاملاً قبل از t−24"),
    ("roll_mean_168", "تاریخچه", "میانگین ۷ روز منتهی به t−24؛ سطح هفتگی ناحیه", "پنجره کاملاً قبل از t−24"),
    ("same_hour_week_mean", "تاریخچه", "میانگین همان ساعتِ هفته در تا ۴ هفته‌ی قبل (هر چند هفته موجود باشد)", "فقط lagهای ≥۱۶۸"),
    ("zone_how_mean_train", "ناحیه‌ای", "میانگین تاریخی (ناحیه، ساعتِ هفته) روی بازه‌ی آموزش؛ همان خط مبنای ۲ فاز ۱", "فقط روی آموزش محاسبه شده"),
    ("zone_mean_log", "ناحیه‌ای", "log(1+میانگین تقاضای ساعتی ناحیه در آموزش)؛ مقیاس ناحیه", "فقط روی آموزش"),
    ("zone_zero_share", "ناحیه‌ای", "سهم ساعت‌های صفر ناحیه در آموزش؛ تُنُکی هدف", "فقط روی آموزش"),
    ("zone_cluster", "ناحیه‌ای", "برچسب خوشه‌ی پروفایل تقاضا (src.cluster_zones)؛ «نوع» ناحیه", "خوشه‌بندی فقط روی پروفایل آموزش"),
    ("is_airport", "مکانی", "JFK / LaGuardia / Newark؛ الگوی وابسته به پرواز", "ایستا"),
    ("borough_code", "مکانی", "borough ناحیه (کد دسته‌ای)", "ایستا"),
    ("median_trip_distance", "مکانی", "میانه‌ی مسافت سفرهای شروع‌شده از ناحیه (نمونه‌ی تمیز آموزش)؛ نواحی حومه‌ای/فرودگاهی سفر بلند دارند", "فقط نمونه‌ی آموزش"),
    ("median_duration_min", "مکانی", "میانه‌ی مدت سفر از ناحیه؛ نشانه‌ی ترافیک محلی", "فقط نمونه‌ی آموزش"),
    ("share_to_manhattan", "مکانی", "سهم سفرهای ناحیه که مقصدشان منهتن است؛ جهت جریان", "فقط نمونه‌ی آموزش"),
    ("share_to_airport", "مکانی", "سهم سفرهای ناحیه به فرودگاه", "فقط نمونه‌ی آموزش"),
    ("share_same_zone", "مکانی", "سهم سفرهای داخل همان ناحیه؛ نواحی بزرگ/خودبسنده", "فقط نمونه‌ی آموزش"),
    ("n_distinct_destinations", "مکانی", "تعداد مقصدهای متمایز؛ پراکندگی تقاضا", "فقط نمونه‌ی آموزش"),
]
NUMERIC_TO_SCALE = ["lag_24", "lag_48", "lag_72", "lag_168", "lag_336", "roll_mean_24", "roll_mean_168",
                    "same_hour_week_mean", "zone_how_mean_train", "zone_mean_log", "zone_zero_share",
                    "median_trip_distance", "median_duration_min", "share_to_manhattan", "share_to_airport",
                    "share_same_zone", "n_distinct_destinations", "time_index"]


def load_grid(cfg: dict, variant: str = "minimal") -> pd.DataFrame:
    """جدول متراکم ساعت × ناحیه؛ ساعت‌های بدون سفر = ۰؛ ساعت تغییر ساعت تابستانی = NaN."""
    # سری هدف همیشه خروجی زنجیره‌ی پاک‌سازی فاز ۲ است (مستقل از فازی که اجرا می‌شود)
    hz = pd.read_csv(cfg["dataset"]["processed_dir"] / "phase2" / f"hourly_zone_counts_{variant}.csv.gz", parse_dates=["pickup_hour"])
    hours = pd.date_range(cfg["grid"]["start"], cfg["grid"]["end"], freq="h")
    grid = hz.pivot(index="pickup_hour", columns="PULocationID", values="trips").reindex(hours).fillna(0.0)
    grid.index.name = "pickup_hour"
    for h in cfg["grid"]["missing_hours"]:
        grid.loc[pd.Timestamp(h)] = np.nan
    return grid


def split_masks(index: pd.DatetimeIndex, sp: dict):
    def between(a, b):
        return (index >= pd.Timestamp(a)) & (index <= pd.Timestamp(b) + pd.Timedelta(hours=23))
    return {"train": between(sp["train_start"], sp["train_end"]),
            "val": between(sp["val_start"], sp["val_end"]),
            "test": between(sp["test_start"], sp["test_end"])}


def temporal_features(index: pd.DatetimeIndex, cfg: dict) -> pd.DataFrame:
    f = pd.DataFrame(index=index)
    f["hour"] = index.hour
    f["dow"] = index.dayofweek
    f["is_weekend"] = (index.dayofweek >= 5).astype(int)
    f["hour_of_week"] = index.dayofweek * 24 + index.hour
    f["month"] = index.month
    f["hour_sin"] = np.sin(2 * np.pi * index.hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * index.hour / 24)
    f["dow_sin"] = np.sin(2 * np.pi * index.dayofweek / 7)
    f["dow_cos"] = np.cos(2 * np.pi * index.dayofweek / 7)
    hol = pd.to_datetime(cfg["features"]["holidays"])
    days = index.normalize()
    f["is_holiday"] = days.isin(hol).astype(int)
    f["day_after_holiday"] = days.isin(hol + pd.Timedelta(days=1)).astype(int)
    f["time_index"] = np.arange(len(index))
    return f


def history_features(grid: pd.DataFrame, cfg: dict) -> dict:
    """ویژگی‌های تاریخچه‌ای برای همه‌ی نواحی هم‌زمان (هر کدام یک DataFrame ساعت × ناحیه)."""
    fc = cfg["features"]
    h = fc["horizon_hours"]
    # برای ساخت lag، ساعت DST با میانگین دو همسایه‌اش پر می‌شود (هدف خودش NaN می‌ماند)
    g = grid.interpolate(limit=1, limit_direction="both")
    out = {}
    for L in fc["lags"]:
        assert L >= h, "lag کوچک‌تر از افق پیش‌بینی مجاز نیست"
        out[f"lag_{L}"] = g.shift(L)
    for W in fc["rolling_mean_windows"]:
        out[f"roll_mean_{W}"] = g.shift(h).rolling(W, min_periods=max(1, W // 2)).mean()
    weeks = [g.shift(168 * k) for k in range(1, fc["same_hour_weeks"] + 1)]
    out["same_hour_week_mean"] = pd.concat(weeks, axis=1, keys=range(len(weeks))).T.groupby(level=1).mean().T
    return out


def zone_features(grid: pd.DataFrame, cfg: dict, masks: dict, cluster_series: pd.Series | None = None,
                  trip_stats: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """آماره‌های سطح ناحیه از بازه‌ی آموزش + آماره‌های سطح سفر (نمونه‌ی آموزش) + خوشه.

    cluster_series / trip_stats اختیاری‌اند (فاز ۳ آن‌ها را به ازای هر fold می‌سازد)؛ در غیر این صورت از
    فایل‌های فاز ۲ خوانده می‌شوند."""
    train = grid[masks["train"]]
    how = train.index.dayofweek * 24 + train.index.hour
    how_mean = train.groupby(how).mean()                       # ۱۶۸ × نواحی
    zstat = pd.DataFrame({
        "zone_mean_log": np.log1p(train.mean()),
        "zone_zero_share": (train == 0).mean(),
    })
    zstat.index.name = "PULocationID"
    trip = trip_stats if trip_stats is not None else pd.read_csv(cfg["phase_processed_dir"] / "zone_trip_stats_train.csv", index_col=0)
    zones = pd.read_csv(cfg["dataset"]["zone_lookup"]).set_index("LocationID")
    bor_codes = {b: i for i, b in enumerate(["Manhattan", "Queens", "Brooklyn", "Bronx", "Staten Island", "EWR", "Unknown"])}
    zstat["borough_code"] = zones["Borough"].reindex(zstat.index).fillna("Unknown").map(bor_codes)
    zstat["is_airport"] = zstat.index.isin([132, 138, 1]).astype(int)
    for c in ["median_trip_distance", "median_duration_min", "share_to_manhattan", "share_to_airport",
              "share_same_zone", "n_distinct_destinations"]:
        zstat[c] = trip[c].reindex(zstat.index)
    # نواحی خیلی کم‌تقاضا در نمونه حضور ندارند → با میانه‌ی نواحی هم‌borough پر می‌شوند (نه میانگین کل)
    for c in ["median_trip_distance", "median_duration_min", "share_to_manhattan", "share_to_airport",
              "share_same_zone", "n_distinct_destinations"]:
        zstat[c] = zstat.groupby("borough_code")[c].transform(lambda x: x.fillna(x.median()))
        zstat[c] = zstat[c].fillna(zstat[c].median())
    cl_path = cfg["phase_processed_dir"] / "zone_clusters.csv"
    if cluster_series is not None:
        zstat["zone_cluster"] = cluster_series.reindex(zstat.index).fillna(-1).astype(int)
    elif cl_path.exists():
        cl = pd.read_csv(cl_path, index_col=0)["cluster"]
        zstat["zone_cluster"] = cl.reindex(zstat.index).fillna(-1).astype(int)
    else:
        zstat["zone_cluster"] = -1
    return zstat, how_mean


def build_long_table(grid, cfg, masks, cluster_series=None, trip_stats=None):
    temporal = temporal_features(grid.index, cfg)
    hist = history_features(grid, cfg)
    zstat, how_mean = zone_features(grid, cfg, masks, cluster_series, trip_stats)
    full_how = grid.index.dayofweek * 24 + grid.index.hour
    how_feat = how_mean.reindex(full_how)
    how_feat.index = grid.index

    parts = []
    for z in grid.columns:
        d = temporal.copy()
        d.insert(0, "PULocationID", z)
        d.insert(1, "y", grid[z].to_numpy())
        for k, v in hist.items():
            d[k] = v[z].to_numpy()
        d["zone_how_mean_train"] = how_feat[z].to_numpy()
        for c in zstat.columns:
            d[c] = zstat.loc[z, c]
        parts.append(d)
    long = pd.concat(parts)
    long.index.name = "pickup_hour"
    long = long.reset_index()
    return long


def fit_scaling(train: pd.DataFrame) -> pd.DataFrame:
    """پارامترهای استانداردسازی (میانگین/انحراف معیار) فقط از آموزش."""
    p = pd.DataFrame({"mean": train[NUMERIC_TO_SCALE].mean(), "std": train[NUMERIC_TO_SCALE].std().replace(0, 1)})
    p.index.name = "feature"
    return p


def scale_features(df: pd.DataFrame, params: pd.DataFrame) -> pd.DataFrame:
    """اعمال استانداردسازی با پارامترهای آموزش (برای فاز ۳)."""
    out = df.copy()
    for c in params.index:
        out[c] = (out[c] - params.loc[c, "mean"]) / params.loc[c, "std"]
    return out


def main():
    cfg = load_config("phase2")
    out, tables = cfg["phase_processed_dir"], cfg["tables_dir"]
    grid = load_grid(cfg)
    masks = split_masks(grid.index, cfg["split"])
    long = build_long_table(grid, cfg, masks)
    print(f"جدول بلند: {long.shape[0]:,} ردیف × {long.shape[1]} ستون")

    hour_mask = {k: pd.Series(v, index=grid.index) for k, v in masks.items()}
    for name in ["train", "val", "test"]:
        part = long[long["pickup_hour"].map(hour_mask[name]).to_numpy()]
        part = part[part["y"].notna()]          # ساعت DST از همه‌ی بخش‌ها حذف می‌شود
        part.to_csv(out / f"features_{name}.csv.gz", index=False)
        print(f"  {name}: {len(part):,} ردیف، {part['pickup_hour'].min()} تا {part['pickup_hour'].max()}")
    train = long[long["pickup_hour"].map(hour_mask["train"]).to_numpy()]
    fit_scaling(train).round(6).to_csv(out / "scaling_params_train.csv")

    fl = pd.DataFrame(FEATURES, columns=["feature", "group", "what_it_adds", "why_leakage_safe"])
    fl["missing_in_train_pct"] = fl["feature"].map(lambda c: round(100 * train[c].isna().mean(), 2) if c in train else np.nan)
    fl.to_csv(tables / "feature_list.csv", index=False)
    print(fl[["feature", "group", "missing_in_train_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
