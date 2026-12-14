"""فاز ۳ — ساخت داده‌ی آموزش/ارزیابی برای هر برش زمانی (fold) بدون نشت.

برای هر برش (cutoff):
  * بازه‌ی آموزش: train_start تا cutoff (شامل)؛ بازه‌ی ارزیابی: eval_days روز بعد از cutoff.
  * همه‌ی آماره‌های یادگرفته‌شده از داده — میانگین (ناحیه، ساعتِ هفته)، مقیاس ناحیه، سهم صفرها، آماره‌های سطح
    سفر و خوشه‌ی ناحیه — فقط از بازه‌ی آموزش همان برش ساخته می‌شوند. مقیاس‌بندی و imputation هم داخل
    Pipeline هر مدل و فقط روی آموزش برازش می‌شوند (src/models.py).
  * ویژگی‌های تاریخچه (lag) طبق تعریف فاز ۲ فقط به ≥ ۲۴ ساعت قبل نگاه می‌کنند؛ پس در بازه‌ی ارزیابی هم
    فقط از گذشته‌ی هر ساعت استفاده می‌شود (پیش‌بینی روز بعد).
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from src.cluster_zones import zone_profiles
from src.features import build_long_table, load_grid
from src.preprocess import AIRPORT_ZONES

AIRPORTS = list(AIRPORT_ZONES)


def between(index: pd.DatetimeIndex, start, end) -> np.ndarray:
    return (index >= pd.Timestamp(start)) & (index <= pd.Timestamp(end) + pd.Timedelta(hours=23))


def fit_zone_clusters(grid: pd.DataFrame, train_mask: np.ndarray, cfg: dict) -> pd.Series:
    """خوشه‌بندی نواحی (همان روش فاز ۲) فقط روی بازه‌ی آموزش این برش."""
    zc = cfg["zone_clusters"]
    share, _ = zone_profiles(grid, train_mask, zc["min_mean_trips_per_hour"])
    X = PCA(n_components=zc["n_pca_components"], random_state=0).fit_transform(share.to_numpy())
    lab = KMeans(n_clusters=zc["k"], n_init=10, random_state=0).fit_predict(X)
    # شماره‌گذاری ثابت: خوشه‌ها بر اساس تعداد نواحی مرتب می‌شوند تا بین foldها قابل مقایسه باشند
    s = pd.Series(lab, index=share.index)
    order = {old: new for new, old in enumerate(s.value_counts().index)}
    return s.map(order)


def trip_stats_until(cfg: dict, train_start, train_end) -> pd.DataFrame:
    """آماره‌های سطح ناحیه از نمونه‌ی ۲٪، فقط سفرهای تمیزِ بازه‌ی آموزش این برش."""
    s = pd.read_csv(cfg["dataset"]["processed_dir"] / "sample_trips.csv.gz", parse_dates=["tpep_pickup_datetime"])
    s = s[(~s["hard_problem"]) & (s["tpep_pickup_datetime"] >= pd.Timestamp(train_start))
          & (s["tpep_pickup_datetime"] <= pd.Timestamp(train_end) + pd.Timedelta(hours=23, minutes=59))
          & (~s["PULocationID"].isin([264, 265]))].copy()
    zones = pd.read_csv(cfg["dataset"]["zone_lookup"]).set_index("LocationID")
    s["do_borough"] = s["DOLocationID"].map(zones["Borough"])
    s["same_zone"] = (s["PULocationID"] == s["DOLocationID"]).astype(float)
    g = s.groupby("PULocationID")
    return pd.DataFrame({
        "median_trip_distance": g["trip_distance"].median(),
        "median_duration_min": g["duration_min"].median(),
        "share_to_manhattan": g["do_borough"].apply(lambda x: (x == "Manhattan").mean()),
        "share_to_airport": g["DOLocationID"].apply(lambda x: x.isin(AIRPORTS).mean()),
        "share_same_zone": g["same_zone"].mean(),
        "n_distinct_destinations": g["DOLocationID"].nunique(),
    })


def make_fold(grid: pd.DataFrame, cfg: dict, train_start, train_end, eval_start, eval_end):
    """جدول ویژگی آموزش و ارزیابی برای یک برش. خروجی: (train_df, eval_df)."""
    train_mask = between(grid.index, train_start, train_end)
    eval_mask = between(grid.index, eval_start, eval_end)
    clusters = fit_zone_clusters(grid, train_mask, cfg)
    stats = trip_stats_until(cfg, train_start, train_end)
    long = build_long_table(grid, cfg, {"train": train_mask}, cluster_series=clusters, trip_stats=stats)
    hour_in_train = pd.Series(train_mask, index=grid.index)
    hour_in_eval = pd.Series(eval_mask, index=grid.index)
    tr = long[long["pickup_hour"].map(hour_in_train).to_numpy() & long["y"].notna().to_numpy()].reset_index(drop=True)
    ev = long[long["pickup_hour"].map(hour_in_eval).to_numpy() & long["y"].notna().to_numpy()].reset_index(drop=True)
    # خط مبنای فصلی (همان ساعت هفته‌ی قبل) برای مقایسه؛ از ستون lag_168 که از خود grid آمده
    return tr, ev


def rolling_folds(grid: pd.DataFrame, cfg: dict):
    """تولید foldهای rolling-origin طبق configs/phase3.yaml."""
    f = cfg["folds"]
    for i, cutoff in enumerate(f["cutoffs"]):
        eval_start = pd.Timestamp(cutoff) + pd.Timedelta(days=1)
        eval_end = eval_start + pd.Timedelta(days=f["eval_days"] - 1)
        tr, ev = make_fold(grid, cfg, f["train_start"], cutoff, eval_start, eval_end)
        yield {"fold": i, "cutoff": cutoff, "eval_start": eval_start.date().isoformat(),
               "eval_end": eval_end.date().isoformat(), "train": tr, "eval": ev}


def final_split(grid: pd.DataFrame, cfg: dict):
    f = cfg["final"]
    return make_fold(grid, cfg, f["train_start"], f["train_end"], f["test_start"], f["test_end"])


if __name__ == "__main__":
    from src.config import load_config
    cfg = load_config("phase3")
    grid = load_grid(cfg)
    for fd in rolling_folds(grid, cfg):
        print(fd["fold"], fd["cutoff"], fd["eval_start"], fd["eval_end"], len(fd["train"]), len(fd["eval"]))
