"""فاز ۲ — زنجیره‌ی پاک‌سازی سطح سفر و ساخت سری تقاضای ساعتی هر ناحیه.

تمام قواعد پاک‌سازی از configs/phase2.yaml (و آستانه‌های configs/phase1.yaml) خوانده می‌شوند؛ هیچ تغییر
دستی روی داده انجام نمی‌شود. فایل‌های خام در یک گذر تکه‌تکه خوانده می‌شوند و برای هر سفر فقط چند عدد
فشرده نگه داشته می‌شود (hash ردیف، شاخص ساعت، ناحیه‌ی مبدأ، پرچم‌های مشکل)؛ سپس همه‌ی تصمیم‌ها
(تکراری‌ها، قواعد حذف، شمارش ساعتی) در حافظه و به‌صورت برداری انجام می‌شود.

خروجی‌ها (data/processed/phase2/):
  hourly_zone_counts_minimal.csv.gz   سری هدف با پاک‌سازی حداقلی  (نسخه‌ی اصلی)
  hourly_zone_counts_strict.csv.gz    سری هدف با پاک‌سازی سخت‌گیرانه (تحلیل حساسیت)
  zone_trip_stats_train.csv           آماره‌های سطح ناحیه از سفرهای تمیزِ بازه‌ی آموزش (ویژگی‌های مکانی)
و در reports/phase2/tables/:
  cleaning_log.csv                    تعداد و درصد ردیف‌های حذف‌شده به تفکیک قاعده و نسخه

اجرا:  python -m src.preprocess
"""

import time

import numpy as np
import pandas as pd

from src.audit import add_derived, read_chunks
from src.config import load_config, raw_files

AIRPORT_ZONES = {132: "JFK", 138: "LaGuardia", 1: "Newark"}


def trip_flags(df: pd.DataFrame, a: dict) -> dict:
    """پرچم‌های بولی هر قاعده‌ی پاک‌سازی برای یک chunk (df باید ستون‌های مشتق‌شده را داشته باشد)."""
    pu = df["tpep_pickup_datetime"]
    return {
        "outside_window": (pu.isna() | (pu < "2019-01-01") | (pu >= "2019-04-01")).to_numpy(),
        "unknown_pu_zone": df["PULocationID"].isin([264, 265]).to_numpy(),
        "hard_problem": (
            (df["duration_min"] <= 0) | (df["duration_min"] > a["max_trip_minutes"])
            | (df["trip_distance"] <= 0) | (df["trip_distance"] > a["max_trip_miles"])
            | (df["speed_mph"] > a["max_speed_mph"]) | (df["fare_amount"] <= 0)
        ).fillna(True).to_numpy(),
    }


def row_hashes(raw: pd.DataFrame) -> np.ndarray:
    """hash کل ردیف خام با dtype یکسان‌شده (همان تعریف فاز ۱)."""
    to_hash = raw.copy()
    for c in to_hash.columns:
        if pd.api.types.is_numeric_dtype(to_hash[c]):
            to_hash[c] = to_hash[c].astype("float64")
    return pd.util.hash_pandas_object(to_hash, index=False).to_numpy()


def extract_compact(cfg: dict):
    """گذر روی فایل‌های خام؛ برای هر سفر: hash، شاخص ساعت، ناحیه‌ی مبدأ و پرچم‌ها."""
    a = cfg["audit"]
    grid_start = pd.Timestamp(cfg["grid"]["start"])
    hashes, hour_idx, zones, flags = [], [], [], {k: [] for k in ["outside_window", "unknown_pu_zone", "hard_problem"]}
    t0 = time.time()
    for path in raw_files(cfg):
        n = 0
        for chunk in read_chunks(path, cfg["processing"]["chunksize"]):
            hashes.append(row_hashes(chunk))
            df = add_derived(chunk.copy())
            h = ((df["pickup_hour"] - grid_start) / pd.Timedelta(hours=1))
            hour_idx.append(h.fillna(-1).astype("int32").to_numpy())
            zones.append(df["PULocationID"].astype("int16").to_numpy())
            for k, v in trip_flags(df, a).items():
                flags[k].append(v)
            n += len(chunk)
            print(f"{path.name}: {n:,} ردیف ({time.time() - t0:.0f}s)", flush=True)
    out = {
        "hash": np.concatenate(hashes),
        "hour_idx": np.concatenate(hour_idx),
        "zone": np.concatenate(zones),
    }
    for k, v in flags.items():
        out[k] = np.concatenate(v)
    return out


def mark_duplicates(h: np.ndarray) -> np.ndarray:
    """True برای هر ردیفی که hash آن قبلاً دیده شده (اولین رخداد نگه داشته می‌شود)."""
    order = np.argsort(h, kind="stable")
    sorted_h = h[order]
    dup_sorted = np.zeros(len(h), dtype=bool)
    dup_sorted[1:] = sorted_h[1:] == sorted_h[:-1]
    dup = np.zeros(len(h), dtype=bool)
    dup[order] = dup_sorted
    return dup


def hourly_counts(hour_idx, zone, keep, n_hours):
    """شمارش سفرهای نگه‌داشته‌شده به ازای (ساعت، ناحیه) با bincount."""
    hi, z = hour_idx[keep], zone[keep]
    key = hi.astype(np.int64) * 300 + z.astype(np.int64)
    counts = np.bincount(key, minlength=n_hours * 300)
    nz = np.nonzero(counts)[0]
    return pd.DataFrame({"hour_idx": nz // 300, "PULocationID": nz % 300, "trips": counts[nz]})


def zone_stats_from_sample(cfg: dict) -> pd.DataFrame:
    """آماره‌های سطح ناحیه از نمونه‌ی ۲٪ فاز ۱، فقط سفرهای تمیزِ بازه‌ی آموزش (بدون نشت از اعتبارسنجی/آزمون)."""
    sp = cfg["split"]
    s = pd.read_csv(cfg["dataset"]["processed_dir"] / "sample_trips.csv.gz",
                    parse_dates=["tpep_pickup_datetime"])
    s = s[(~s["hard_problem"]) & (s["tpep_pickup_datetime"] >= sp["train_start"])
          & (s["tpep_pickup_datetime"] <= sp["train_end"] + " 23:59:59")
          & (~s["PULocationID"].isin([264, 265]))].copy()
    zones = pd.read_csv(cfg["dataset"]["zone_lookup"]).set_index("LocationID")
    s["do_borough"] = s["DOLocationID"].map(zones["Borough"])
    s["pu_borough"] = s["PULocationID"].map(zones["Borough"])
    s["same_zone"] = (s["PULocationID"] == s["DOLocationID"]).astype(float)
    g = s.groupby("PULocationID")
    stats = pd.DataFrame({
        "n_sample_trips_train": g.size(),
        "median_trip_distance": g["trip_distance"].median(),
        "median_duration_min": g["duration_min"].median(),
        "mean_fare": g["fare_amount"].mean(),
        "share_card_payment": g["payment_type"].apply(lambda x: (x == 1).mean()),
        "share_to_manhattan": g["do_borough"].apply(lambda x: (x == "Manhattan").mean()),
        "share_to_airport": g["DOLocationID"].apply(lambda x: x.isin(list(AIRPORT_ZONES)).mean()),
        "share_same_zone": g["same_zone"].mean(),
        "n_distinct_destinations": g["DOLocationID"].nunique(),
    })
    stats["is_airport"] = stats.index.isin(list(AIRPORT_ZONES)).astype(int)
    stats = stats.join(zones[["Borough", "Zone"]])
    return stats


def main():
    cfg = load_config("phase2")
    out = cfg["phase_processed_dir"]
    tables = cfg["tables_dir"]
    out.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    n_hours = int((pd.Timestamp(cfg["grid"]["end"]) - pd.Timestamp(cfg["grid"]["start"])) / pd.Timedelta(hours=1)) + 1

    c = extract_compact(cfg)
    n = len(c["hash"])
    dup = mark_duplicates(c["hash"])
    rules = cfg["cleaning"]

    log = []
    keep_min = np.ones(n, dtype=bool)
    for name, mask in [("outside_window", c["outside_window"]), ("unknown_pu_zone", c["unknown_pu_zone"]),
                       ("exact_duplicate", dup)]:
        key = {"outside_window": "drop_outside_window", "unknown_pu_zone": "drop_unknown_pu_zone",
               "exact_duplicate": "drop_exact_duplicates"}[name]
        if rules["minimal"].get(key, False):
            newly = keep_min & mask
            log.append({"variant": "minimal", "rule": name, "rows_dropped": int(newly.sum()), "pct": 100 * newly.sum() / n})
            keep_min &= ~mask
    log.append({"variant": "minimal", "rule": "TOTAL_KEPT", "rows_dropped": int(keep_min.sum()), "pct": 100 * keep_min.sum() / n})

    keep_strict = keep_min.copy()
    if rules["strict"].get("drop_hard_problems", False):
        newly = keep_strict & c["hard_problem"]
        log.append({"variant": "strict", "rule": "hard_problem", "rows_dropped": int(newly.sum()), "pct": 100 * newly.sum() / n})
        keep_strict &= ~c["hard_problem"]
    log.append({"variant": "strict", "rule": "TOTAL_KEPT", "rows_dropped": int(keep_strict.sum()), "pct": 100 * keep_strict.sum() / n})
    pd.DataFrame(log).round(4).to_csv(tables / "cleaning_log.csv", index=False)

    hours = pd.date_range(cfg["grid"]["start"], cfg["grid"]["end"], freq="h")
    for variant, keep in [("minimal", keep_min), ("strict", keep_strict)]:
        hc = hourly_counts(c["hour_idx"], c["zone"], keep, n_hours)
        hc.insert(0, "pickup_hour", hours[hc["hour_idx"].to_numpy()])
        hc.drop(columns="hour_idx").to_csv(out / f"hourly_zone_counts_{variant}.csv.gz", index=False)
        print(f"{variant}: {int(keep.sum()):,} سفر → {len(hc):,} ردیف (ساعت، ناحیه)")

    stats = zone_stats_from_sample(cfg)
    stats.round(4).to_csv(out / "zone_trip_stats_train.csv")
    print("آماره‌های ناحیه‌ای:", stats.shape)
    print(pd.DataFrame(log).to_string(index=False))


if __name__ == "__main__":
    main()
