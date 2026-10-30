"""فاز ۱ — ممیزی ساختار و کیفیت داده در یک گذر chunk‌ی روی فایل‌های خام.

به‌جای بارگذاری ~۲۳ میلیون ردیف در حافظه، هر فایل ماهانه به تکه‌های یک میلیون ردیفی خوانده می‌شود و
در همان گذر این‌ها ساخته می‌شود:

  * شمارش مقادیر گمشده، رکوردهای تکراری (hash کل ردیف) و رکوردهای ناممکن/مشکوک
    (آستانه‌ها در configs/phase1.yaml)؛
  * آماره‌های خلاصه‌ی ستون‌های عددی روی کل داده (min/max/mean/std) و شمارش ستون‌های دسته‌ای؛
  * جدول‌های تجمیعی: تعداد سفر به ازای (ساعت، ناحیه‌ی مبدأ)، جفت مبدأ–مقصد، ناحیه‌ی مبدأ و مقصد؛
  * یک نمونه‌ی تصادفی ۲٪ از سفرها (با seed ثابت) برای نمودارهای سطح سفر.

خروجی‌ها در data/processed/ (جدول‌های بزرگ) و reports/phase1/tables/ (جدول‌های گزارش) نوشته می‌شوند.

اجرا:  python -m src.audit
"""

import json
import time

import numpy as np
import pandas as pd

from src.config import load_config, raw_files

DATE_COLS = ["tpep_pickup_datetime", "tpep_dropoff_datetime"]
NUMERIC_COLS = [
    "passenger_count", "trip_distance", "fare_amount", "extra", "mta_tax", "tip_amount",
    "tolls_amount", "improvement_surcharge", "total_amount", "congestion_surcharge",
]
CATEGORICAL_COLS = ["VendorID", "RatecodeID", "store_and_fwd_flag", "payment_type", "passenger_count"]


def read_chunks(path, chunksize):
    """خواندن یک فایل ماهانه به صورت تکه‌تکه (csv.gz یا parquet)."""
    if path.suffix == ".parquet":
        # parquet فایل ماهانه کوچک است؛ یکجا خوانده و تکه می‌شود
        df = pd.read_parquet(path)
        for start in range(0, len(df), chunksize):
            yield df.iloc[start:start + chunksize]
    else:
        yield from pd.read_csv(
            path, chunksize=chunksize, dtype={"store_and_fwd_flag": "string"}, low_memory=False
        )


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """ستون‌های مشتق‌شده‌ای که در ممیزی و EDA لازم‌اند."""
    for c in DATE_COLS:
        if not pd.api.types.is_datetime64_any_dtype(df[c]):
            df[c] = pd.to_datetime(df[c], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    df["duration_min"] = (df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]).dt.total_seconds() / 60
    with np.errstate(divide="ignore", invalid="ignore"):
        df["speed_mph"] = np.where(df["duration_min"] > 0, df["trip_distance"] / (df["duration_min"] / 60), np.nan)
    df["pickup_hour"] = df["tpep_pickup_datetime"].dt.floor("h")
    return df


class Accumulator:
    """جمع‌کننده‌ی آماره‌ها و جدول‌های تجمیعی در طول گذر."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.a = cfg["audit"]
        self.months = cfg["dataset"]["months"]
        self.n_rows = 0
        self.per_file = []
        self.missing = None
        self.flags = {}
        self.hashes = []
        self.num_stats = {}
        self.cat_counts = {c: {} for c in CATEGORICAL_COLS}
        self.hourly_zone = []
        self.od_pairs = []
        self.samples = []
        self.structure = None
        self.zone_ids = set(pd.read_csv(cfg["dataset"]["zone_lookup"])["LocationID"])

    # ---------- کمکی ----------
    def _flag(self, name, mask):
        self.flags[name] = self.flags.get(name, 0) + int(np.asarray(mask).sum())

    def _num(self, df):
        for c in NUMERIC_COLS + ["duration_min", "speed_mph"]:
            s = df[c].dropna()
            s = s[np.isfinite(s)]
            st = self.num_stats.setdefault(c, {"n": 0, "sum": 0.0, "sumsq": 0.0, "min": np.inf, "max": -np.inf})
            st["n"] += len(s)
            st["sum"] += float(s.sum())
            st["sumsq"] += float((s.astype("float64") ** 2).sum())
            if len(s):
                st["min"] = min(st["min"], float(s.min()))
                st["max"] = max(st["max"], float(s.max()))

    def _cats(self, df):
        for c in CATEGORICAL_COLS:
            vc = df[c].value_counts(dropna=False)
            d = self.cat_counts[c]
            for k, v in vc.items():
                key = "NA" if pd.isna(k) else str(k)
                d[key] = d.get(key, 0) + int(v)

    # ---------- یک chunk ----------
    def update(self, raw: pd.DataFrame, file_month: str, chunk_idx: int):
        if self.structure is None:
            self.structure = pd.DataFrame({
                "column": raw.columns,
                "dtype_as_read": [str(t) for t in raw.dtypes],
                "example": [str(raw[c].iloc[0]) for c in raw.columns],
            })
        # hash کل ردیف خام برای تشخیص تکراری دقیق (ستون‌های عددی به float64 یکسان می‌شوند تا
        # تفاوت dtype بین chunkها — مثلاً int64 در یک chunk و float64 در chunk دیگر — hash را عوض نکند)
        to_hash = raw.copy()
        for c in to_hash.columns:
            if pd.api.types.is_numeric_dtype(to_hash[c]):
                to_hash[c] = to_hash[c].astype("float64")
        self.hashes.append(pd.util.hash_pandas_object(to_hash, index=False).to_numpy())

        miss = raw.isna().sum()
        self.missing = miss if self.missing is None else self.missing.add(miss, fill_value=0)

        df = add_derived(raw.copy())
        n = len(df)
        self.n_rows += n

        pu, do = df["tpep_pickup_datetime"], df["tpep_dropoff_datetime"]
        self._flag("pickup_unparseable", pu.isna())
        self._flag("pickup_outside_file_month", pu.dt.strftime("%Y-%m").ne(file_month) & pu.notna())
        self._flag("pickup_outside_subset_window", (pu < "2019-01-01") | (pu >= "2019-04-01"))
        self._flag("dropoff_before_pickup", df["duration_min"] < 0)
        self._flag("duration_zero", df["duration_min"] == 0)
        self._flag("duration_under_1min", (df["duration_min"] > 0) & (df["duration_min"] < 1))
        self._flag(f"duration_over_{self.a['max_trip_minutes']}min", df["duration_min"] > self.a["max_trip_minutes"])
        self._flag("distance_zero", df["trip_distance"] == 0)
        self._flag(f"distance_over_{self.a['max_trip_miles']}mi", df["trip_distance"] > self.a["max_trip_miles"])
        self._flag(f"speed_over_{self.a['max_speed_mph']}mph", df["speed_mph"] > self.a["max_speed_mph"])
        self._flag("fare_negative", df["fare_amount"] < 0)
        self._flag("fare_zero", df["fare_amount"] == 0)
        self._flag(f"fare_over_{self.a['max_fare']}", df["fare_amount"] > self.a["max_fare"])
        self._flag("total_amount_negative", df["total_amount"] < 0)
        self._flag("passengers_zero", df["passenger_count"] == 0)
        self._flag(f"passengers_over_{self.a['max_passengers']}", df["passenger_count"] > self.a["max_passengers"])
        self._flag("pu_zone_unknown_264_265", df["PULocationID"].isin([264, 265]))
        self._flag("do_zone_unknown_264_265", df["DOLocationID"].isin([264, 265]))
        self._flag("pu_zone_not_in_lookup", ~df["PULocationID"].isin(self.zone_ids))
        self._flag("ratecode_invalid", ~df["RatecodeID"].isin([1, 2, 3, 4, 5, 6]))
        self._flag("payment_type_invalid", ~df["payment_type"].isin([1, 2, 3, 4, 5, 6]))
        self._flag("tip_without_card_payment", (df["tip_amount"] > 0) & (df["payment_type"] != 1))
        # سفر «تمیز» = هیچ‌یک از مشکلات سخت را ندارد (تعریف اولیه؛ در فاز ۲ بازبینی می‌شود)
        hard_bad = (
            pu.isna() | (df["duration_min"] <= 0) | (df["duration_min"] > self.a["max_trip_minutes"])
            | (df["trip_distance"] <= 0) | (df["trip_distance"] > self.a["max_trip_miles"])
            | (df["speed_mph"] > self.a["max_speed_mph"]) | (df["fare_amount"] <= 0)
            | (df["PULocationID"].isin([264, 265])) | (pu < "2019-01-01") | (pu >= "2019-04-01")
        )
        self._flag("any_hard_problem", hard_bad)

        self._num(df)
        self._cats(df)

        # جدول‌های تجمیعی (روی همه‌ی رکوردهای داخل بازه؛ پاک‌سازی نهایی در فاز ۲)
        inwin = df[(pu >= "2019-01-01") & (pu < "2019-04-01")]
        self.hourly_zone.append(inwin.groupby(["pickup_hour", "PULocationID"]).size())
        self.od_pairs.append(inwin.groupby(["PULocationID", "DOLocationID"]).size())

        frac, seed = self.cfg["processing"]["sample_fraction"], self.cfg["processing"]["seed"]
        s = df.sample(frac=frac, random_state=seed + chunk_idx).copy()
        s["file_month"] = file_month
        s["hard_problem"] = hard_bad.loc[s.index].to_numpy()
        self.samples.append(s)

    # ---------- پایان ----------
    def finalize(self):
        out = self.cfg["dataset"]["processed_dir"]
        tables = self.cfg["tables_dir"]
        out.mkdir(parents=True, exist_ok=True)
        tables.mkdir(parents=True, exist_ok=True)

        # تکراری‌ها
        allh = np.concatenate(self.hashes)
        _, counts = np.unique(allh, return_counts=True)
        n_dup_rows = int((counts - 1).sum())  # ردیف‌های اضافه بر اولین رخداد

        # جدول ساختار
        self.structure.to_csv(tables / "structure_columns.csv", index=False)
        pd.DataFrame(self.per_file).to_csv(tables / "rows_per_file.csv", index=False)

        # مقادیر گمشده
        miss = pd.DataFrame({"missing": self.missing.astype(int)})
        miss["missing_pct"] = (100 * miss["missing"] / self.n_rows).round(3)
        miss.index.name = "column"
        miss.to_csv(tables / "missing_values.csv")

        # پرچم‌های کیفیت
        flags = pd.DataFrame({"count": pd.Series(self.flags)})
        flags["pct"] = (100 * flags["count"] / self.n_rows).round(4)
        flags.loc["exact_duplicate_rows"] = [n_dup_rows, round(100 * n_dup_rows / self.n_rows, 4)]
        flags.loc["total_rows"] = [self.n_rows, 100.0]
        flags.index.name = "check"
        flags.to_csv(tables / "quality_flags.csv")

        # آماره‌های عددی کل داده
        rows = []
        for c, st in self.num_stats.items():
            mean = st["sum"] / st["n"] if st["n"] else np.nan
            var = st["sumsq"] / st["n"] - mean ** 2 if st["n"] else np.nan
            rows.append({"column": c, "n": st["n"], "mean": mean, "std": np.sqrt(max(var, 0)),
                         "min": st["min"], "max": st["max"]})
        pd.DataFrame(rows).to_csv(tables / "numeric_summary_full.csv", index=False)

        with open(tables / "categorical_counts.json", "w", encoding="utf-8") as f:
            json.dump(self.cat_counts, f, ensure_ascii=False, indent=1)

        # جدول‌های تجمیعی
        hz = pd.concat(self.hourly_zone).groupby(level=[0, 1]).sum().rename("trips").reset_index()
        hz.to_csv(out / "hourly_zone_counts.csv.gz", index=False)
        od = pd.concat(self.od_pairs).groupby(level=[0, 1]).sum().rename("trips").reset_index()
        od.to_csv(out / "od_pairs.csv.gz", index=False)

        sample = pd.concat(self.samples)
        sample.to_csv(out / "sample_trips.csv.gz", index=False)

        meta = {"n_rows": self.n_rows, "n_sample": len(sample), "n_duplicate_rows": n_dup_rows,
                "hourly_zone_rows": len(hz), "od_pairs": len(od)}
        with open(out / "audit_meta.json", "w") as f:
            json.dump(meta, f, indent=1)
        return meta


def main():
    cfg = load_config("phase1")
    acc = Accumulator(cfg)
    t0 = time.time()
    chunk_idx = 0
    for path in raw_files(cfg):
        month = path.name.split("_")[-1][:7]
        n_file = 0
        for chunk in read_chunks(path, cfg["processing"]["chunksize"]):
            acc.update(chunk, month, chunk_idx)
            n_file += len(chunk)
            chunk_idx += 1
            print(f"{path.name}: {n_file:,} ردیف  ({time.time() - t0:.0f}s)", flush=True)
        acc.per_file.append({"file": path.name, "month": month, "rows": n_file})
    meta = acc.finalize()
    print("تمام شد:", meta, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
