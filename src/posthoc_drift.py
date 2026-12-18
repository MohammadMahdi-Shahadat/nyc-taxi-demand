"""فاز ۳ — آزمایش پس‌ازآزمون (post-hoc) درباره‌ی سوگیری مثبت HistGBM روی مجموعه‌ی آزمون.

فرضیه‌ی تحلیل خطا: ویژگی‌های «سطح/روند» تقویمی (month، time_index) که فقط دو هفته‌ی اول مارس را در آموزش
دیده‌اند، در نیمه‌ی دوم مارس سطح تقاضا را بالا برآورد می‌کنند. این آزمایش همان مدل را بدون این دو ویژگی،
با همان پیکربندی منتخب، روی برش‌های rolling و سپس روی آزمون اجرا می‌کند.

مهم: این آزمایش بعد از دیدن نتیجه‌ی آزمون طراحی شده و در جدول benchmark اصلی نمی‌آید؛ فقط به‌عنوان
تشخیص گزارش می‌شود و تصمیم نهایی درباره‌ی حذف این ویژگی‌ها به فاز ۴ (با داده‌ی جدید) موکول می‌شود.

اجرا:  python -m src.posthoc_drift
"""

import json
import time

import pandas as pd

from src.config import load_config
from src.dataset import final_split, rolling_folds
from src.features import load_grid
from src.models import ALL_FEATURES, make_model, metrics


def main():
    cfg = load_config("phase3")
    tables = cfg["tables_dir"]
    best = json.load(open(tables / "best_configs.json"))["hgb_poisson"]
    grid = load_grid(cfg)
    variants = {"all_features": ALL_FEATURES,
                "no_month_time_index": [c for c in ALL_FEATURES if c not in ("month", "time_index")]}
    rows = []
    for fd in rolling_folds(grid, cfg):
        y_tr = fd["train"]["y"].to_numpy()
        for name, cols in variants.items():
            t0 = time.time()
            p = make_model("hgb_poisson", best, feature_subset=cols).fit(fd["train"], y_tr).predict(fd["eval"])
            rows.append({"split": f"fold{fd['fold']}", "variant": name, **metrics(fd["eval"]["y"], p), "fit_seconds": round(time.time() - t0)})
            print(rows[-1]["split"], name, round(rows[-1]["MAE"], 3), round(rows[-1]["bias"], 3), flush=True)
    tr, te = final_split(grid, cfg)
    y_tr = tr["y"].to_numpy()
    for name, cols in variants.items():
        p = make_model("hgb_poisson", best, feature_subset=cols).fit(tr, y_tr).predict(te)
        rows.append({"split": "test", "variant": name, **metrics(te["y"], p)})
        print("test", name, round(rows[-1]["MAE"], 3), round(rows[-1]["bias"], 3), flush=True)
    res = pd.DataFrame(rows).round(4)
    res.to_csv(tables / "posthoc_drift_features.csv", index=False)
    print(res.pivot(index="split", columns="variant", values=["MAE", "bias"]).round(3).to_string())


if __name__ == "__main__":
    main()
