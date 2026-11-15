"""فاز ۲ — مقایسه‌ی نمایش‌های مختلف ویژگی‌های زمانی چرخه‌ای (الزام مسیر الف).

سؤال: ساعت و روز هفته را چطور به مدل بدهیم؟ (۱) عدد ساده، (۲) سینوس/کسینوس، (۳) one-hot،
(۴) one-hot ساعتِ هفته (۱۶۸ سطح). هر نمایش با یک مدل خطی (Ridge) و یک مدل درختی
(HistGradientBoosting) روی آموزش برازش و روی اعتبارسنجی سنجیده می‌شود؛ یک بار فقط با ویژگی‌های تقویمی +
مقیاس ناحیه، یک بار با اضافه شدن ویژگی‌های تاریخچه (lag). هدف log(1+y) است و خطا روی مقیاس اصلی گزارش
می‌شود. این یک آزمایش کمکی برای انتخاب نمایش است، نه مدل‌سازی فاز ۳.

اجرا:  python -m src.compare_encodings
"""

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from src.config import load_config

BASE = ["zone_mean_log", "is_holiday", "is_weekend"]
HISTORY = ["lag_24", "lag_168", "roll_mean_24", "roll_mean_168", "same_hour_week_mean"]


def design(df: pd.DataFrame, encoding: str, with_history: bool) -> pd.DataFrame:
    cols = list(BASE) + (HISTORY if with_history else [])
    X = df[cols].copy()
    if encoding == "numeric":
        X["hour"], X["dow"] = df["hour"], df["dow"]
    elif encoding == "cyclic":
        for c in ["hour_sin", "hour_cos", "dow_sin", "dow_cos"]:
            X[c] = df[c]
    elif encoding == "onehot_hour_dow":
        X = pd.concat([X, pd.get_dummies(df["hour"], prefix="h", dtype=float),
                       pd.get_dummies(df["dow"], prefix="d", dtype=float)], axis=1)
    elif encoding == "onehot_hour_of_week":
        X = pd.concat([X, pd.get_dummies(df["hour_of_week"], prefix="how", dtype=float)], axis=1)
    return X.fillna(0.0)


def metrics(y, yhat):
    err = yhat - y
    return {"MAE": np.mean(np.abs(err)), "RMSE": np.sqrt(np.mean(err ** 2)), "wMAPE_pct": 100 * np.sum(np.abs(err)) / np.sum(y)}


def main():
    cfg = load_config("phase2")
    proc, tables = cfg["phase_processed_dir"], cfg["tables_dir"]
    train = pd.read_csv(proc / "features_train.csv.gz")
    val = pd.read_csv(proc / "features_val.csv.gz")
    y_tr, y_va = np.log1p(train["y"].to_numpy()), val["y"].to_numpy()
    rows = []
    for with_history in [False, True]:
        for enc in ["numeric", "cyclic", "onehot_hour_dow", "onehot_hour_of_week"]:
            Xtr, Xva = design(train, enc, with_history), design(val, enc, with_history)
            Xva = Xva.reindex(columns=Xtr.columns, fill_value=0.0)
            for model_name, model in [("ridge", Ridge(alpha=1.0)),
                                      ("hist_gbm", HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, random_state=0))]:
                t0 = time.time()
                model.fit(Xtr, y_tr)
                pred = np.expm1(model.predict(Xva)).clip(min=0)
                m = metrics(y_va, pred)
                rows.append({"features": "calendar+zone" + ("+history" if with_history else ""), "encoding": enc,
                             "model": model_name, "n_columns": Xtr.shape[1], **m, "fit_seconds": time.time() - t0})
                print(f"{rows[-1]['features']:>22} {enc:>20} {model_name:>9}  MAE={m['MAE']:.3f} wMAPE={m['wMAPE_pct']:.2f}%  ({Xtr.shape[1]} cols)", flush=True)
    res = pd.DataFrame(rows).round(3)
    res.to_csv(tables / "encoding_comparison.csv", index=False)


if __name__ == "__main__":
    main()
