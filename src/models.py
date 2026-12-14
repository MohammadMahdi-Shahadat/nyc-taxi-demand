"""فاز ۳ — خانواده‌های مدل، پیش‌پردازش داخل Pipeline (بدون نشت) و معیارها.

خانواده‌ها:
  * قاعده‌ای: seasonal_naive (y در ۱۶۸ ساعت قبل)، persistence_24 (y در ۲۴ ساعت قبل)،
    zone_how_mean (میانگین ناحیه × ساعتِ هفته روی آموزش)
  * خطی: ridge — Ridge روی y خام با one-hot ساعتِ هفته/خوشه/borough + عددی‌های استانداردشده؛
    ridge_log — همان مدل روی log(1+y) (برای نشان دادن سوگیری بازتبدیل)
  * GLM: poisson_glm — رگرسیون پواسون (پیوند log)؛ ویژگی‌های شمارشی با log(1+x) وارد می‌شوند
  * boosting: hgb_poisson — HistGradientBoosting با زیان پواسون، ویژگی‌های دسته‌ای به‌صورت native
  * bagging: random_forest — RandomForest روی هدف خام

هر Pipeline شامل imputation و مقیاس‌بندی خودش است و فقط با fit روی داده‌ی آموزش همان fold برازش می‌شود.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features import FEATURES

ALL_FEATURES = [f[0] for f in FEATURES]
CATEGORICAL = ["hour_of_week", "zone_cluster", "borough_code"]
BINARY = ["is_weekend", "is_holiday", "day_after_holiday", "is_airport"]
NUMERIC = [c for c in ALL_FEATURES if c not in CATEGORICAL + BINARY + ["hour", "dow", "month"]]
HISTORY = ["lag_24", "lag_48", "lag_72", "lag_168", "lag_336", "roll_mean_24", "roll_mean_168", "same_hour_week_mean"]
ZONE = ["zone_how_mean_train", "zone_mean_log", "zone_zero_share", "zone_cluster", "is_airport", "borough_code",
        "median_trip_distance", "median_duration_min", "share_to_manhattan", "share_to_airport", "share_same_zone",
        "n_distinct_destinations"]
COUNT_LIKE = HISTORY + ["zone_how_mean_train"]


# ----------------------------------------------------------------------------- معیارها
def metrics(y, yhat) -> dict:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float).clip(min=0)
    err = yhat - y
    ss_res, ss_tot = np.sum(err ** 2), np.sum((y - y.mean()) ** 2)
    eps = 1e-9
    dev = 2 * np.mean(np.where(y > 0, y * np.log((y + eps) / (yhat + eps)), 0) - (y - yhat))
    return {"MAE": float(np.mean(np.abs(err))), "RMSE": float(np.sqrt(np.mean(err ** 2))),
            "R2": float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan,
            "wMAPE_pct": float(100 * np.sum(np.abs(err)) / max(np.sum(y), eps)),
            "poisson_deviance": float(dev), "bias": float(np.mean(err))}


# ----------------------------------------------------------------------------- خط‌مبناها
def rule_baselines(df: pd.DataFrame) -> dict:
    """پیش‌بینی‌های قاعده‌ای از ستون‌های جدول ویژگی (همه فقط از گذشته)."""
    return {
        "seasonal_naive": df["lag_168"].fillna(df["lag_24"]).to_numpy(),
        "persistence_24": df["lag_24"].to_numpy(),
        "zone_how_mean": df["zone_how_mean_train"].to_numpy(),
    }


# ----------------------------------------------------------------------------- پوشش‌ها
class LogTargetRegressor:
    """مدل روی log(1+y) برازش می‌شود و expm1 پیش‌بینی برمی‌گرداند."""

    def __init__(self, model):
        self.model = model

    def fit(self, X, y):
        self.model.fit(X, np.log1p(y))
        return self

    def predict(self, X):
        return np.expm1(self.model.predict(X)).clip(min=0)


class ColumnSelector:
    """انتخاب ستون‌ها قبل از مدل (تا جدول کامل به هر مدل داده شود)."""

    def __init__(self, cols, model):
        self.cols, self.model = cols, model

    def fit(self, X, y):
        self.model.fit(X[self.cols], y)
        return self

    def predict(self, X):
        return np.asarray(self.model.predict(X[self.cols])).clip(min=0)


def _linear_preprocessor(numeric_cols, log_inputs=False):
    """one-hot دسته‌ای‌ها + imputation و استانداردسازی عددی‌ها. با log_inputs ویژگی‌های شمارشی قبل از
    استانداردسازی log(1+x) می‌شوند تا با پیوند log مدل سازگار باشند."""
    count_cols = [c for c in numeric_cols if c in COUNT_LIKE]
    other_cols = [c for c in numeric_cols if c not in COUNT_LIKE]
    num_count = [("impute", SimpleImputer(strategy="median"))]
    if log_inputs:
        num_count.append(("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")))
    num_count.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("bin", "passthrough", BINARY),
        ("cnt", Pipeline(num_count), count_cols),
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), other_cols),
    ])


def make_model(name: str, params: dict, feature_subset=None):
    """ساخت مدل با نام خانواده و پارامترها. feature_subset برای ablation."""
    cols = list(feature_subset) if feature_subset is not None else ALL_FEATURES
    numeric = [c for c in NUMERIC if c in cols]
    if name == "ridge":
        return Pipeline([("prep", _linear_preprocessor(numeric)), ("model", Ridge(alpha=params["alpha"]))])
    if name == "ridge_log":
        return LogTargetRegressor(Pipeline([("prep", _linear_preprocessor(numeric, log_inputs=True)),
                                            ("model", Ridge(alpha=params["alpha"]))]))
    if name == "poisson_glm":
        return Pipeline([("prep", _linear_preprocessor(numeric, log_inputs=True)),
                         ("model", PoissonRegressor(alpha=params["alpha"], solver="newton-cholesky", max_iter=300))])
    if name == "hgb_poisson":
        cat_mask = [c in CATEGORICAL for c in cols]
        return ColumnSelector(cols, HistGradientBoostingRegressor(loss="poisson", random_state=0,
                                                                  categorical_features=cat_mask, **params))
    if name == "random_forest":
        return ColumnSelector(cols, Pipeline([("impute", SimpleImputer(strategy="median")),
                                              ("model", RandomForestRegressor(random_state=0, n_jobs=2, **params))]))
    raise ValueError(name)


def feature_subsets():
    """زیرمجموعه‌های ویژگی برای ablation."""
    return {"all": ALL_FEATURES,
            "no_history": [c for c in ALL_FEATURES if c not in HISTORY],
            "no_zone": [c for c in ALL_FEATURES if c not in ZONE],
            "calendar_only": [c for c in ALL_FEATURES if c not in HISTORY + ZONE]}
