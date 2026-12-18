"""فاز ۳ — آموزش و ارزیابی: rolling-origin، جست‌وجوی hyperparameter، ارزیابی نهایی قفل‌شده، bootstrap.

مراحل (همه از configs/phase3.yaml خوانده می‌شوند):
  1. پنج برش زمانی (rolling-origin). برای هر برش و هر مدل/پیکربندی: برازش روی آموزشِ برش، ارزیابی روی ۷ روز بعد.
     انتخاب پیکربندی هر خانواده با میانگین MAE روی برش‌ها. همه‌ی آزمایش‌ها در hparam_search.csv ثبت می‌شوند.
  2. ارزیابی نهایی: بهترین پیکربندی هر خانواده روی ۸ ژانویه تا ۱۵ مارس آموزش می‌بیند و **یک بار** روی ۱۶ تا ۳۱ مارس
     سنجیده می‌شود. پیش‌بینی‌ها برای تحلیل خطا و فاز ۴ ذخیره می‌شوند.
  3. ablation ویژگی‌ها (فقط برای بهترین مدل)، حساسیت به نسخه‌ی پاک‌سازی (حداقلی/سخت‌گیرانه)،
     و bootstrap بلوکی روزانه برای فاصله‌ی اطمینان معیارها و تفاوت مدل‌ها.

اجرا:  python -m src.train_eval                 (حدود ۲۰ تا ۲۵ دقیقه روی ۲ هسته)
       python -m src.train_eval --reuse-search  (فقط ارزیابی نهایی، با نتایج جست‌وجوی ذخیره‌شده)
"""

import itertools
import json
import time
import warnings

import numpy as np
import pandas as pd

from src.config import load_config
from src.dataset import final_split, rolling_folds
from src.features import load_grid
from src.models import feature_subsets, make_model, metrics, rule_baselines

warnings.filterwarnings("ignore")
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def eval_predictions(ev: pd.DataFrame, pred: np.ndarray) -> dict:
    """معیارهای کلی + MAE و wMAPE به تفکیک خوشه‌ی ناحیه."""
    out = metrics(ev["y"], pred)
    for c in sorted(ev["zone_cluster"].unique()):
        m = (ev["zone_cluster"] == c).to_numpy()
        mc = metrics(ev["y"][m], pred[m])
        out[f"MAE_cluster{c}"] = mc["MAE"]
        out[f"wMAPE_cluster{c}"] = mc["wMAPE_pct"]
    return out


def candidate_configs(cfg: dict) -> dict:
    """فهرست پیکربندی‌های هر خانواده (فضای جست‌وجو از پیکربندی)."""
    mc = cfg["models"]
    cands = {
        "ridge": [{"alpha": a} for a in mc["ridge"]["alphas"]],
        "ridge_log": [{"alpha": a} for a in mc["ridge_log"]["alphas"]],
        "poisson_glm": [{"alpha": a} for a in mc["poisson_glm"]["alphas"]],
        "random_forest": [dict(mc["random_forest"])],
    }
    space = mc["hgb_poisson"]["search_space"]
    grid = [dict(zip(space, v)) for v in itertools.product(*space.values())]
    rng = np.random.default_rng(cfg["processing"]["seed"])
    idx = rng.choice(len(grid), size=min(mc["hgb_poisson"]["n_trials"], len(grid)), replace=False)
    cands["hgb_poisson"] = [grid[i] for i in sorted(idx)]
    return cands


def rolling_search(folds, cfg, tables):
    rows = []
    cands = candidate_configs(cfg)
    for fd in folds:
        tr, ev = fd["train"], fd["eval"]
        y_tr = tr["y"].to_numpy()
        for name, pred in rule_baselines(ev).items():
            rows.append({"fold": fd["fold"], "cutoff": fd["cutoff"], "family": name, "config": "{}", "fit_seconds": 0,
                         **eval_predictions(ev, np.nan_to_num(pred))})
        for family, configs in cands.items():
            for params in configs:
                t0 = time.time()
                model = make_model(family, params).fit(tr, y_tr)
                pred = model.predict(ev)
                rows.append({"fold": fd["fold"], "cutoff": fd["cutoff"], "family": family, "config": json.dumps(params),
                             "fit_seconds": round(time.time() - t0, 1), **eval_predictions(ev, pred)})
                log(f"fold {fd['fold']} {family:>14} {json.dumps(params):<110} MAE={rows[-1]['MAE']:.3f} wMAPE={rows[-1]['wMAPE_pct']:.2f}%")
        pd.DataFrame(rows).round(4).to_csv(tables / "hparam_search.csv", index=False)
    res = pd.DataFrame(rows)
    res.round(4).to_csv(tables / "hparam_search.csv", index=False)
    return res


def select_best(res: pd.DataFrame, cfg: dict, tables) -> dict:
    """میانگین معیارها روی برش‌ها؛ بهترین پیکربندی هر خانواده با معیار انتخاب."""
    metric = cfg["selection_metric"]
    agg = res.groupby(["family", "config"]).agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"), wMAPE_mean=("wMAPE_pct", "mean"),
        RMSE_mean=("RMSE", "mean"), R2_mean=("R2", "mean"), deviance_mean=("poisson_deviance", "mean"),
        n_folds=("fold", "size"), fit_seconds_mean=("fit_seconds", "mean")).reset_index()
    agg = agg.sort_values(["family", f"{metric}_mean"])
    agg.round(4).to_csv(tables / "hparam_search_summary.csv", index=False)
    best = {}
    model_families = set(candidate_configs(cfg))        # خط‌مبناهای قاعده‌ای پیکربندی ندارند
    for fam, g in agg.groupby("family"):
        if fam not in model_families:
            continue
        row = g.sort_values(f"{metric}_mean").iloc[0]
        best[fam] = json.loads(row["config"])
    with open(tables / "best_configs.json", "w") as f:
        json.dump(best, f, indent=1)
    # نتایج هر برش برای بهترین پیکربندی هر خانواده (برای نمودار پراکندگی برش‌ها)
    keep = res[[json.dumps(best.get(f, {})) == c or f in ("seasonal_naive", "persistence_24", "zone_how_mean")
                for f, c in zip(res["family"], res["config"])]]
    keep.round(4).to_csv(tables / "rolling_cv_best.csv", index=False)
    return best


def day_block_bootstrap(test: pd.DataFrame, preds: dict, cfg: dict, tables):
    """فاصله‌ی اطمینان معیارها و تفاوت مدل‌ها با نمونه‌گیری مجدد روزها (بلوک روزانه)."""
    rng = np.random.default_rng(cfg["processing"]["seed"])
    days = test["pickup_hour"].dt.normalize().to_numpy()
    uniq = np.unique(days)
    day_idx = {d: np.where(days == d)[0] for d in uniq}
    names = list(preds)
    y = test["y"].to_numpy()
    maes = {n: [] for n in names}
    wm = {n: [] for n in names}
    for _ in range(cfg["bootstrap"]["n_reps"]):
        sample_days = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([day_idx[d] for d in sample_days])
        yy = y[idx]
        for n in names:
            e = np.abs(preds[n][idx] - yy)
            maes[n].append(e.mean())
            wm[n].append(100 * e.sum() / yy.sum())
    rows = []
    best = min(names, key=lambda n: np.mean(maes[n]))
    for n in names:
        d = np.array(maes[n]) - np.array(maes[best])
        rows.append({"model": n, "MAE_mean": np.mean(maes[n]), "MAE_ci_low": np.percentile(maes[n], 2.5),
                     "MAE_ci_high": np.percentile(maes[n], 97.5), "wMAPE_mean": np.mean(wm[n]),
                     "wMAPE_ci_low": np.percentile(wm[n], 2.5), "wMAPE_ci_high": np.percentile(wm[n], 97.5),
                     "diff_vs_best": d.mean(), "diff_ci_low": np.percentile(d, 2.5), "diff_ci_high": np.percentile(d, 97.5),
                     "best_model": best})
    out = pd.DataFrame(rows).sort_values("MAE_mean")
    out.round(4).to_csv(tables / "test_bootstrap.csv", index=False)
    return out


def subgroup_metrics(test: pd.DataFrame, preds: dict, cfg: dict, tables):
    """عملکرد به تفکیک خوشه، borough، نوع روز، بازه‌ی ساعت، هفته‌ی آزمون و ۲۰ ناحیه‌ی پرتقاضا."""
    zones = pd.read_csv(cfg["dataset"]["zone_lookup"]).set_index("LocationID")
    t = test.copy()
    t["borough"] = t["PULocationID"].map(zones["Borough"])
    t["zone_name"] = t["PULocationID"].map(zones["Zone"])
    t["day_type"] = np.select([t["is_holiday"] == 1, t["is_weekend"] == 1], ["holiday", "weekend"], "weekday")
    t["hour_band"] = pd.cut(t["hour"], [-1, 5, 9, 15, 19, 23], labels=["0-5", "6-9", "10-15", "16-19", "20-23"])
    t["week"] = np.where(t["pickup_hour"] < pd.Timestamp("2019-03-24"), "Mar 16-23", "Mar 24-31")
    rows = []
    for group in ["zone_cluster", "borough", "day_type", "hour_band", "week"]:
        for val, g in t.groupby(group, observed=True):
            for n, p in preds.items():
                m = metrics(g["y"], p[g.index])
                rows.append({"group": group, "value": str(val), "n": len(g), "model": n, "MAE": m["MAE"],
                             "wMAPE_pct": m["wMAPE_pct"], "bias": m["bias"]})
    pd.DataFrame(rows).round(4).to_csv(tables / "test_subgroups.csv", index=False)
    top = t.groupby("PULocationID")["y"].sum().sort_values(ascending=False).index[:20]
    rows = []
    for z in top:
        g = t[t["PULocationID"] == z]
        row = {"PULocationID": z, "zone": zones.loc[z, "Zone"], "mean_y": g["y"].mean()}
        for n, p in preds.items():
            m = metrics(g["y"], p[g.index])
            row[f"MAE_{n}"] = m["MAE"]
            row[f"wMAPE_{n}"] = m["wMAPE_pct"]
        rows.append(row)
    pd.DataFrame(rows).round(3).to_csv(tables / "test_top20_zones.csv", index=False)


def main():
    cfg = load_config("phase3")
    out, tables = cfg["phase_processed_dir"], cfg["tables_dir"]
    out.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    grid = load_grid(cfg)

    # ---------- ۱. rolling-origin + جست‌وجو ----------
    # با --reuse-search، نتایج جست‌وجوی قبلی (hparam_search.csv) خوانده می‌شود و فقط ارزیابی نهایی تکرار می‌شود
    import sys
    if "--reuse-search" in sys.argv and (tables / "hparam_search.csv").exists():
        log("استفاده از نتایج جست‌وجوی ذخیره‌شده")
        res = pd.read_csv(tables / "hparam_search.csv")
    else:
        log("ساخت برش‌ها")
        folds = list(rolling_folds(grid, cfg))
        pd.DataFrame([{k: v for k, v in fd.items() if k not in ("train", "eval")} | {"n_train": len(fd["train"]), "n_eval": len(fd["eval"])}
                      for fd in folds]).to_csv(tables / "folds.csv", index=False)
        res = rolling_search(folds, cfg, tables)
        del folds
    best = select_best(res, cfg, tables)
    log(f"بهترین پیکربندی‌ها: {best}")

    # ---------- ۲. ارزیابی نهایی (test قفل‌شده تا این‌جا) ----------
    log("تقسیم نهایی")
    tr, te = final_split(grid, cfg)
    y_tr = tr["y"].to_numpy()
    preds = {n: np.nan_to_num(p) for n, p in rule_baselines(te).items()}
    fitted = {}
    for family, params in best.items():
        t0 = time.time()
        fitted[family] = make_model(family, params).fit(tr, y_tr)
        preds[family] = fitted[family].predict(te)
        log(f"final {family:>14} MAE={metrics(te['y'], preds[family])['MAE']:.3f} ({time.time() - t0:.0f}s)")
    rows = [{"model": n, **eval_predictions(te, p)} for n, p in preds.items()]
    pd.DataFrame(rows).round(4).to_csv(tables / "test_results.csv", index=False)

    pred_df = te[["pickup_hour", "PULocationID", "y", "zone_cluster", "hour", "dow", "is_weekend", "is_holiday"]].copy()
    for n, p in preds.items():
        pred_df[f"pred_{n}"] = np.round(p, 3)
    pred_df.to_csv(out / "predictions_test.csv.gz", index=False)
    subgroup_metrics(te, preds, cfg, tables)
    day_block_bootstrap(te, preds, cfg, tables)

    # ---------- ۳. ablation و حساسیت ----------
    best_family = min([f for f in best], key=lambda f: metrics(te["y"], preds[f])["MAE"])
    log(f"بهترین خانواده روی آزمون: {best_family}")
    rows = []
    for subset_name, cols in feature_subsets().items():
        t0 = time.time()
        m = make_model("hgb_poisson", best["hgb_poisson"], feature_subset=cols).fit(tr, y_tr)
        p = m.predict(te)
        rows.append({"feature_subset": subset_name, "n_features": len(cols), **metrics(te["y"], p), "fit_seconds": round(time.time() - t0)})
        log(f"ablation {subset_name:>14} MAE={rows[-1]['MAE']:.3f}")
    pd.DataFrame(rows).round(4).to_csv(tables / "ablation_hgb.csv", index=False)

    grid_strict = load_grid(cfg, variant="strict")
    tr_s, te_s = final_split(grid_strict, cfg)
    m = make_model("hgb_poisson", best["hgb_poisson"]).fit(tr_s, tr_s["y"].to_numpy())
    p_s = m.predict(te_s)
    sens = pd.DataFrame([{"cleaning": "minimal", **metrics(te["y"], preds["hgb_poisson"])},
                         {"cleaning": "strict", **metrics(te_s["y"], p_s)}])
    sens.round(4).to_csv(tables / "cleaning_sensitivity.csv", index=False)
    log("حساسیت به پاک‌سازی:\n" + sens.round(3).to_string(index=False))

    # اهمیت ویژگی‌ها (permutation) برای بهترین GBM — روی آزمون، فقط برای گزارش
    from sklearn.inspection import permutation_importance
    hgb = fitted["hgb_poisson"]
    pi = permutation_importance(hgb.model, te[hgb.cols], te["y"], scoring="neg_mean_absolute_error",
                                n_repeats=5, random_state=0, n_jobs=2)
    imp = pd.DataFrame({"feature": hgb.cols, "importance_MAE_increase": pi.importances_mean,
                        "std": pi.importances_std}).sort_values("importance_MAE_increase", ascending=False)
    imp.round(4).to_csv(tables / "permutation_importance_hgb.csv", index=False)
    log("تمام شد")


if __name__ == "__main__":
    main()
