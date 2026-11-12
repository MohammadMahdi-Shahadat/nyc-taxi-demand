"""خواندن فایل پیکربندی فاز (configs/phaseN.yaml) و مسیرهای پروژه."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(name: str = "phase1") -> dict:
    path = ROOT / "configs" / f"{name}.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # پیکربندی فازهای بعد روی پیکربندی فاز قبل سوار می‌شود (کلید inherits)
    if "inherits" in cfg:
        base = load_config(cfg.pop("inherits"))
        base.update({k: v for k, v in cfg.items()})
        cfg = base
        cfg["figures_dir"] = ROOT / "figures" / name
        cfg["tables_dir"] = ROOT / "reports" / name / "tables"
        cfg["phase_processed_dir"] = cfg["dataset"]["processed_dir"] / name
        return cfg
    # تبدیل مسیرهای نسبی به مسیر کامل
    ds = cfg["dataset"]
    ds["raw_dir"] = ROOT / ds["raw_dir"]
    ds["processed_dir"] = ROOT / ds["processed_dir"]
    ds["zone_lookup"] = ROOT / ds["zone_lookup"]
    cfg["figures_dir"] = ROOT / "figures" / name
    cfg["tables_dir"] = ROOT / "reports" / name / "tables"
    return cfg


def raw_files(cfg: dict) -> list[Path]:
    """لیست فایل‌های ماهانه‌ی خام (csv.gz یا parquet، هر کدام که موجود باشد)."""
    ds = cfg["dataset"]
    files = []
    for month in ds["months"]:
        base = ds["raw_dir"] / f"{ds['service']}_tripdata_{month}"
        if base.with_suffix(".csv.gz").exists():
            files.append(base.with_suffix(".csv.gz"))
        elif base.with_suffix(".parquet").exists():
            files.append(base.with_suffix(".parquet"))
        else:
            raise FileNotFoundError(f"فایل {base}.csv.gz یا .parquet پیدا نشد؛ اول src.download_data را اجرا کنید")
    return files
