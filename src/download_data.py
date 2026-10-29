"""دریافت فایل‌های خام زیرمجموعه‌ی انتخابی (configs/phase1.yaml) به data/raw.

استفاده:
    python -m src.download_data                 # نسخه‌ی CSV از آرشیو پشتیبان (پیش‌فرض)
    python -m src.download_data --source tlc    # نسخه‌ی parquet از cloudfront رسمی TLC
    python -m src.download_data --verify        # فقط بررسی checksum فایل‌های موجود

بعد از دانلود، SHA256 هر فایل با data/raw/SHA256SUMS.txt مقایسه می‌شود (اگر وجود داشته باشد)
تا مطمئن شویم دقیقاً همان داده‌ای که در گزارش استفاده شده بازتولید می‌شود.
"""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

from src.config import load_config


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"  موجود است: {dest.name}")
        return
    print(f"  دانلود {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")

    def report(blocks, block_size, total):
        done = blocks * block_size
        if total > 0:
            pct = min(100, done * 100 // total)
            sys.stdout.write(f"\r    {done / 1e6:8.1f} / {total / 1e6:.1f} MB ({pct}%)")
            sys.stdout.flush()

    urllib.request.urlretrieve(url, tmp, reporthook=report)
    print()
    tmp.rename(dest)


def verify(raw_dir: Path) -> bool:
    sums = raw_dir / "SHA256SUMS.txt"
    if not sums.exists():
        print("SHA256SUMS.txt وجود ندارد؛ بررسی checksum انجام نشد.")
        return True
    ok = True
    for line in sums.read_text().splitlines():
        if not line.strip():
            continue
        expected, name = line.split()
        path = raw_dir / name
        if not path.exists():
            print(f"  [!] {name} موجود نیست")
            ok = False
            continue
        actual = sha256(path)
        status = "OK" if actual == expected else "MISMATCH"
        if status != "OK":
            ok = False
        print(f"  [{status}] {name}")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["mirror", "tlc"], default="mirror")
    parser.add_argument("--verify", action="store_true", help="فقط بررسی checksum")
    args = parser.parse_args()

    cfg = load_config("phase1")
    ds, src = cfg["dataset"], cfg["sources"]
    raw_dir: Path = ds["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)

    if not args.verify:
        print("فایل‌های ماهانه:")
        for month in ds["months"]:
            if args.source == "tlc":
                url = src["tlc_parquet"].format(service=ds["service"], month=month)
                dest = raw_dir / f"{ds['service']}_tripdata_{month}.parquet"
            else:
                url = src["mirror_csv"].format(service=ds["service"], month=month)
                dest = raw_dir / f"{ds['service']}_tripdata_{month}.csv.gz"
            download(url, dest)

        print("جدول نواحی:")
        url = src["zone_lookup_tlc"] if args.source == "tlc" else src["zone_lookup_mirror"]
        download(url, ds["zone_lookup"])

    print("بررسی checksum:")
    if not verify(raw_dir):
        sys.exit(1)


if __name__ == "__main__":
    main()
