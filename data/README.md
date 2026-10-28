# داده

داده‌های خام و پردازش‌شده داخل مخزن قرار نمی‌گیرند (حجم زیاد). این پوشه فقط ساختار و
دستورالعمل دریافت داده را نگه می‌دارد.

## زیرمجموعه‌ی انتخابی

- سرویس: **Yellow Taxi** (تاکسی زرد)
- بازه: **ژانویه تا مارس ۲۰۱۹** (سه فایل ماهانه)
- جدول کمکی: `taxi_zone_lookup.csv` (۲۶۵ ناحیه‌ی TLC با نام منطقه و borough)

## منبع رسمی

NYC Taxi & Limousine Commission — TLC Trip Record Data  
<https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page>

فایل‌های رسمی امروز با فرمت parquet منتشر می‌شوند:
`https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2019-01.parquet`

در این پروژه، به دلیل محدودیت دسترسی شبکه به cloudfront، از **نسخه‌ی CSV همان فایل‌ها** که
در آرشیو عمومی DataTalksClub (به‌عنوان backup فایل‌های CSV رسمی TLC) نگهداری می‌شود استفاده شد:
`https://github.com/DataTalksClub/nyc-tlc-data/releases/download/yellow/yellow_tripdata_2019-01.csv.gz`

ستون‌های نسخه‌ی CSV با data dictionary رسمی TLC (نسخه‌ی yellow) یکسان است.

## دریافت

```bash
python -m src.download_data            # از آرشیو CSV (پیش‌فرض)
python -m src.download_data --source tlc   # از cloudfront رسمی (parquet)
```

فایل‌ها در `data/raw/` ذخیره می‌شوند. checksum فایل‌های استفاده‌شده در `data/raw/SHA256SUMS.txt`
ثبت شده است تا بازتولید دقیق ممکن باشد.

## ساختار

```
data/
  raw/          فایل‌های دانلودشده (بدون تغییر)
  processed/    خروجی‌های src/audit.py (جدول‌های تجمیعی و نمونه‌ی سطح سفر)
```
