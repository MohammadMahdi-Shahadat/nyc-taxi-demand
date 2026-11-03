# پیش‌بینی تقاضای ساعتی تاکسی زرد نیویورک به تفکیک ناحیه

پروژه‌ی درس تحلیل داده (پاییز ۱۴۰۵) — مسیر الف: NYC TLC Trip Record Data

- دانشجو: محمدمهدی شهادت — ۴۰۲۱۰۹۷۴۲
- شرح کامل مسئله، زیرمجموعه‌ی داده، سؤال اصلی و طرح ارزیابی: [`PROJECT_CARD.md`](PROJECT_CARD.md)
- نحوه‌ی استفاده از ابزارهای هوش مصنوعی: [`AI_USAGE.md`](AI_USAGE.md)

**سؤال اصلی:** با داشتن تاریخچه‌ی تعداد سفرها تا ساعت `t`، تعداد سفرهای شروع‌شده از هر ناحیه‌ی
TLC در ساعت‌های `t+1` تا `t+24` چقدر است؟ (داده: تاکسی زرد، ژانویه تا مارس ۲۰۱۹، ۲۲٫۵ میلیون سفر)

## وضعیت فازها

| فاز | موضوع | وضعیت | خروجی |
|---|---|---|---|
| ۱ | فهم مسئله، شناخت داده، کیفیت و EDA | تحویل‌شده (tag: `phase-1`) | [`reports/phase1.pdf`](reports/phase1.pdf) |
| ۲ | آماده‌سازی داده، مهندسی ویژگی، کشف الگو | — | |
| ۳ | مدل‌سازی پیش‌بینانه و طراحی آزمایش | — | |
| ۴ | تفسیرپذیری، تحلیل توسعه‌یافته، تصمیم‌گیری | — | |
| ۵ | استحکام، مطالعه‌ی موردی، نسخه‌ی نهایی | — | |

## ساختار مخزن

```
README.md
PROJECT_CARD.md             ثبت مسئله (۱۴ بند دستورالعمل)
AI_USAGE.md                 استفاده از ابزارهای هوش مصنوعی
configs/phase1.yaml         زیرمجموعه‌ی داده، seed، آستانه‌های ممیزی، تقسیم زمانی
data/README.md              منبع داده و نحوه‌ی دریافت (خود داده در مخزن نیست)
data/raw/SHA256SUMS.txt     checksum فایل‌های خام استفاده‌شده
src/
  config.py                 خواندن پیکربندی و مسیرها
  download_data.py          دریافت فایل‌های خام + بررسی checksum
  audit.py                  گذر تکه‌تکه روی ۲۲٫۵ میلیون ردیف: ممیزی کیفیت، جدول‌های تجمیعی، نمونه‌ی ۲٪
  eda.py                    شکل‌ها و جدول‌های تحلیل اکتشافی
  baseline.py               خط مبناها روی تقسیم زمانی
  build_report.py           Markdown فارسی → PDF
figures/phase1/             شکل‌های فاز ۱ (fig00 تا fig19)
reports/phase1/phase1.md    متن گزارش فاز ۱
reports/phase1/tables/      جدول‌های عددی که اعداد گزارش از آن‌ها آمده
reports/phase1.pdf          گزارش فاز ۱
requirements.txt
```

## اجرا (فاز ۱)

```bash
pip install -r requirements.txt
python -m src.download_data          # ~۴۰۰ مگابایت؛ --source tlc برای نسخه‌ی parquet رسمی
python -m src.audit                  # حدود ۴ دقیقه؛ خروجی در data/processed و reports/phase1/tables
python -m src.eda                    # figures/phase1
python -m src.baseline               # reports/phase1/tables/baseline_results.csv
python -m src.build_report phase1    # reports/phase1.pdf  (نیاز به: pip install markdown playwright && playwright install chromium)
```

همه‌ی اسکریپت‌ها از ریشه‌ی مخزن و با `python -m` اجرا می‌شوند. پارامترها فقط از `configs/phase1.yaml`
خوانده می‌شوند؛ seed ثابت است و اعداد گزارش با اجرای مجدد دقیقاً بازتولید می‌شوند.

## نکته درباره‌ی داده

داده‌ی خام (سه فایل ماهانه) طبق دستورالعمل در مخزن نیست. `src/download_data.py` آن را از آرشیو
CSV رسمی TLC (نسخه‌ی پشتیبان DataTalksClub) یا مستقیماً از cloudfront رسمی TLC دریافت و
با `data/raw/SHA256SUMS.txt` مقایسه می‌کند. جزئیات در [`data/README.md`](data/README.md).
