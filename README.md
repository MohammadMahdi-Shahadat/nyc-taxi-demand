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
| ۲ | آماده‌سازی داده، مهندسی ویژگی، کشف الگو | تحویل‌شده (tag: `phase-2`) | [`reports/phase2.pdf`](reports/phase2.pdf) |
| ۳ | مدل‌سازی پیش‌بینانه و طراحی آزمایش | تحویل‌شده (tag: `phase-3`) | [`reports/phase3.pdf`](reports/phase3.pdf) |
| ۴ | تفسیرپذیری، تحلیل توسعه‌یافته، تصمیم‌گیری | — | |
| ۵ | استحکام، مطالعه‌ی موردی، نسخه‌ی نهایی | — | |

## ساختار مخزن

```
README.md
PROJECT_CARD.md             ثبت مسئله (۱۴ بند دستورالعمل)
AI_USAGE.md                 استفاده از ابزارهای هوش مصنوعی
configs/phase1.yaml         زیرمجموعه‌ی داده، seed، آستانه‌های ممیزی، تقسیم زمانی
configs/phase2.yaml         قواعد پاک‌سازی، ویژگی‌ها، خوشه‌بندی، ناهنجاری (ارث‌بری از phase1)
configs/phase3.yaml         برش‌های rolling-origin، تقسیم نهایی، فضای جست‌وجوی hyperparameter، bootstrap
data/README.md              منبع داده و نحوه‌ی دریافت (خود داده در مخزن نیست)
data/raw/SHA256SUMS.txt     checksum فایل‌های خام استفاده‌شده
src/
  config.py                 خواندن پیکربندی و مسیرها
  download_data.py          دریافت فایل‌های خام + بررسی checksum
  audit.py                  گذر تکه‌تکه روی ۲۲٫۵ میلیون ردیف: ممیزی کیفیت، جدول‌های تجمیعی، نمونه‌ی ۲٪
  eda.py                    شکل‌ها و جدول‌های تحلیل اکتشافی
  baseline.py               خط مبناها روی تقسیم زمانی
  preprocess.py             (فاز ۲) زنجیره‌ی پاک‌سازی: دو نسخه‌ی حداقلی/سخت‌گیرانه، آماره‌های ناحیه‌ای از آموزش
  cluster_zones.py          (فاز ۲) PCA و k-means روی پروفایل ۱۶۸ساعته‌ی نواحی، انتخاب k، پایداری
  features.py               (فاز ۲) جدول متراکم، تقسیم زمانی، ۳۲ ویژگی ضدنشت، پارامترهای مقیاس‌بندی
  compare_encodings.py      (فاز ۲) مقایسه‌ی نمایش عددی / سینوس‌کسینوس / one-hot زمان
  anomaly_candidates.py     (فاز ۲) خوشه‌بندی روزها و نامزدهای ناهنجاری
  dataset.py                (فاز ۳) ساخت آموزش/ارزیابی هر برش زمانی؛ آماره‌ها و خوشه‌ها فقط از آموزشِ همان برش
  models.py                 (فاز ۳) خانواده‌های مدل با Pipeline (imputation/scaling داخل fit)، معیارها
  train_eval.py             (فاز ۳) جست‌وجوی hyperparameter روی ۵ برش، ارزیابی نهایی روی test، ablation، bootstrap
  error_analysis.py         (فاز ۳) شکل‌ها و جدول‌های benchmark و تحلیل خطا
  build_report.py           Markdown فارسی → PDF
figures/phase{1,2,3}/       شکل‌های هر فاز
reports/phase{1,2,3}/       متن Markdown گزارش و جدول‌های عددی هر فاز (tables/)
reports/phase{1,2,3}.pdf    گزارش هر فاز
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

## اجرا (فاز ۲)

```bash
python -m src.preprocess             # ~۲ دقیقه؛ data/processed/phase2/
python -m src.cluster_zones          # PCA + k-means + پایداری؛ figures/phase2
python -m src.features               # features_{train,val,test}.csv.gz + feature_list.csv
python -m src.compare_encodings      # ~۳ دقیقه؛ encoding_comparison.csv
python -m src.anomaly_candidates     # خوشه‌بندی روزها، نامزدهای ناهنجاری
python -m src.build_report phase2    # reports/phase2.pdf
```

`src.preprocess` به خروجی `src.audit` فاز ۱ (نمونه‌ی ۲٪) هم نیاز دارد؛ ترتیب کامل: فاز ۱ سپس فاز ۲.

## اجرا (فاز ۳)

```bash
python -m src.train_eval             # ~۳۵ دقیقه روی ۲ هسته؛ reports/phase3/tables/ و data/processed/phase3/predictions_test.csv.gz
python -m src.error_analysis         # figures/phase3 و جدول‌های تحلیل خطا
python -m src.build_report phase3    # reports/phase3.pdf
```

بهترین hyperparameterها در `reports/phase3/tables/best_configs.json` و همه‌ی آزمایش‌ها در `hparam_search.csv` ثبت می‌شوند.

همه‌ی اسکریپت‌ها از ریشه‌ی مخزن و با `python -m` اجرا می‌شوند. پارامترها فقط از `configs/phase1.yaml`
خوانده می‌شوند؛ seed ثابت است و اعداد گزارش با اجرای مجدد دقیقاً بازتولید می‌شوند.

## نکته درباره‌ی داده

داده‌ی خام (سه فایل ماهانه) طبق دستورالعمل در مخزن نیست. `src/download_data.py` آن را از آرشیو
CSV رسمی TLC (نسخه‌ی پشتیبان DataTalksClub) یا مستقیماً از cloudfront رسمی TLC دریافت و
با `data/raw/SHA256SUMS.txt` مقایسه می‌کند. جزئیات در [`data/README.md`](data/README.md).
