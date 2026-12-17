# Will the City Close It Within a Day?

**Predicting, at the moment of filing, whether a NYC 311 service request will be closed within 24 hours.**

Data Bootcamp final project, Fall 2026 · Zorigtbaatar Khasbaatar

The full write-up is in [`notebooks/03_final_report.ipynb`](notebooks/03_final_report.ipynb).

## Summary

- **Data:** every NYC 311 request filed in 2025 (3,655,760), from NYC Open Data. NYPD requests are left out, because the police close 99.0% of them within a day. That leaves 1,937,318 requests to other agencies, and 27.9% of them were closed within 24 hours.
- **Inputs:** only what is known at filing: agency, complaint type and descriptor, location type, borough, community board, filing channel, hour, weekday, holidays, and the workload in the previous 7 days.
- **Time-based test:** trained on January to August, tuned on September and October, tested once on November and December (a harder period: 23.7% quick closures, against 29.1% in training).
- **Result:** a lookup table of complaint type and descriptor, fitted on the whole training period, already reaches ROC AUC 0.818. The final model, **XGBoost**, reaches 0.838, and ranks requests better than the lookup inside each of the ten most common complaint types and each of the six largest agencies. Its average prediction is right (23.9% against 23.7% actual), but it is too optimistic for predicted chances between about 0.4 and 0.8.
- **Decision rule:** the cut-off was chosen on validation as the lowest one right at least 85% of the time there (0.7). On the test period, promising "likely closed within a day" above 0.7 reaches 8.8% of residents and is right 85.2% of the time.

| Model (test period, 354,498 requests) | Accuracy | Log loss | ROC AUC | Lift at 20% |
|---|---|---|---|---|
| Baseline | 0.763 | 0.555 | 0.500 | 1.00 |
| Complaint lookup | 0.816 | 0.404 | 0.818 | 2.54 |
| Logistic regression | 0.825 | 0.395 | 0.830 | 2.62 |
| Decision tree | 0.815 | 0.420 | 0.806 | 2.49 |
| Random forest | 0.828 | 0.395 | 0.831 | 2.66 |
| **XGBoost (final)** | 0.828 | 0.388 | 0.838 | 2.68 |

![Gain and lift](figures/gain_and_lift.png)

![Which inputs matter](figures/permutation_importance.png)

## Repository

```text
data/raw/                         311 requests filed in 2025, one compressed file per month
src/get_data.py                   downloads data/raw/ from NYC Open Data
src/features.py                   cleaning, target and features (shared by all notebooks)
src/modeling.py                   preprocessing, model pipelines and the lookup table
src/evaluate.py                   scoring, gain and lift helpers
notebooks/01_eda.ipynb            exploratory data analysis, including the leakage checks
notebooks/02_modeling.ipynb       tuning, comparison, interpretation, robustness checks
notebooks/03_final_report.ipynb   full write-up
figures/                          charts saved by the notebooks
models/                           final model, its settings, and result tables
```

## Data

NYC Open Data, "311 Service Requests from 2020 to Present" ([erm2-nwe9](https://data.cityofnewyork.us/d/erm2-nwe9)), downloaded on December 15, 2026: all requests filed in 2025, 16 columns.

## How to run

Tested with Python 3.13 and the package versions in `requirements.txt`.

```bash
pip install -r requirements.txt
python src/get_data.py          # only if data/raw/ is empty; takes 10-30 minutes
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_modeling.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_final_report.ipynb
```

The modeling notebook takes about 15 to 25 minutes, most of it tuning the random forest. The modeling notebook needs up to about 3 GB of memory.
