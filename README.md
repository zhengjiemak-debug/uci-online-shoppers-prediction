# Purchase Intention Visual Analytics Simulator

An interactive Streamlit app built on the UCI *Online Shoppers Purchasing Intention* dataset. It puts purchase prediction, model comparison, statistical testing and voucher strategy in one dashboard, written to be readable by business and technical audiences alike.

> Project targets: **F1-Score > 0.65** and **ROC-AUC > 0.85**. Buyers are a small minority (class imbalance), so Accuracy is not used for evaluation.

---

## Features

| Page | Entry point | What it shows |
|---|---|---|
| Dashboard | Home | KPI cards and links to every page |
| Dataset Audit | KPI card “Sessions Analysed” | Deduplication, stratified split, feature matrix, leakage checks (including an inverse-scaling check that the scaling parameters come from the training set only) |
| Conversion Overview | KPI card “Overall Conversion” | Class-imbalance overview; conversion by weekday, holiday proximity, traffic source and region |
| Benchmark Lab | KPI card | Interactive F1 / ROC-AUC targets and their effect on campaign profit and buyer capture |
| 01 · Live Predictor | Sidebar | Predicts purchase probability for one session with the selected model; a balance scale shows Shapley contributions by feature group; gives a three-tier marketing strategy |
| 02 · Model Comparison | Sidebar | Side-by-side test-set metrics, 5-fold cross-validation and confusion matrices; teammate models can be plugged in |
| 03 · Hypothesis Testing | Sidebar | Chi-square test, Cramér’s V (bootstrap interval), Wilson intervals, two-proportion test, odds ratio |
| Voucher Lab | Strategy button in Live Predictor | Threshold derivation and voucher-allocation simulation (break-even uplift, stress test) |

## Project structure

```
<project-root>/
├── app/
│   ├── main.py                  # Entry point: styles, data and model loading, thresholds, sidebar, home
│   ├── predictor.py             # 01 · Live Predictor
│   ├── compare.py               # 02 · Model Comparison
│   ├── hypothesis.py            # 03 · Hypothesis Testing
│   ├── benchmarks.py            # Benchmark Lab
│   ├── voucher_lab.py           # Voucher Lab
│   ├── data_audit.py            # Dataset Audit
│   └── conversion_overview.py   # Conversion Overview
├── data/
│   ├── raw/online_shoppers_intention.csv
│   └── processed/               # X_train.csv  X_test.csv  y_train.csv  y_test.csv
└── models/                      # Trained .pkl files (see below)
```

Pages are registered in `main.py` through `PAGES` (sidebar) and `VIEW_MODULES` (`?view=` links). Each page module exposes only `render(assets)`.

## Quick start

**Environment**: Python 3.10+ recommended. Main dependencies:

```
streamlit  pandas  numpy  scikit-learn  scipy  matplotlib  seaborn  joblib
```

scikit-learn 1.5 or newer is recommended (models may use `TunedThresholdClassifierCV`). Streamlit must support `st.query_params` and `st.container(border=True)`; 1.30 or newer is recommended. Run `pip freeze` in your own environment and save the result as `requirements.txt` to pin reproducible versions.

```bash
pip install streamlit pandas numpy scikit-learn scipy matplotlib seaborn joblib
streamlit run app/main.py        # run from the project root
```

**Data preparation**:

1. Put the raw CSV at `data/raw/online_shoppers_intention.csv`.
2. Put the train/test sets exported by your modelling notebook in `data/processed/`: `X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv`.
3. If any of these files is missing, the app shows a message on the page and stops cleanly instead of crashing.

## Data and preprocessing conventions

Every number on the pages is computed live from the data; there are no hand-typed constants. The app assumes the processed feature matrix follows these conventions (they match the checks on the Dataset Audit page):

- Exact duplicate rows are removed **before** the split, so no identical session appears in both train and test.
- The split is stratified, so the buyer rate is about the same in train and test.
- Skewed continuous features are `log1p`-transformed and robust-scaled (median / IQR); `SpecialDay` and ratio features use min–max scaling. **Scaling parameters come from the training set only.**
- Engineered features: `Total_Pages`, `Total_Duration`, `Product_Duration_Ratio`.
- Categorical features (Month, VisitorType, OS, Browser, Region, TrafficType, etc.) are one-hot encoded.
- The live predictor applies the same scaling parameters to the raw values you enter on the page, so the scaling logic in your training notebook and in `main.py` must stay consistent.

## Model files

| File (in `models/`) | Required | Purpose |
|---|---|---|
| `svm_best_model.pkl` | Optional | Linear SVM (decision function, used for coefficients and comparison) |
| `svm_best_prob_model.pkl` | Optional | Calibrated Linear SVM (outputs probabilities) |
| `ann_model.pkl` | Optional | ANN (MLP). Appears in Live Predictor, Model Comparison and Voucher Lab |
| `knn_model.pkl`, `nb_model.pkl` | Optional | Used in Model Comparison only |

- The Decision Tree and the Dummy baseline are fitted from the training set at startup, so they need no pkl file.
- If an optional model is missing, the app still runs and the matching option simply does not appear. If a plug-in model fails to load, the page shows the reason.
- Models must be trained on the **same columns** as `data/processed/X_train.csv`; models with mismatched columns are skipped.

### Adding a new model (teammate model)

1. Train on `X_train.csv` / `y_train.csv` and export with `joblib.dump(model, "models/your_model.pkl")`.
2. For Model Comparison: add one `display name: path` line to `TEAMMATE_MODEL_REGISTRY` in `compare.py`.
3. To also show it in Live Predictor: add the file name and display name to `ALLOWED_PLUGIN_MODELS` in `predictor.py`. This is a whitelist, which keeps unknown models out of the dropdown.

### Model file verification

Unpickling a file can execute code inside it, so only put files you trust in `models/`. The app uses `safe_joblib_load`, which only loads files inside `models/` and supports a hash manifest: once `models/model_hashes.json` exists, any file listed in it must match its hash to be loaded.

```bash
python -c "import hashlib,json,glob,os;print(json.dumps({os.path.basename(p):hashlib.sha256(open(p,'rb').read()).hexdigest() for p in glob.glob('models/*.pkl')},indent=2))" > models/model_hashes.json
```

Note: when there is no manifest, or a file name is not listed in it, the file is loaded directly without any warning. Regenerate the manifest every time you re-export a model.

## Evaluation and strategy logic

- **Thresholds**: the business thresholds for the Decision Tree, SVM and ANN all come from 5-fold out-of-fold (OOF) probabilities on the training set. All pages share one derivation function, so the numbers agree. If an ANN carries its own `best_threshold_`, that value is used directly.
- **Three-tier strategy**: probabilities are split into *Ready to Buy* (buys anyway, no voucher), *On the Fence* (a voucher may be worth it) and *Just Browsing* (low intent, no voucher). The upper threshold requires the tier’s OOF conversion rate to reach about 75%; when it cannot, a fallback threshold is used and the page says so.
- **Uplift in Voucher Lab is a scenario assumption**, not a causal effect proven by the data. Real impact needs an A/B test.
- **“Possible reasons” in Hypothesis Testing are hypotheses.** The data can show whether a difference exists, not why it exists.

## Caching and troubleshooting

| Symptom | What to do |
|---|---|
| `Missing dataset files` message | Check that the five files under `data/raw` and `data/processed` are named as above |
| ANN / SVM missing from the dropdown | Confirm the pkl is in `models/`, correctly named, and uses the same columns as `X_train.csv`; the page lists why a model was skipped |
| Replaced a model file but numbers did not change | Threshold caches expire with the file’s modified time; the 5-fold CV cache is keyed by path, so restart the app and, if needed, delete `models/oof_policy_cache.joblib` and `models/*.policy.joblib` |
| Text too large / too small / too tight | Edit the `:root` variables in the CSS in `main.py` (`--space-*`, `--lh-*`, `--ctl-h`, `--card-pad-*`, font sizes `--fs-*`) |
| Slow first load | The first run computes the OOF thresholds (including 5-fold retraining of the ANN); later runs read the cache |

## Known limitations

- Charts are rendered with matplotlib as static images, with no hover or zoom.
- Test-set F1 and ROC-AUC are point estimates, without confidence intervals.
- OS, Browser, Region and TrafficType are anonymised codes: you can compare differences but cannot explain them.
- The “zero leakage” check only verifies that the scaler was fitted on the training set; it does not cover every step of hyperparameter tuning and threshold selection.
- There are no automated tests yet.

## Data source

Sakar, C. O., Polat, S. O., Katircioglu, M., Kastro, Y. (2019). *Real-time prediction of online shoppers’ purchasing intention using multilayer perceptron and LSTM recurrent neural networks.* Neural Computing and Applications, 31, 6893–6908. The dataset is hosted by the UCI Machine Learning Repository; please check its license terms before use.

