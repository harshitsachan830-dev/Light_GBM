# LightGBM Viz

A local dashboard for exploring tabular data, preparing CSV files, and training real LightGBM classification or regression models. Its visual direction follows the supplied dark analytics-dashboard reference and updates data views from the active dataset.

## Features

- Import a header-based `.csv` file and inspect row count, inferred column type, unique values, and missing cells.
- Fill missing values with mean, median, or mode. Numeric columns use the selected numeric strategy; categorical columns use mode. Download the cleaned dataset as a new CSV.
- Explore numeric feature distributions, feature-space scatter plots, target balance, and individual rows with actual/predicted targets and classification confidence after training.
- Train a local LightGBM model and view held-out accuracy/log loss or R²/RMSE, training curves, runtime, tree count, and gain-based feature importance.
- Inspect the first trained tree, global and per-row TreeSHAP contributions, and a 3D response surface when two numeric features are available.
- Compare or tune four LightGBM parameter presets using the same reproducible data split.
- Use the built-in Iris-shaped sample data to explore the interface before loading a file.

## Run locally

Use Python 3.10 or newer and Node.js 20.19+ or 22.12+.

1. Install frontend packages:

   ```sh
   npm install
   ```

2. Create and activate a Python virtual environment, then install the model API dependencies:

   ```sh
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

3. Start the API in one terminal:

   ```sh
   uvicorn api.main:app --reload --port 8000
   ```

4. Start the dashboard in another terminal:

   ```sh
   npm run dev
   ```

5. Open the local URL printed by Vite (normally `http://localhost:5173`). The Vite development server proxies `/api` calls to the Python API on port 8000.

The dashboard and CSV parsing run in the browser. Locally, training data is sent to the API at `127.0.0.1:8000`; in the Render deployment it is sent to the same-origin API hosted with the dashboard. If the API is not running, the bundled sample and CSV exploration still work, while model training is unavailable.

The built-in **Customer Churn (Medium)** dataset is stored at `public/customer_churn_medium.csv` and contains 1,000 rows, eight numeric features, a binary `churn` target, and missing feature values. The browser loads this CSV as a fallback when the API is offline; model training, comparison, and tuning still need the API.

## Deploy to Render

This repository is connected to two existing Render services: the `lightgbm-api` Python Web Service and the `lightgbm-viz` Static Site. The dashboard reads `VITE_API_BASE` at build time, so the frontend can call the API across the two services. The API already allows the dashboard origin in CORS.

For the `lightgbm-viz` Static Site, set the build command to `npm ci && VITE_API_BASE=https://lightgbm-api-z3g3.onrender.com npm run build` and the publish directory to `dist`. Keep the API service build command as `pip install -r requirements.txt` and start command as `uvicorn api.main:app --host 0.0.0.0 --port $PORT`. Deploy both services from the `main` branch.

## CSV notes

- The first row must contain column headers. Blank cells and common null markers (`null`, `NA`, `N/A`, `NaN`) are treated as missing.
- Select the target column in Data Explorer. Only numeric, non-target columns are passed as model features. Convert categorical predictors to numeric columns in the CSV before training.
- Classification expects a target with at least two classes. Regression expects numeric target values. At least four complete rows are needed.
- The current API trains with a reproducible 80/20 split and 100 estimators. Training is intended for local exploration, not production model serving.
- TreeSHAP summaries are computed on at most 1,000 complete rows to keep local responses compact. Binary classifiers explain the positive-class score; multiclass explanations use each row's predicted class. The decision surface covers the central 90% of the selected feature ranges.

## Checks

```sh
npm run lint
npm run build
python -m py_compile api/main.py
```
