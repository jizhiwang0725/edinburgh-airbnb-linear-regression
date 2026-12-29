# edinburgh-airbnb-linear-regression

This project practices an industrial-standard linear regression workflow on Edinburgh Airbnb listings, focusing on clean engineering and reproducibility.

## Data Validation

Data checks are split across pipeline stages so each stage has one clear job.

### 1. Gate 1 — Raw Ingestion (`L1: Schema`)

- **`configs/config.yaml` is our fixed input contract.** It lists all feature groups in the current snapshot and defines what we expect from incoming raw data.
- **Make changes visible, not brittle.** When a new snapshot arrives, Gate 1 shows what columns were added or removed:
  - Extra columns (e.g., `weather`) may not be useful -> **warn**, don't stop.
  - Missing non-critical columns (e.g., `description`) may not hurt the model -> **warn**, don't stop.
  - Missing critical columns (e.g., target, key features) or wrong base types -> **fail fast**.
- **Structure only, not values.** L1 checks table shape, column names, duplicates, and basic types. It does **not** check whether the values inside a column are valid.

### 2. Cleaning & Parsing

- Converts raw fields into clean types and handles missing or dirty rows.
- Each parser fails fast if a raw format changes unexpectedly (e.g., `"t"/"f"` suddenly becomes `"yes"/"no"`).

### 3. Gate 2 — Post-Cleaning (`L2: Domain` + `L3: Logic`)

- Hard checks on cleaned data before feature engineering:
  - **L2 (Domain & Range):** valid value sets, numeric bounds, and non-negative integer counts (e.g., Edinburgh coordinates, review scores in `1-5`).
  - **L3 (Cross-Column Logic):** rules across columns (e.g., `minimum_nights <= maximum_nights`, `first_review <= last_review`).

### 4. Gate 3 — Pre-Modeling (`OLS Matrix`)

- Hard checks right before fitting OLS:
  - No target leakage columns in `X`.
  - No `NaN` or `inf` values.
  - Pure numeric matrix, with no zero-variance or perfectly collinear features.
