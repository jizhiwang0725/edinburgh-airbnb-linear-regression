# edinburgh-airbnb-linear-regression

This project practices an industrial-standard linear regression workflow on Edinburgh Airbnb listings, focusing on clean engineering and reproducibility.

## Data Validation

Data checks are split across pipeline stages so each stage has one clear job.

### 1. Gate 1 — Raw Ingestion (`L1: Schema`)

- **`configs/config.yaml` is our fixed input contract.** It groups columns into `required` and `optional` to define what we expect from incoming raw data.
- **Structure only, not values.** L1 checks table structure, column names, primary key, and basic numeric types. It does **not** judge whether cell values are valid.
- **Implemented checks (`src/airbnb_ols/data_io.py` -> `validate_config_schema`):**
  - **Errors (fail fast):**
    - Duplicate column names in `config.yaml` or the DataFrame.
    - Missing `required` columns (e.g., `id`, `price`, core features).
    - Null or duplicate values in the primary key (`id`).
    - Non-numeric base dtypes in `numeric_continuous` or `numeric_discrete`.
  - **Warnings (report drift, don't stop):**
    - Missing `optional` columns (e.g., `description`).
    - Extra columns not listed in `config.yaml` (e.g., `weather`).
    - Drift in dropped columns (`drop.all_null` is no longer 100% null, or `drop.constant` is no longer constant).
  - Returns `{"passed": True, "warnings": [...]}` and emits one grouped warning summary if any drift is found.

### 2. Cleaning & Parsing

- Converts raw fields into clean types and handles deterministic missingness without statistical transforms (no log transform, scaling, or median imputation yet, to avoid data leakage before train/test split).
- Each parser fails fast if a raw format changes unexpectedly (e.g., `"$"` currency changes or `"t"/"f"` becomes `"yes"/"no"`).
- **Implemented pipeline (`src/airbnb_ols/cleaning.py` -> `clean_listings`):**
  - **Keep columns (`keep_columns`):** whitelists `required` and `optional.datetime` columns so dropped, leakage, free-text, and any unknown extra columns are excluded automatically.
  - **Parse fields:**
    - `parse_price`: strips `$` and `,` into `float`.
    - `parse_booleans`: encodes `"t"/"f"` flags and `source` (`"previous scrape"` vs `NaN`) into `0/1`.
    - `parse_semi_structure_text`: extracts `bathrooms`, `is_shared_bath`, `amenities_count`, and `has_license`.
    - `parse_datetimes`: parses present optional datetime columns into `datetime64`.
  - **Drop invalid target rows (`drop_invalid_target_row`):** drops rows with missing or `<= 0` `price` (1,097 rows removed — mostly inactive `previous scrape` listings; active sample: `n = 5,245`).
  - **Deterministic missingness (`handle_deterministic_missingness`):** adds `has_reviews`, fills `reviews_per_month` with `0.0` only when `number_of_reviews == 0`, fills missing `host_location` with `"Unknown"`, and drops raw `bathrooms_text`, `amenities`, and `license`.

### 3. Gate 2 — Post-Cleaning (`L2: Domain` + `L3: Logic`)

- Hard data contract on cleaned data before feature engineering (statistical outliers like luxury listings are left to EDA/OLS diagnostics, not blocked here).
- **Implemented checks (`src/airbnb_ols/validation.py` -> `validate_cleaned_listings`):**
  - **L2 — Domain & Range (`validate_domain_rules`, config-driven via `configs/config.yaml` `validation:`):**
    - Ensures leakage and raw semi-structured columns (`bathrooms_text`, `amenities`, `license`) are removed.
    - Target `price` has no nulls and is strictly `> 0`.
    - Raw boolean and derived binary flags (`is_shared_bath`, `has_license`, `has_reviews`) only contain `0/1` (preserving `NaN`).
    - Numeric bounds: Edinburgh coordinates, `review_scores_*` in `[1.0, 5.0]`, `availability_*` within window caps, and capacity/count minimums.
    - All `numeric_discrete` columns contain non-negative integers (allowing `NaN`).
  - **L3 — Cross-Column Logic (`validate_cross_column_rules`):**
    - Ordering invariants: `minimum_nights <= maximum_nights`, `availability_30 <= 60 <= 90 <= 365`, `reviews_l30d <= ltm <= total`, `first_review <= last_review`, and `price_quote_checkin_date < price_quote_checkout_date`.
    - Consistency: `has_reviews == (number_of_reviews > 0)`.
    - Sum constraint: room-type host listing counts `<= calculated_host_listings_count`.
  - Aggregates all L2 and L3 errors into one `ValueError`, or returns `{"passed": True}`.

### 4. Gate 3 — Pre-Modeling (`OLS Matrix`)

- Hard checks right before fitting OLS:
  - No target leakage columns in `X`.
  - No `NaN` or `inf` values.
  - Pure numeric matrix, with no zero-variance or perfectly collinear features.
