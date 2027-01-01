# Edinburgh Airbnb Linear Regression

Industrial-standard linear regression workflow on Edinburgh Airbnb listings, focused on clean engineering, reproducibility, and OLS diagnostics.

## Project Roadmap

| Phase                           | Scope                                                                                |
| :------------------------------ | :----------------------------------------------------------------------------------- |
| **Part 1: Data Preparation**    | Gate 1 (`L1`), deterministic cleaning, Gate 2 (`L2 + L3`), unit tests                |
| **Part 2: Analysis & Modeling** | EDA, Gate 3 (OLS matrix checks), Baseline vs.Gauss-Markov diagnostics, scaling & PCA |

---

## Part 1: Data Cleaning & Validation

| Step                         | Module                         | Purpose                                                        |
| :--------------------------- | :----------------------------- | :------------------------------------------------------------- |
| **1. Gate 1 (`L1: Schema`)** | `src/airbnb_ols/data_io.py`    | Check raw table structure against `configs/config.yaml`        |
| **2. Cleaning & Parsing**    | `src/airbnb_ols/cleaning.py`   | Parse types, filter invalid targets, handle deterministic NaNs |
| **3. Gate 2 (`L2 + L3`)**    | `src/airbnb_ols/validation.py` | Enforce domain bounds & cross-column logic on cleaned data     |

### 1. Gate 1 — Raw Ingestion (`validate_config_schema`)

> **Design rule:** `configs/config.yaml` is our fixed input contract (`required` vs `optional`). L1 checks **structure only**, never whether cell values are valid.

- **Errors (fail fast):**
  - Duplicate column names in `config.yaml` or the DataFrame
  - Missing `required` columns (e.g., `id`, `price`, core features)
  - Null or duplicate values in primary key (`id`)
  - Non-numeric base dtypes in `numeric_continuous` or `numeric_discrete`
- **Warnings (report drift, don't stop):**
  - Missing `optional` columns (e.g., `description`)
  - Extra unknown columns (e.g., `weather`)
  - Drift in `drop.all_null` or `drop.constant` columns

### 2. Cleaning & Parsing (`clean_listings`)

> **Design rule:** Deterministic, leakage-free cleaning only. Statistical transforms (median imputation, scaling, log transform) happen **after** train/test split.

- **Whitelist columns (`keep_columns`):** keeps `required` + `optional.datetime`, automatically excluding leakage, free text, irrelevant, and unknown columns.
- **Fail-fast parsers:**
  - `parse_price` -> `$` currency strings to `float`
  - `parse_booleans` -> `"t"/"f"` and `source` (`"previous scrape"` vs `NaN`) to `0/1`
  - `parse_semi_structure_text` -> extracts `bathrooms`, `is_shared_bath`, `amenities_count`, `has_license`
  - `parse_datetimes` -> parses present optional date columns to `datetime64`
- **Filter target (`drop_invalid_target_row`):** drops missing or `<= 0` `price` rows (1,097 mostly inactive `previous scrape` listings removed; active sample: `n = 5,245`).
- **Deterministic missingness (`handle_deterministic_missingness`):** adds `has_reviews`, sets `reviews_per_month = 0.0` only when `number_of_reviews == 0`, fills missing `host_location` with `"Unknown"`, and drops raw `bathrooms_text`, `amenities`, and `license`.

### 3. Gate 2 — Post-Cleaning (`validate_cleaned_listings`)

> **Design rule:** Hard contract on cleaned data (`ValueError` aggregates all violations). Statistical outliers (e.g., luxury listings) are handled in Part 2, not blocked here.

- **L2 — Domain & Range (`validate_domain_rules`, driven by `config.yaml` `validation:`):**
  - Leakage and raw semi-structured columns are absent
  - Target `price` has no nulls and is `> 0`
  - All raw boolean & derived binary flags (`is_shared_bath`, `has_license`, `has_reviews`) are in `{0, 1}`
  - Numeric bounds: Edinburgh coordinates, `review_scores_*` in `[1.0, 5.0]`, `availability_*` window caps, and capacity minimums
  - All `numeric_discrete` columns are non-negative integers (allowing `NaN`)
- **L3 — Cross-Column Logic (`validate_cross_column_rules`):**
  - Ordering: `minimum_nights <= maximum_nights`, `availability_30 <= 60 <= 90 <= 365`, `reviews_l30d <= ltm <= total`, `first_review <= last_review`, `checkin < checkout`
  - Consistency: `has_reviews == (number_of_reviews > 0)`
  - Sum cap: room-type host listing counts `<= calculated_host_listings_count`

---

## Part 2: Analysis & Modeling _(Planned)_

- **EDA:** Target distribution (`price` vs `log(price)`), feature relationships, outliers, and correlation / multicollinearity inspection.
- **Gate 3 — Pre-Modeling (`OLS Matrix`):** No target leakage in `X`, no `NaN`/`inf`, pure numeric matrix, no zero-variance or perfectly collinear features.
- **OLS & Gauss-Markov Diagnostics:** Baseline OLS vs. remedies for assumption violations (multicollinearity/VIF, heteroscedasticity, nonlinearity, standardization, and PCA).

---

## Running Tests

```bash
uv run pytest -v
```
