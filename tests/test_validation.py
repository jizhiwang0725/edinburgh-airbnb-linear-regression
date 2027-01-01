import numpy as np
import pandas as pd
import pytest

from airbnb_ols.validation import (
    validate_cleaned_listings,
    validate_cross_column_rules,
    validate_domain_rules,
)


@pytest.fixture
def sample_val_cfg() -> dict:
    """Minimal config mirroring configs/config.yaml for Gate 2 unit tests."""
    return {
        "columns": {
            "required": {
                "target": "price",
                "numeric_continuous": {
                    "geo": ["latitude", "longitude"],
                    "review_scores": ["review_scores_rating"],
                },
                "numeric_discrete": {
                    "capacity": ["accommodates", "bedrooms"],
                },
                "boolean": ["host_is_superhost"],
                "semi_structured_text": ["bathrooms_text", "amenities", "license"],
            },
            "optional": {
                "leakage": ["price_quote_raw"],
            },
        },
        "validation": {
            "derived_binary_cols": ["is_shared_bath", "has_license", "has_reviews"],
            "bounds": {
                "latitude": [55.80, 56.05],
                "longitude": [-3.55, -3.00],
                "review_scores": [1.0, 5.0],
                "availability_30": [0, 30],
                "accommodates": [1, None],
                "bedrooms": [0, None],
            },
        },
    }


@pytest.fixture
def sample_clean_df() -> pd.DataFrame:
    """Minimal valid cleaned DataFrame passing both L2 and L3 checks."""
    return pd.DataFrame(
        {
            "price": [120.0, 250.0],
            "latitude": [55.95, 55.96],
            "longitude": [-3.19, -3.20],
            "review_scores_rating": [4.8, np.nan],
            "accommodates": [2, 4],
            "bedrooms": [1.0, np.nan],
            "host_is_superhost": [1, 0],
            "is_shared_bath": [0.0, np.nan],
            "has_license": [1, 0],
            "has_reviews": [1, 0],
            "number_of_reviews": [10, 0],
            "number_of_reviews_ltm": [5, 0],
            "number_of_reviews_l30d": [1, 0],
            "minimum_nights": [2.0, 1.0],
            "maximum_nights": [30.0, 365.0],
            "availability_30": [5, 10],
            "availability_60": [15, 20],
            "availability_90": [30, 40],
            "availability_365": [100, 200],
            "first_review": pd.to_datetime(["2023-01-01", None]),
            "last_review": pd.to_datetime(["2026-09-01", None]),
            "price_quote_checkin_date": pd.to_datetime(["2026-10-01", "2026-11-01"]),
            "price_quote_checkout_date": pd.to_datetime(["2026-10-03", "2026-11-05"]),
            "calculated_host_listings_count": [3, 1],
            "calculated_host_listings_count_entire_homes": [2, 1],
            "calculated_host_listings_count_private_rooms": [1, 0],
            "calculated_host_listings_count_shared_rooms": [0, 0],
        }
    )


# --- L2: Domain & Range tests ---
def test_domain_rules_pass_on_valid_data(sample_clean_df, sample_val_cfg):
    assert validate_domain_rules(sample_clean_df, sample_val_cfg) == []


def test_domain_rules_catch_forbidden_columns(sample_clean_df, sample_val_cfg):
    df = sample_clean_df.assign(price_quote_raw="$120", license="EH-1")
    errors = validate_domain_rules(df, sample_val_cfg)

    assert len(errors) == 1
    assert "Forbidden columns still present (2)" in errors[0]


def test_domain_rules_catch_invalid_target(sample_clean_df, sample_val_cfg):
    sample_clean_df["price"] = [0.0, np.nan]
    errors = validate_domain_rules(sample_clean_df, sample_val_cfg)

    assert any("Target 'price' has 2 null or non-positive" in e for e in errors)


def test_domain_rules_catch_non_binary_values(sample_clean_df, sample_val_cfg):
    sample_clean_df["is_shared_bath"] = [0.0, 2.0]
    errors = validate_domain_rules(sample_clean_df, sample_val_cfg)

    assert any("Binary column 'is_shared_bath'" in e for e in errors)


def test_domain_rules_catch_out_of_bounds(sample_clean_df, sample_val_cfg):
    sample_clean_df["latitude"] = [51.50, 55.96]  # London latitude, outside Edinburgh
    sample_clean_df["review_scores_rating"] = [5.5, np.nan]
    sample_clean_df["availability_30"] = [31, 10]
    errors = validate_domain_rules(sample_clean_df, sample_val_cfg)

    assert any("Column 'latitude'" in e for e in errors)
    assert any("Column 'review_scores_rating'" in e for e in errors)
    assert any("Column 'availability_30'" in e for e in errors)


def test_domain_rules_catch_non_integer_or_negative_discrete(sample_clean_df, sample_val_cfg):
    sample_clean_df["bedrooms"] = [1.5, -1.0]
    errors = validate_domain_rules(sample_clean_df, sample_val_cfg)

    assert any("Discrete column 'bedrooms' has 2 negative or non-integer" in e for e in errors)


# --- L3: Cross-column logic tests ---
def test_cross_column_rules_pass_on_valid_data(sample_clean_df):
    assert validate_cross_column_rules(sample_clean_df) == []


def test_cross_column_rules_catch_ordering_violations(sample_clean_df):
    sample_clean_df["minimum_nights"] = [40.0, 1.0]
    sample_clean_df["availability_30"] = [25, 10]  # exceeds availability_60 (15)
    errors = validate_cross_column_rules(sample_clean_df)

    assert any("minimum_nights <= maximum_nights" in e for e in errors)
    assert any("availability_30 <= availability_60" in e for e in errors)


def test_cross_column_rules_catch_date_violations(sample_clean_df):
    sample_clean_df["first_review"] = pd.to_datetime(["2026-09-10", None])
    sample_clean_df["price_quote_checkout_date"] = pd.to_datetime(["2026-10-01", "2026-11-05"])
    errors = validate_cross_column_rules(sample_clean_df)

    assert any("first_review <= last_review" in e for e in errors)
    assert any("price_quote_checkin_date < price_quote_checkout_date" in e for e in errors)


def test_cross_column_rules_catch_has_reviews_mismatch(sample_clean_df):
    sample_clean_df["has_reviews"] = [0, 0]  # row 0 has 10 reviews
    errors = validate_cross_column_rules(sample_clean_df)

    assert any("has_reviews == (number_of_reviews > 0)" in e for e in errors)


def test_cross_column_rules_catch_host_listing_sum_violation(sample_clean_df):
    sample_clean_df["calculated_host_listings_count_entire_homes"] = [5, 1]
    errors = validate_cross_column_rules(sample_clean_df)

    assert any("Sum of room-type host listings exceeds" in e for e in errors)


# --- Gate 2 entrypoint tests ---
def test_validate_cleaned_listings_passes(sample_clean_df, sample_val_cfg):
    assert validate_cleaned_listings(sample_clean_df, sample_val_cfg) == {"passed": True}


def test_validate_cleaned_listings_aggregates_l2_and_l3_errors(sample_clean_df, sample_val_cfg):
    sample_clean_df["price"] = [-10.0, 200.0]  # L2 error
    sample_clean_df["minimum_nights"] = [50.0, 1.0]  # L3 error

    with pytest.raises(ValueError, match="Gate 2 validation failed with 2 error\\(s\\)"):
        validate_cleaned_listings(sample_clean_df, sample_val_cfg)
