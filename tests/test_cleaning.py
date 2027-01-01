import numpy as np
import pandas as pd
import pytest

from airbnb_ols.cleaning import (
    drop_invalid_target_row,
    handle_deterministic_missingness,
    keep_columns,
    parse_booleans,
    parse_datetimes,
    parse_price,
    parse_semi_structure_text,
)


# 1. keep_columns (whitelist)
def test_keep_columns_whitelists_required_and_datetime_and_excludes_unknown():
    cfg = {
        "columns": {
            "required": {
                "id": "id",
                "target": "price",
            },
            "optional": {
                "datetime": ["first_review", "not_in_df"],
                "drop": {"all_null": ["empty_col"]},
                "leakage": ["price_quote_raw"],
                "free_text": ["description"],
            },
        }
    }
    df = pd.DataFrame(
        {
            "id": [1],
            "price": ["$100.00"],
            "first_review": ["2025-01-01"],
            "empty_col": [None],
            "price_quote_raw": ["$100"],
            "description": ["Nice flat"],
            "unknown_leakage": [999],
        }
    )

    out = keep_columns(df, cfg)
    assert list(out.columns) == ["id", "price", "first_review"]


# 2. parse_price
def test_parse_price_valid_currency_and_nulls():
    df = pd.DataFrame({"price": ["$197.50", "$1,234.00", None]})
    out = parse_price(df)

    assert out["price"].iloc[0] == 197.5
    assert out["price"].iloc[1] == 1234.0
    assert pd.isna(out["price"].iloc[2])


def test_parse_price_numeric_passthrough():
    df = pd.DataFrame({"price": [100, 200]})
    out = parse_price(df)

    assert pd.api.types.is_float_dtype(out["price"])
    assert out["price"].tolist() == [100.0, 200.0]


def test_parse_price_unexpected_currency_raises():
    df = pd.DataFrame({"price": ["$100.00", "£150.00"]})

    with pytest.raises(ValueError, match="Failed to parse 'price'"):
        parse_price(df)


# 3. parse_booleans
def test_parse_booleans_valid_tokens_and_nulls():
    df = pd.DataFrame(
        {
            "host_is_superhost": ["t", "f"],
            "host_has_profile_pic": ["t", "t"],
            "host_identity_verified": ["f", "t"],
            "has_availability": ["t", None],
            "source": [None, "previous scrape"],
        }
    )
    out = parse_booleans(df)

    assert out["host_is_superhost"].tolist() == [1, 0]
    assert out["has_availability"].iloc[0] == 1.0
    assert pd.isna(out["has_availability"].iloc[1])
    assert out["source"].tolist() == [0, 1]


def test_parse_booleans_unexpected_tf_token_raises():
    df = pd.DataFrame(
        {
            "host_is_superhost": ["t", "yes"],
            "host_has_profile_pic": ["t", "f"],
            "host_identity_verified": ["t", "f"],
            "has_availability": ["t", "f"],
            "source": [None, None],
        }
    )

    with pytest.raises(ValueError, match="Unexpected boolean token in 'host_is_superhost'"):
        parse_booleans(df)


def test_parse_booleans_unexpected_source_raises():
    df = pd.DataFrame(
        {
            "host_is_superhost": ["t", "f"],
            "host_has_profile_pic": ["t", "f"],
            "host_identity_verified": ["t", "f"],
            "has_availability": ["t", "f"],
            "source": [None, "city scrape"],
        }
    )

    with pytest.raises(ValueError, match="Unexpected values in 'source'"):
        parse_booleans(df)


# 4. parse_semi_structure_text
def test_parse_semi_structure_text_valid_cases():
    df = pd.DataFrame(
        {
            "bathrooms_text": ["1.5 shared baths", "Private half-bath", "Shared half-bath", None],
            "amenities": ['["Wifi", "Kitchen"]', "[]", '["TV"]', None],
            "license": ["EH-12345-F", None, "EH-99999-F", None],
        }
    )
    out = parse_semi_structure_text(df)

    assert out["bathrooms"].iloc[:3].tolist() == [1.5, 0.5, 0.5]
    assert pd.isna(out["bathrooms"].iloc[3])
    assert out["is_shared_bath"].iloc[:3].tolist() == [1.0, 0.0, 1.0]
    assert pd.isna(out["is_shared_bath"].iloc[3])
    assert out["amenities_count"].iloc[:3].tolist() == [2.0, 0.0, 1.0]
    assert pd.isna(out["amenities_count"].iloc[3])
    assert out["has_license"].tolist() == [1, 0, 1, 0]


def test_parse_semi_structure_text_bad_bathrooms_raises():
    df = pd.DataFrame(
        {
            "bathrooms_text": ["1 bath", "mystery bathroom"],
            "amenities": ["[]", "[]"],
            "license": [None, None],
        }
    )

    with pytest.raises(ValueError, match="Failed to parse 'bathrooms_text'"):
        parse_semi_structure_text(df)


def test_parse_semi_structure_text_non_list_amenities_raises():
    df = pd.DataFrame(
        {
            "bathrooms_text": ["1 bath"],
            "amenities": ['{"wifi": true}'],
            "license": [None],
        }
    )

    with pytest.raises(ValueError, match="Expected JSON list in 'amenities'"):
        parse_semi_structure_text(df)


# 5. parse_datetimes
def test_parse_datetimes_valid_and_missing_optional_column():
    cfg = {"columns": {"optional": {"datetime": ["first_review", "absent_date"]}}}
    df = pd.DataFrame({"first_review": ["2024-01-15", None]})

    out = parse_datetimes(df, cfg)
    assert pd.api.types.is_datetime64_any_dtype(out["first_review"])
    assert pd.isna(out["first_review"].iloc[1])


def test_parse_datetimes_invalid_date_raises():
    cfg = {"columns": {"optional": {"datetime": ["first_review"]}}}
    df = pd.DataFrame({"first_review": ["2024-01-15", "not-a-date"]})

    with pytest.raises(ValueError, match="Failed to parse datetime column 'first_review'"):
        parse_datetimes(df, cfg)


# 6. drop_invalid_target_row
def test_drop_invalid_target_row_filters_and_resets_index():
    df = pd.DataFrame({"id": [1, 2, 3, 4], "price": [100.0, np.nan, 0.0, -25.0]})
    out = drop_invalid_target_row(df)

    assert len(out) == 1
    assert out["id"].tolist() == [1]
    assert list(out.index) == [0]


# 7. handle_deterministic_missingness
def test_handle_deterministic_missingness_rules_and_edge_cases():
    df = pd.DataFrame(
        {
            "number_of_reviews": [0, 10, 5],
            "reviews_per_month": [np.nan, np.nan, 2.5],
            "host_location": [None, "Edinburgh, UK", None],
            "bathrooms_text": ["1 bath", "2 baths", "1 bath"],
            "amenities": ["[]", "[]", "[]"],
            "license": ["EH-1", None, None],
        }
    )
    out = handle_deterministic_missingness(df)

    assert out["has_reviews"].tolist() == [0, 1, 1]
    # Zero-review listing gets 0.0; reviewed listing with missing rate stays NaN
    assert out["reviews_per_month"].iloc[0] == 0.0
    assert pd.isna(out["reviews_per_month"].iloc[1])
    assert out["reviews_per_month"].iloc[2] == 2.5
    assert out["host_location"].tolist() == ["Unknown", "Edinburgh, UK", "Unknown"]
    # Raw semi-structured text columns must be removed
    for raw_col in ["bathrooms_text", "amenities", "license"]:
        assert raw_col not in out.columns
