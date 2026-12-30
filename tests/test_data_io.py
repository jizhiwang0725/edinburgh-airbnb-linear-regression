import warnings
import pandas as pd
import pytest

from airbnb_ols.data_io import validate_config_schema


@pytest.fixture
def sample_cfg() -> dict:
    """Minimal valid schema config mirroring configs/config.yaml structure."""
    return {
        "columns": {
            "required": {
                "id": "id",
                "target": "price",
                "numeric_continuous": {"geo": ["latitude"]},
                "numeric_discrete": {"capacity": ["bedrooms"]},
                "categorical": ["room_type"],
            },
            "optional": {
                "free_text": ["description"],
                "drop": {
                    "all_null": ["empty_col"],
                    "constant": ["const_col"],
                },
            },
        }
    }


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Minimal valid DataFrame matching sample_cfg."""
    return pd.DataFrame(
        {
            "id": [1, 2],
            "price": ["$100.00", "$200.00"],
            "latitude": [55.95, 55.96],
            "bedrooms": [1.0, 2.0],
            "room_type": ["Entire home/apt", "Private room"],
            "description": ["Nice flat", "Cozy room"],
            "empty_col": [None, None],
            "const_col": ["2026-09-19", "2026-09-19"],
        }
    )


# 1. Happy path: valid data passes with no warnings
def test_valid_schema_passes_without_warnings(sample_df, sample_cfg):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = validate_config_schema(sample_df, sample_cfg)

    assert result == {"passed": True, "warnings": []}
    assert len(caught) == 0


# 2a. Error: duplicate column in config
def test_duplicate_column_in_config_raises(sample_df, sample_cfg):
    sample_cfg["columns"]["optional"]["free_text"].append("price")

    with pytest.raises(ValueError, match="Duplicate columns in config"):
        validate_config_schema(sample_df, sample_cfg)


# 2b. Error: duplicate column header in DataFrame
def test_duplicate_column_in_df_raises(sample_df, sample_cfg):
    df_dup = pd.concat([sample_df, sample_df[["price"]]], axis=1)

    with pytest.raises(ValueError, match="Duplicate columns in DataFrame"):
        validate_config_schema(df_dup, sample_cfg)


# 3. Error: missing required column
def test_missing_required_column_raises(sample_df, sample_cfg):
    df_missing = sample_df.drop(columns=["price"])

    with pytest.raises(ValueError, match="Missing required columns.*price"):
        validate_config_schema(df_missing, sample_cfg)


# 4a. Error: duplicate primary key values
def test_duplicate_primary_key_raises(sample_df, sample_cfg):
    sample_df["id"] = [1, 1]

    with pytest.raises(ValueError, match="contains duplicate values"):
        validate_config_schema(sample_df, sample_cfg)


# 4b. Error: null primary key values
def test_null_primary_key_raises(sample_df, sample_cfg):
    sample_df["id"] = [1, None]

    with pytest.raises(ValueError, match="contains null values"):
        validate_config_schema(sample_df, sample_cfg)


# 5. Error: numeric column has non-numeric dtype
def test_non_numeric_dtype_raises(sample_df, sample_cfg):
    sample_df["bedrooms"] = ["1", "two"]

    with pytest.raises(ValueError, match="Column 'bedrooms' is not numeric"):
        validate_config_schema(sample_df, sample_cfg)


# 6. Warning: column drift & drop-column drift emit one grouped warning and pass
def test_drift_emits_single_grouped_warning(sample_df, sample_cfg):
    df_drift = sample_df.drop(columns=["description"]).assign(weather="rainy")
    df_drift["empty_col"] = [1.0, None]
    df_drift["const_col"] = ["2026-09-19", "2026-09-20"]

    with pytest.warns(UserWarning, match=r"passed with 4 warning\(s\)") as record:
        result = validate_config_schema(df_drift, sample_cfg)

    assert len(record) == 1
    assert result["passed"] is True
    assert len(result["warnings"]) == 4


# 7. Edge case: missing drop columns should warn, not raise KeyError
def test_missing_drop_columns_do_not_raise_key_error(sample_df, sample_cfg):
    df_no_drops = sample_df.drop(columns=["empty_col", "const_col"])

    with pytest.warns(UserWarning, match="Missing optional columns") as record:
        result = validate_config_schema(df_no_drops, sample_cfg)

    assert len(record) == 1
    assert result["passed"] is True
    assert len(result["warnings"]) == 1
