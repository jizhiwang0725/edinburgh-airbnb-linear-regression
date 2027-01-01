import pandas as pd 
import numpy as np
from airbnb_ols.data_io import _flatten_columns
import json 

# 1. Keep Columns
def keep_columns(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Keep only whitelisted columns (required + optional.datetime) defined in config.

    Using a whitelist ensures unknown extra columns in future snapshots (e.g., new
    leakage columns not listed in config.yaml) are excluded automatically.

    Args:
        df: Raw listings DataFrame.
        cfg: Parsed configuration dictionary loaded from configs/config.yaml.

    Returns:
        Copy of DataFrame containing only whitelisted columns present in df.
    """
    required_cols = _flatten_columns(cfg["columns"]["required"])
    datetime_cols = _flatten_columns(
        cfg["columns"].get("optional", {}).get("datetime", [])
    )

    cols_to_keep = required_cols + datetime_cols
    existing_keep = [col for col in cols_to_keep if col in df.columns]

    return df[existing_keep].copy()

# 2. Parsing 
def parse_price(df: pd.DataFrame, target_col: str = "price") -> pd.DataFrame:
    """Parse raw currency strings (e.g., '$197.50') into float.

    Args:
        df: Input DataFrame containing the raw target column.
        target_col: Name of the price column. Defaults to "price".

    Returns:
        Copy of DataFrame with the target column parsed as float.

    Raises:
        ValueError: If any non-null raw value fails numeric parsing.
    """
    out = df.copy()
    raw = out[target_col]

    if pd.api.types.is_numeric_dtype(raw):
        out[target_col] = raw.astype(float)
        return out 

    cleaned = (
        raw.astype("string")
        .str.strip()
        .str.replace(r"[$, ]", "", regex=True)
    )
    
    parsed = pd.to_numeric(cleaned, errors="coerce")

    # Fail fast if any non-nul raw value failed to parse
    failed_mask = raw.notna() & parsed.isna()
    if failed_mask.any():
        bad_samples = raw[failed_mask].unique()[:5].tolist()
        formatted = "\n".join(f" - {val!r}" for val in bad_samples) # !r keeps the quotation marks for empty entries
        raise ValueError(f"Failed to parse '{target_col}' values: \n{formatted}")

    out[target_col] = parsed
    return out 

def parse_booleans(df: pd.DataFrame) -> pd.DataFrame:
    """Convert 't'/'f' flags and the 'source' presence flag into numeric 0/1.

    Args:
        df: Input DataFrame containing raw boolean columns.

    Returns:
        Copy of DataFrame with boolean flags encoded as numeric 0/1 (preserving NaNs).

    Raises:
        ValueError: If unexpected tokens appear in 't'/'f' columns or 'source'.
    """
    out = df.copy()

    tf_cols = [ 
        "host_is_superhost", 
        "host_has_profile_pic", 
        "host_identity_verified", 
        "has_availability", 
    ]

    tf_map = {"t": 1, "f": 0}

    for col in tf_cols:
        unexpected = set(out[col].dropna().unique()) - set(tf_map.keys())
        formatted = "\n".join(f"- {val!r}" for val in unexpected)

        if unexpected:
            raise ValueError(f"Unexpected boolean token in '{col}': \n{formatted}")

        out[col] = out[col].map(tf_map)

    # 'source' is a presence flag: NaN (current scrape) -> 0, 'previous scrape' -> 1
    unexpected_source = set(out["source"].dropna().unique()) - {"previous scrape"}
    if unexpected_source:
        formatted = "\n".join(f"- {source!r}" for source in unexpected_source)
        raise ValueError(
            f"Unexpected values in 'source': \n{formatted}"
        )
    out["source"] = out["source"].notna().astype(int)

    return out 

def parse_semi_structure_text(df: pd.DataFrame) -> pd.DataFrame:
    """Extract numeric and binary features from bathrooms_text, amenities, and license.

    Args:
        df: Input DataFrame containing raw semi-structured text columns.

    Returns:
        Copy of DataFrame with new columns: bathrooms, is_shared_bath,
        amenities_count, and has_license.

    Raises:
        ValueError: If bathrooms_text cannot be parsed or amenities is not a JSON list.
    """
    out = df.copy()

    # 1. bathroom_text -> numeric count + shared flag
    bath_str = (
        out["bathrooms_text"].astype("string")
        .str.strip()
        .str.lower()
    )

    bath_num = pd.to_numeric(
        bath_str
        .str.extract(r"(\d+(?:\.\d+)?)", expand=False),
        errors="coerce"
    )

    # Handle "half-bath", "shared half-bath", "private half-bath"
    is_half = (
        bath_str
        .str.contains("half-bath", na=False)
    )
    bath_num = bath_num.where(~is_half, 0.5)

    failed_bath = out["bathrooms_text"].notna() & bath_num.isna()
    if failed_bath.any():
        bad = out.loc[failed_bath, "bathrooms_text"].unique()[:5].tolist()
        formatted = "\n".join(f"- {val!r}" for val in bad)
        raise ValueError (f"Failed to parse 'bathrooms_text' values: {formatted}")

    out["bathrooms"] = bath_num
    out["is_shared_bath"] = np.where(
        out["bathrooms_text"].isna(), 
        np.nan, 
        bath_str
            .str.contains("shared", na=False).astype(float),
    )

    # 2. amenities (JSON list string) -> count of amenities
    def _count_amenities(val: str):
        if pd.isna(val):
            return np.nan
        items = json.loads(val)
        if not isinstance(items, list):
            raise ValueError(f"Expected JSON list in 'amenities', got {type(items)}")
        return len(items)

    out["amenities_count"] = out["amenities"].map(_count_amenities)

    # 3. license -> binary presence flag (1 = licensed, 0 = missing)
    out["has_license"] = out["license"].notna().astype(int)

    return out 

def parse_datetimes(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Parse optional datetime columns into pandas datetime64 if present.

    Args:
        df: Input DataFrame.
        cfg: Parsed configuration dictionary loaded from configs/config.yaml.

    Returns:
        Copy of DataFrame with present datetime columns converted to datetime64.

    Raises:
        ValueError: If any non-null raw datetime value fails parsing.
    """
    out = df.copy()
    dt_cols = _flatten_columns(cfg["columns"]["optional"].get("datetime", []))

    for col in dt_cols:
        if col not in out.columns:
            continue
        raw = out[col]
        parsed = pd.to_datetime(raw, errors="coerce")
        failed = raw.notna() & parsed.isna()
        if failed.any():
            bad = raw[failed].unique()[:5].tolist()
            formatted = "\n".join(f"- {val!r}" for val in bad)
            raise ValueError(f"Failed to parse datetime column '{col}': \n{formatted}")
        out[col] = parsed 

    return out 

# 3. Drop Rows 
def drop_invalid_target_row(df: pd.DataFrame, target_col: str = "price") -> pd.DataFrame:
    """Drop rows where the target variable is missing or non-positive.

    Args:
        df: Input DataFrame with parsed numeric target column.
        target_col: Name of the target column. Defaults to "price".

    Returns:
        Filtered DataFrame with a clean 0..N-1 index.
    """
    valid_mask = df[target_col].notna() & (df[target_col] > 0)
    return df.loc[valid_mask].reset_index(drop=True)

# 4. Feature Missingness 
def handle_deterministic_missingness(df: pd.DataFrame) -> pd.DataFrame:
    """Handle deterministic, leakage-free missingness and drop parsed raw text columns.

    Args:
        df: DataFrame after parsing and invalid-target row removal.

    Returns:
        Copy of DataFrame with has_reviews indicator added, deterministic fills
        applied, and raw semi-structured text columns dropped.
    """
    out = df.copy()  

    # 1. Add binary indicator for listings with at least one review (missingness indicator method/dummy variable adjustment)
    out["has_reviews"] = (out["number_of_reviews"] > 0).astype(int)

    # 2. Fill reviews_per_month with 0.0 only for listing with 0 reviews
    no_reviews_mask = out["number_of_reviews"] == 0 
    out.loc[no_reviews_mask, "reviews_per_month"] = out.loc[no_reviews_mask, "reviews_per_month"].fillna(0.0)

    # 3. Fill missing categorical host_location with an explicit category 
    out["host_location"] = out["host_location"].fillna("Unknown")

    # 4. Drop raw semi-structured text columns no replaced by parsed features 
    out = out.drop(
        columns=["bathrooms_text", "amenities", "license"], 
        errors="ignore"
    )

    return out 

# Full cleaning pipeline entrypoint 
def clean_listings(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Run the full deterministic cleaning pipeline on raw listings data.

    Args:
        df: Raw listings DataFrame (expected to pass Gate 1 validation first).
        cfg: Parsed configuration dictionary loaded from configs/config.yaml.

    Returns:
        Cleaned DataFrame ready for Gate 2 validation and feature engineering.
    """
    target_col = cfg["columns"]["required"]["target"]

    # Keep whitelisted columns (required + optional.datetime)
    out = keep_columns(df, cfg)
    # Parsing
    out = parse_price(out, target_col=target_col)
    out = parse_booleans(out)
    out = parse_semi_structure_text(out)
    out = parse_datetimes(out, cfg)
    # Drop rows
    out = drop_invalid_target_row(out, target_col=target_col)
    out = handle_deterministic_missingness(out)

    return out 

