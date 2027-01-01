import pandas as pd
from airbnb_ols.data_io import _flatten_columns


# L2: Domain & Range validation
def validate_domain_rules(df: pd.DataFrame, cfg: dict) -> list[str]:
    """Check single-column domain, bound, and integer constraints (Gate 2 - L2).

    Args:
        df: Cleaned listings DataFrame.
        cfg: Parsed configuration dictionary loaded from configs/config.yaml.

    Returns:
        List of violation messages (empty list if all L2 checks pass).
    """
    errors: list[str] = []
    required_cfg = cfg["columns"]["required"]
    optional_cfg = cfg["columns"]["optional"]
    validation_cfg = cfg.get("validation", {})

    # 1. Leakage & raw semi-structured columns must not remain after cleaning
    leakage_cols = _flatten_columns(optional_cfg.get("leakage", []))
    raw_semi_cols = _flatten_columns(required_cfg.get("semi_structured_text", []))
    forbidden_cols = leakage_cols + raw_semi_cols
    present_forbidden = sorted(c for c in forbidden_cols if c in df.columns)
    if present_forbidden:
        errors.append(
            f"Forbidden columns still present ({len(present_forbidden)}): {present_forbidden}"
        )

    # 2. Target column must be non-null and strictly positive
    target_col = required_cfg["target"]
    if target_col in df.columns:
        bad_target = df[target_col].isna() | (df[target_col] <= 0)
        if bad_target.any():
            errors.append(
                f"Target '{target_col}' has {int(bad_target.sum())} null or non-positive row(s)"
            )

    # 3. Binary 0/1 columns (raw boolean + derived binary flags)
    binary_cols = (
        required_cfg.get("boolean", [])
        + validation_cfg.get("derived_binary_cols", [])
    )
    for col in binary_cols:
        if col not in df.columns:
            continue
        unexpected = set(df[col].dropna().unique()) - {0, 1}
        if unexpected:
            errors.append(
                f"Binary column '{col}' contains non-0/1 values: {sorted(unexpected)}"
            )

    # 4. Numeric range bounds loaded from config.yaml
    cfg_bounds = validation_cfg.get("bounds", {})
    review_cols = required_cfg["numeric_continuous"]["review_scores"]

    bounds: dict[str, tuple[float | None, float | None]] = {}
    for key, (low, high) in cfg_bounds.items():
        if key == "review_scores":
            for col in review_cols:
                bounds[col] = (low, high)
        else:
            bounds[key] = (low, high)

    for col, (low, high) in bounds.items():
        if col not in df.columns:
            continue
        s = df[col].dropna()
        out_of_bounds = pd.Series(False, index=s.index)
        if low is not None:
            out_of_bounds |= s < low
        if high is not None:
            out_of_bounds |= s > high
        if out_of_bounds.any():
            errors.append(
                f"Column '{col}' has {int(out_of_bounds.sum())} value(s) outside [{low}, {high}]"
            )

    # 5. Discrete count columns must be non-negative integers (allowing NaNs)
    discrete_cols = _flatten_columns(required_cfg["numeric_discrete"])
    for col in discrete_cols:
        if col not in df.columns:
            continue
        s = df[col].dropna()
        bad_int = (s < 0) | ((s % 1) != 0)
        if bad_int.any():
            errors.append(
                f"Discrete column '{col}' has {int(bad_int.sum())} negative or non-integer value(s)"
            )

    return errors 

# L3: Cross-column business logic validation
def validate_cross_column_rules(df: pd.DataFrame) -> list[str]:
    """Check cross-column business invariants on cleaned data (Gate 2 - L3).

    Args:
        df: Cleaned listings DataFrame.

    Returns:
        List of violation messages (empty list if all L3 checks pass).
    """
    errors: list[str] = []

    # 1. Ordering invariants: left <= right (evaluated on non-null pairs)
    le_pairs = [
        ("minimum_nights", "maximum_nights"),
        ("minimum_minimum_nights", "maximum_minimum_nights"),
        ("minimum_maximum_nights", "maximum_maximum_nights"),
        ("availability_30", "availability_60"),
        ("availability_60", "availability_90"),
        ("availability_90", "availability_365"),
        ("number_of_reviews_l30d", "number_of_reviews_ltm"),
        ("number_of_reviews_ltm", "number_of_reviews"),
        ("first_review", "last_review"),
    ]
    for left, right in le_pairs:
        if left not in df.columns or right not in df.columns:
            continue
        valid = df[left].notna() & df[right].notna()
        violated = valid & (df[left] > df[right])
        if violated.any():
            errors.append(
                f"Invariant '{left} <= {right}' violated in {int(violated.sum())} row(s)"
            )

    # 2. Strict date ordering: checkin < checkout (if quote dates are present)
    if (
        "price_quote_checkin_date" in df.columns
        and "price_quote_checkout_date" in df.columns
    ):
        valid = (
            df["price_quote_checkin_date"].notna()
            & df["price_quote_checkout_date"].notna()
        )
        violated = valid & (
            df["price_quote_checkin_date"] >= df["price_quote_checkout_date"]
        )
        if violated.any():
            errors.append(
                "Invariant 'price_quote_checkin_date < price_quote_checkout_date' "
                f"violated in {int(violated.sum())} row(s)"
            )

    # 3. Consistency: has_reviews must match (number_of_reviews > 0)
    if "has_reviews" in df.columns and "number_of_reviews" in df.columns:
        expected = (df["number_of_reviews"] > 0).astype(int)
        violated = df["has_reviews"] != expected
        if violated.any():
            errors.append(
                "Invariant 'has_reviews == (number_of_reviews > 0)' "
                f"violated in {int(violated.sum())} row(s)"
            )

    # 4. Sum invariant: room-type listing counts <= total host listings count
    part_cols = [
        "calculated_host_listings_count_entire_homes",
        "calculated_host_listings_count_private_rooms",
        "calculated_host_listings_count_shared_rooms",
    ]
    total_col = "calculated_host_listings_count"
    if total_col in df.columns and all(c in df.columns for c in part_cols):
        violated = df[part_cols].sum(axis=1) > df[total_col]
        if violated.any():
            errors.append(
                f"Sum of room-type host listings exceeds '{total_col}' "
                f"in {int(violated.sum())} row(s)"
            )

    return errors


# Gate 2 entrypoint
def validate_cleaned_listings(df: pd.DataFrame, cfg: dict) -> dict:
    """Run Gate 2 (L2: Domain + L3: Cross-Column) validation on cleaned data.

    Args:
        df: Cleaned listings DataFrame produced by clean_listings.
        cfg: Parsed configuration dictionary loaded from configs/config.yaml.

    Returns:
        Validation report dict: {"passed": True}.

    Raises:
        ValueError: If any L2 domain or L3 cross-column invariant is violated.
    """
    errors = validate_domain_rules(df, cfg) + validate_cross_column_rules(df)
    if errors:
        formatted = "\n".join(f"  - {err}" for err in errors)
        raise ValueError(
            f"Gate 2 validation failed with {len(errors)} error(s):\n{formatted}"
        )

    return {"passed": True}