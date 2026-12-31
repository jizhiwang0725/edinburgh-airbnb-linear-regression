from collections import Counter
from pathlib import Path
import warnings
import pandas as pd


def load_raw_listings(path: str | Path) -> pd.DataFrame:
    """Load raw listings CSV (including .csv.gz) into a DataFrame.

    Args:
        path: File path to the raw listings CSV file.

    Returns:
        Raw listings DataFrame.

    Raises:
        ValueError: If the loaded table has 0 rows.
    """
    df = pd.read_csv(path)
    if len(df) == 0:
        raise ValueError ("The table is empty!")
    
    return df 

def build_data_audit_table(df: pd.DataFrame) -> pd.DataFrame:
    """Build a per-column summary table for quick EDA and data auditing.

    Args:
        df: Input DataFrame to audit.

    Returns:
        DataFrame with one row per column, containing: column, dtype, count,
        missing_count, missing_pct, n_unique, sample, min, median, and max.
    """
    rows = []
    for col in df.columns:
        s = df[col]
        row = {}
        row.update({
            "column": col, 
            "dtype": str(s.dtype), 
            "count": s.count(),
            "missing_count": s.isna().sum(),
            "missing_pct": round(s.isna().mean() * 100, 2),
            "n_unique":  s.nunique(), 
        })

        non_null = s.dropna()
        if not non_null.empty: 
            row.update({
                "sample": str(non_null.iloc[0])[:30]
            })
        else: 
            row.update({
                "sample": None 
            })

        if pd.api.types.is_numeric_dtype(s):
            row.update({
                "min": round(s.min(), 2),
                "median": round(s.median(), 2), 
                "max": round(s.max(), 2)        
            })
        else: 
            row.update({
                "min": None,
                "median": None, 
                "max": None        
            })

        rows.append(row)

    return pd.DataFrame(rows)


def _flatten_columns(node: str | list | dict) -> list[str]:
    """Recursively flatten a nested column config node into a list of column names.

    Args:
        node: A column name string, list, or nested dict from config.yaml.

    Returns:
        Flat list of column name strings.

    Raises:
        TypeError: If an unsupported type is encountered inside the config node.
    """
    if isinstance(node, str):
        return [node]
    if isinstance(node, list):
        cols = []
        for item in node:
            cols.extend(_flatten_columns(item))
        return cols
    if isinstance(node, dict):
        cols = []
        for value in node.values():
            cols.extend(_flatten_columns(value))
        return cols

    raise TypeError(f"Unsupported type in config: {type(node)}")


def validate_config_schema(df: pd.DataFrame, cfg: dict) -> dict:
    """Run Gate 1 (L1: Schema) validation on a raw DataFrame against config.yaml.

    Args:
        df: Raw listings DataFrame to validate.
        cfg: Parsed configuration dictionary loaded from configs/config.yaml.

    Returns:
        Validation report dict: {"passed": True, "warnings": list[str]}.

    Raises:
        ValueError: On critical schema errors (duplicate columns, missing
            required columns, invalid primary key, or non-numeric base dtypes).
    """
    required_cfg = cfg["columns"]["required"]
    optional_cfg = cfg["columns"]["optional"]

    required_cols = _flatten_columns(required_cfg)
    optional_cols = _flatten_columns(optional_cfg)
    all_cfg_cols = required_cols + optional_cols

    errors: list[str] = []
    warnings_list: list[str] = []

    # 1. Check for duplicated columns (Error)
    cfg_dups = sorted(col for col, cnt in Counter(all_cfg_cols).items() if cnt > 1)
    if cfg_dups:
        errors.append(
            f"Duplicate columns in config ({len(cfg_dups)}): {cfg_dups}"
        )

    df_dups = sorted(col for col, cnt in Counter(df.columns).items() if cnt > 1)
    if df_dups:
        errors.append(
            f"Duplicate columns in DataFrame ({len(df_dups)}): {df_dups}"
        )

    # 2. Check column presence & drift (Required -> Error, Optional/Extra -> Warning)
    df_cols = set(df.columns)

    missing_required = sorted(set(required_cols) - df_cols)
    if missing_required:
        errors.append(
            f"Missing required columns ({len(missing_required)}): {missing_required}"
        )

    missing_optional = sorted(set(optional_cols) - df_cols)
    if missing_optional:
        warnings_list.append(
            f"Missing optional columns ({len(missing_optional)}): {missing_optional}"
        )

    extra_in_df = sorted(df_cols - set(all_cfg_cols))
    if extra_in_df:
        warnings_list.append(
            f"Extra columns not in config ({len(extra_in_df)}): {extra_in_df}"
        )

    if errors:
        raise ValueError("L1 schema validation failed:\n" + "\n".join(errors))

    # 3. Check primary key & numeric base dtypes (Error)
    id_col = required_cfg["id"]
    if df[id_col].isna().any():
        errors.append(f"Primary key column '{id_col}' contains null values")
    if not df[id_col].is_unique:
        errors.append(f"Primary key column '{id_col}' contains duplicate values")

    continuous = _flatten_columns(required_cfg["numeric_continuous"])
    discrete = _flatten_columns(required_cfg["numeric_discrete"])

    for col in continuous + discrete:
        if not pd.api.types.is_numeric_dtype(df[col]):
            errors.append(f"Column '{col}' is not numeric (got {df[col].dtype})")

    if errors:
        raise ValueError("L1 schema validation failed:\n" + "\n".join(errors))

    # 4. Check drift in dropped columns (Warning, only for columns present in df)
    drop_cfg = optional_cfg.get("drop", {})

    non_null_drops = sorted(
        col for col in drop_cfg.get("all_null", [])
        if col in df_cols and not df[col].isna().all()
    )
    if non_null_drops:
        warnings_list.append(
            f"drop.all_null no longer 100% null ({len(non_null_drops)}): {non_null_drops}"
        )

    non_const_drops = sorted(
        col for col in drop_cfg.get("constant", [])
        if col in df_cols and df[col].nunique() != 1
    )
    if non_const_drops:
        warnings_list.append(
            f"drop.constant no longer constant ({len(non_const_drops)}): {non_const_drops}"
        )

    # 5. Emit a single multi-line warning summary and return report
    if warnings_list:
        summary = (
            f"L1 schema validation passed with {len(warnings_list)} warning(s):\n"
            + "\n".join(f"  - {msg}" for msg in warnings_list)
        )
        warnings.warn(summary, UserWarning, stacklevel=2)

    return {
        "passed": True,
        "warnings": warnings_list,
    }

    









