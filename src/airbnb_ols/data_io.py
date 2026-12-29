import pandas as pd 
from collections import Counter

def load_raw_listings(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if len(df) == 0:
        raise ValueError ("The table is empty!")
    
    return df 

def build_data_audit_table(df):
    rows = []
    for col in df.columns:
        s = df[col]
        row = {}
        row.update({
            "column": col, 
            "dtype": str(s.dtype), 
            "missing_count": s.isna().sum(),
            "missing_pct": round(s.isna().mean() * 100, 2),
            "n_unique":  s.nunique(), 
        })

        non_null = s.dropna()
        if not non_null.empty: 
            row.update({
                "sample": str(non_null.iloc[0])[:50]
            })
        else: 
            row.update({
                "sample": None 
            })

        if pd.api.types.is_numeric_dtype(s):
            row.update({
                "min": s.min(),
                "median": s.median(), 
                "max": s.max()        
            })
        else: 
            row.update({
                "min": None,
                "median": None, 
                "max": None        
            })

        rows.append(row)

    return pd.DataFrame(rows)


def _flatten_columns(node) -> list[str]:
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


def validate_config_schema(df, cfg) -> bool:
    yaml_cols = _flatten_columns(cfg["columns"])
    errors = []
    duplication = [col for col, cnt in Counter(yaml_cols).items() if cnt > 1]
    for d in duplication:
        errors.append(f"Duplication: {d}")

    missing_in_cfg = set(df.columns) - set(yaml_cols)
    for m in missing_in_cfg:
        errors.append(f"Missing feature: {m}")

    extra_in_cfg = set(yaml_cols) - set(df.columns)
    for e in extra_in_cfg:
        errors.append(f"Extra feature: {e}")

    if errors: raise ValueError("Error: Missing/Duplicate/Extra features \n" + "\n".join(errors))

    # Drop all null 
    for col in cfg["columns"]["drop"]["all_null"]:
        if not(df[col].isna().all()):
            errors.append(f"Column {col} is not 100% null")

    # Constant 
    for col in cfg["columns"]["drop"]["constant"]:
        if df[col].nunique() != 1:
            errors.append(f"Column {col} is not a constant")

    # Numeric continuous & discrete
    continuous = _flatten_columns(cfg["columns"]["numeric_continuous"])
    discrete = _flatten_columns(cfg["columns"]["numeric_discrete"])

    for col in continuous:
        if not(pd.api.types.is_numeric_dtype(df[col])):
            errors.append(f"Column {col} is not numeric continuous")

    for col in discrete:
        if not(pd.api.types.is_numeric_dtype(df[col])):
            errors.append(f"Column {col} is not numeric discrete")

    # Boolean 
    for col in cfg["columns"]["boolean"]:
        if df[col].nunique() > 2:
            errors.append(f"Column {col} is not boolean")

    if errors:
        raise ValueError("Config schema validation failed: \n" + "\n".join(errors))

    print("Schema validation passed! All columns matched")

    return True 

    









