"""Dataset validation utilities for the Budget Analyzer.

Validates uploaded or built-in datasets and returns a detailed summary
of data quality before the cleaning pipeline runs.
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, List, Any, Union
from utils.preprocessing import (
    inspect_and_map_columns,
    clean_budgetwise_data,
    clean_amount,
    REQUIRED_FIELDS,
    COLUMN_SYNONYMS,
)


def validate_dataset(
    file_source: Union[str, Any],
) -> Tuple[pd.DataFrame, Dict[str, Any], List[str]]:
    """Validate, clean, and return a quality-summary for a dataset.

    Parameters
    ----------
    file_source : str or file-like
        Path to CSV or Streamlit ``UploadedFile``.

    Returns
    -------
    df_clean : pd.DataFrame
        Cleaned dataframe ready for analysis (empty if critical errors).
    summary : dict
        Validation / quality statistics.
    errors : list[str]
        Critical error messages.  If non-empty the caller should ``st.stop()``.
    """
    errors: List[str] = []
    summary: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 1. Read the file
    # ------------------------------------------------------------------
    try:
        df_raw = pd.read_csv(file_source)
    except Exception as exc:
        errors.append(f"Cannot read the file: {exc}")
        return pd.DataFrame(), summary, errors

    total_rows = len(df_raw)
    if total_rows == 0:
        errors.append("The uploaded dataset is empty.")
        return pd.DataFrame(), summary, errors

    # ------------------------------------------------------------------
    # 2. Auto-map columns
    # ------------------------------------------------------------------
    df_mapped, mapped_info = inspect_and_map_columns(df_raw)

    missing_fields = [f for f in REQUIRED_FIELDS if f not in df_mapped.columns]
    if missing_fields:
        errors.append(
            f"Missing required columns after auto-mapping: {missing_fields}. "
            f"Expected synonyms: {', '.join(REQUIRED_FIELDS)}."
        )
        return pd.DataFrame(), {"total_rows": total_rows, "mapped_info": mapped_info}, errors

    # ------------------------------------------------------------------
    # 3. Pre-cleaning diagnostics (computed on the *mapped* frame)
    # ------------------------------------------------------------------
    duplicate_rows = int(df_mapped.duplicated().sum())
    missing_values_total = int(df_mapped[REQUIRED_FIELDS].isna().sum().sum())

    # Date validity check (before cleaning drops them)
    dates_parsed = pd.to_datetime(df_mapped["Date"], errors="coerce", format="mixed")
    invalid_dates = int(dates_parsed.isna().sum())
    today = pd.Timestamp.now().normalize()
    future_dates = int((dates_parsed.dropna() > today).sum())

    # Amount validity check
    amounts_parsed = df_mapped["Amount"].apply(clean_amount)
    invalid_amounts = int(amounts_parsed.isna().sum())

    # ------------------------------------------------------------------
    # 4. Run the full cleaning pipeline
    # ------------------------------------------------------------------
    try:
        df_clean = clean_budgetwise_data(df_mapped)
    except ValueError as exc:
        errors.append(str(exc))
        return pd.DataFrame(), {"total_rows": total_rows}, errors

    valid_rows = len(df_clean)
    if valid_rows == 0:
        errors.append("All rows were removed during cleaning – resulting dataset is empty.")

    # ------------------------------------------------------------------
    # 5. User detection
    # ------------------------------------------------------------------
    if "User_ID" not in df_clean.columns:
        df_clean["User_ID"] = "All"
    num_users = df_clean["User_ID"].nunique()

    # ------------------------------------------------------------------
    # 6. History length
    # ------------------------------------------------------------------
    if valid_rows > 0:
        history_months = df_clean["Month"].nunique()
        earliest_date = df_clean["Date"].min().strftime("%Y-%m-%d")
        latest_date = df_clean["Date"].max().strftime("%Y-%m-%d")
    else:
        history_months = 0
        earliest_date = "N/A"
        latest_date = "N/A"

    # ------------------------------------------------------------------
    # 7. Build summary dict
    # ------------------------------------------------------------------
    summary = {
        "total_rows": total_rows,
        "valid_rows": valid_rows,
        "duplicate_rows_removed": duplicate_rows,
        "missing_values_handled": missing_values_total,
        "invalid_dates_removed": invalid_dates,
        "future_dates_detected": future_dates,
        "invalid_amounts_removed": invalid_amounts,
        "invalid_rows_removed": total_rows - valid_rows,
        "num_users": num_users,
        "history_months": history_months,
        "earliest_date": earliest_date,
        "latest_date": latest_date,
        "mapped_info": mapped_info,
    }

    return df_clean, summary, errors
