import re
import pandas as pd
import numpy as np
from typing import Tuple, Dict, Union, Any

# Standard required fields for the application
REQUIRED_FIELDS = ['Date', 'Category', 'Amount']

# Synonym dictionary for column auto-inspection
COLUMN_SYNONYMS = {
    'Date': ['date', 'transaction_date', 'txn_date', 'dt', 'timestamp', 'date_time', 'time'],
    'Category': ['category', 'cat', 'spending_category', 'category_name', 'expense_category', 'type_category'],
    'Amount': ['amount', 'cost', 'price', 'spent', 'val', 'value', 'transaction_amount', 'expense_amount'],
    'Transaction_Type': ['transaction_type', 'type', 'txn_type', 'transactiontype', 'trans_type', 'payment_type'],
    'User_ID': ['user_id', 'userid', 'customer_id', 'account_id', 'user', 'customer', 'account']
}

# Standard category normalization patterns
CATEGORY_PATTERNS = {
    'Rent': [r'\brent', r'\brnt\b', r'\breent', r'\bretn\b', r'\bernt\b', r'\bren\b'],
    'Food': [r'\bfood', r'\bfod\b', r'\bood\b', r'\bffood', r'\bfoood', r'grocer', r'din'],
    'Utilities': [r'\butil', r'\butl', r'uilit', r'uttilit'],
    'Travel': [r'\btrav', r'\btav\b', r'transport'],
    'Health': [r'\bheal', r'\bhelt', r'heath', r'doctor', r'medicin'],
    'Education': [r'\beduc', r'\bedu\b', r'eduu', r'course', r'school', r'tuition'],
    'Entertainment': [r'\benter', r'\bentr', r'movie', r'game'],
    'Savings': [r'\bsav', r'avin'],
    'Others': [r'\both', r'\bmisc', r'general', r'toher']
}

def inspect_and_map_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """
    Automatically inspects the dataset columns and maps them to standard field names.
    Returns the updated DataFrame and a dictionary of mapped columns.
    """
    mapped_info = {}
    renamed_cols = {}

    for col in df.columns:
        clean_col = str(col).strip().lower().replace(' ', '_').replace('-', '_')
        for std_field, synonyms in COLUMN_SYNONYMS.items():
            if std_field in renamed_cols.values():
                continue
            if clean_col == std_field.lower() or clean_col in synonyms:
                renamed_cols[col] = std_field
                mapped_info[col] = std_field
                break

    df_mapped = df.rename(columns=renamed_cols)
    return df_mapped, mapped_info

def clean_category(val: Any) -> str:
    """
    Standardizes category strings and resolves common typos.
    """
    if pd.isna(val) or not str(val).strip():
        return 'Others'
    
    val_str = str(val).strip()
    val_lower = val_str.lower()

    for std_cat, patterns in CATEGORY_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, val_lower):
                return std_cat
                
    return val_str.title()

def clean_amount(val: Any) -> float:
    """
    Cleans amount values by stripping currency symbols, commas, and handling non-numeric strings.
    """
    if pd.isna(val):
        return np.nan
    
    if isinstance(val, (int, float)):
        return float(val) if val > 0 and val < 500000 else np.nan
        
    s = str(val).strip()
    # Remove currency symbols (₹, $, Rs., INR, etc.), commas, and extra whitespace
    s_cleaned = re.sub(r'[₹\$Rs\.INRs\s,]', '', s, flags=re.IGNORECASE)
    
    try:
        num = float(s_cleaned)
        # Filter out non-positive values or corrupted outlier entries
        if num > 0 and num < 500000:
            return num
        return np.nan
    except ValueError:
        return np.nan

def clean_budgetwise_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Executes full data cleaning and preprocessing on the mapped DataFrame.
    """
    df = df.copy()

    # 1. Filter for Expense transaction type if the column exists
    if 'Transaction_Type' in df.columns:
        type_mask = df['Transaction_Type'].astype(str).str.strip().str.lower() == 'expense'
        df = df[type_mask].copy()

    # 2. Ensure standard required columns exist
    for req_col in REQUIRED_FIELDS:
        if req_col not in df.columns:
            raise ValueError(f"Missing required field: '{req_col}' after auto-mapping.")
    # Ensure User_ID column exists; if not, proceed without user filtering
    if 'User_ID' not in df.columns:
        df['User_ID'] = 'All'


    # 3. Clean Date
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce', format='mixed')
    df = df.dropna(subset=['Date'])

    # 4. Clean Amount
    df['Amount'] = df['Amount'].apply(clean_amount)
    df = df.dropna(subset=['Amount'])

    # 5. Clean Category
    df['Category'] = df['Category'].apply(clean_category)

    # 6. Add derived Month field (YYYY-MM)
    df['Month'] = df['Date'].dt.to_period('M').astype(str)

    # Sort chronologically by Date
    df = df.sort_values(by='Date').reset_index(drop=True)

    return df

def load_and_preprocess_data(file_source: Union[str, Any]) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """
    Loads data from a file path or file-like object, auto-maps columns, and preprocesses the dataset.
    """
    df_raw = pd.read_csv(file_source)
    df_mapped, mapped_info = inspect_and_map_columns(df_raw)
    df_clean = clean_budgetwise_data(df_mapped)
    return df_clean, mapped_info
