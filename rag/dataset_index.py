import os
import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from sentence_transformers import SentenceTransformer

# Initialize a sentence transformer model for embeddings (lightweight)
_embedder = SentenceTransformer('all-MiniLM-L6-v2')


def _get_embeddings(texts):
    """Return numpy array embeddings for a list of texts."""
    return _embedder.encode(texts, convert_to_numpy=True)


def build_dataset_index(df: pd.DataFrame):
    """Create a FAISS index from the financial dataframe.

    Each transaction is turned into a short textual description.
    The index is built using sentence embeddings.
    """
    # Ensure required columns exist
    required = {"Date", "Amount", "Category", "Description"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataframe missing columns: {missing}")

    # Create textual chunks for each row
    rows = []
    for _, row in df.iterrows():
        txt = (
            f"On {row['Date'].date()} spent ₹{row['Amount']:.2f} in category "
            f"{row['Category']}. Description: {row.get('Description', '')}."
        )
        rows.append(txt)

    # Add monthly summary chunks
    monthly = (
        df.groupby(df['Date'].dt.to_period('M')).agg({"Amount": "sum"})
    )
    for period, data in monthly.iterrows():
        txt = f"Month {period}: total spending ₹{data['Amount']:.2f}."
        rows.append(txt)

    # Build FAISS index
    embeddings = _embedder.encode(rows, convert_to_numpy=True)
    index = FAISS.from_embeddings(embeddings, rows)
    return index
