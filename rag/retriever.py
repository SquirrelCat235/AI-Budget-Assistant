import os
import pandas as pd
from typing import List, Tuple
from langchain_community.vectorstores import FAISS

# Local imports (relative to project root)
from rag.dataset_index import build_dataset_index
from rag.knowledge_index import build_knowledge_index

def get_dataset_index(df: pd.DataFrame, rebuild: bool = False) -> FAISS:
    """Return a FAISS index for the given dataframe.
    Cached in the Streamlit session_state under 'dataset_index'.
    Set `rebuild=True` to force rebuilding (e.g., after data upload)."""
    # The calling code should manage caching; this function just builds.
    return build_dataset_index(df)

def get_knowledge_index(rebuild: bool = False) -> Tuple[FAISS, List[str]]:
    """Return a FAISS index and list of source markdown files for the knowledge base.
    Cached in Streamlit session_state under 'knowledge_index'."""
    knowledge_dir = os.path.join(os.path.dirname(__file__), "..", "knowledge")
    knowledge_dir = os.path.abspath(knowledge_dir)
    return build_knowledge_index(knowledge_dir)

def search_faiss(index: FAISS, query: str, top_k: int = 3) -> List[str]:
    """Perform a similarity search on a FAISS index and return the top_k texts."""
    if not query:
        return []
    results = index.similarity_search(query, k=top_k)
    # `results` is a list of Document objects with .page_content
    return [doc.page_content for doc in results]

def retrieve_context(query: str, df: pd.DataFrame, mode: str = "auto", dataset_index: FAISS = None, knowledge_index: FAISS = None) -> Tuple[str, List[str]]:
    """Retrieve relevant context strings for a query.

    Parameters
    ----------
    query: str
        User question.
    df: pd.DataFrame
        Active financial dataframe.
    mode: str, optional
        "dataset", "knowledge", "both", or "auto" (default). In auto mode simple keyword heuristics decide.
    dataset_index: FAISS, optional
        Pre‑built index for the dataset.
    knowledge_index: FAISS, optional
        Pre‑built index for the knowledge base.

    Returns
    -------
    context: str
        Concatenated retrieved chunks.
    sources: list of str
        Human‑readable source descriptors.
    """
    if mode == "auto":
        # Very naive heuristic: if query contains finance‑concept keywords, use knowledge base
        knowledge_keywords = ["budget", "saving", "investment", "credit", "card", "emergency", "subscription"]
        if any(kw in query.lower() for kw in knowledge_keywords):
            mode = "knowledge"
        else:
            mode = "dataset"
    sources = []
    chunks = []
    if mode in ("dataset", "both") and dataset_index is not None:
        ds_chunks = search_faiss(dataset_index, query)
        chunks.extend(ds_chunks)
        sources.extend(["Dataset" for _ in ds_chunks])
    if mode in ("knowledge", "both") and knowledge_index is not None:
        kb_chunks = search_faiss(knowledge_index, query)
        chunks.extend(kb_chunks)
        sources.extend(["Knowledge Base" for _ in kb_chunks])
    context = "\n\n---\n\n".join(chunks)
    return context, sources
