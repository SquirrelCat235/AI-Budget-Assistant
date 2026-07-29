import os
import glob
import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from sentence_transformers import SentenceTransformer

# Initialize embedding model (lightweight)
_embedder = SentenceTransformer('all-MiniLM-L6-v2')

def build_knowledge_index(knowledge_dir: str = "knowledge"):
    """Build a FAISS index from markdown knowledge base files.

    Parameters
    ----------
    knowledge_dir: str
        Relative path to the folder containing .md knowledge files.
    """
    md_files = glob.glob(os.path.join(knowledge_dir, "*.md"))
    if not md_files:
        raise FileNotFoundError(f"No markdown files found in {knowledge_dir}")

    # Load all documents
    docs = []
    for file_path in md_files:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
            docs.append(content)

    # Split into manageable chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = []
    for doc in docs:
        chunks.extend(splitter.split_text(doc))

    # Compute embeddings and build FAISS index
    embeddings = _embedder.encode(chunks, convert_to_numpy=True)
    index = FAISS.from_embeddings(embeddings, chunks)
    return index, md_files

def _embedder_encode(texts):
    return _embedder.encode(texts, convert_to_numpy=True)
