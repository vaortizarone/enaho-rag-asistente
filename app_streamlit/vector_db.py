from __future__ import annotations

import re

import chromadb
from chromadb.config import Settings

from app_streamlit.config import DEFAULT_EMBEDDING_MODEL, VECTORSTORE_DIR, ensure_dirs
from app_streamlit.embeddings import get_embedding_model
from app_streamlit.ingest import Chunk, read_chunks


def collection_name(model_name: str, chunk_size: int = 800, overlap: int = 150) -> str:
    name = re.sub(r"[^a-zA-Z0-9_-]+", "_", model_name.split("/")[-1]).lower()
    return f"enaho_{name}_{chunk_size}_{overlap}"[:63]


def get_client() -> chromadb.PersistentClient:
    ensure_dirs()
    return chromadb.PersistentClient(
        path=str(VECTORSTORE_DIR),
        settings=Settings(anonymized_telemetry=False),
    )


def build_collection(
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    chunks: list[Chunk] | None = None,
    chunk_size: int = 800,
    overlap: int = 150,
    reset: bool = True,
):
    chunks = chunks or read_chunks()
    client = get_client()
    name = collection_name(model_name, chunk_size=chunk_size, overlap=overlap)
    if reset:
        try:
            client.delete_collection(name)
        except Exception:
            pass
    collection = client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})
    embedder = get_embedding_model(model_name)

    batch_size = 64
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        documents = [chunk.text for chunk in batch]
        embeddings = embedder.encode_documents(documents).tolist()
        collection.add(
            ids=[chunk.chunk_id for chunk in batch],
            documents=documents,
            embeddings=embeddings,
            metadatas=[
                {
                    "doc_id": chunk.doc_id,
                    "source": chunk.source,
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                }
                for chunk in batch
            ],
        )
    return collection


def get_collection(model_name: str = DEFAULT_EMBEDDING_MODEL, chunk_size: int = 800, overlap: int = 150):
    client = get_client()
    return client.get_collection(collection_name(model_name, chunk_size=chunk_size, overlap=overlap))


def semantic_search(
    query: str,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    top_k: int = 5,
    chunk_size: int = 800,
    overlap: int = 150,
) -> list[dict]:
    collection = get_collection(model_name, chunk_size=chunk_size, overlap=overlap)
    embedder = get_embedding_model(model_name)
    query_embedding = embedder.encode_query(query)
    result = collection.query(query_embeddings=[query_embedding], n_results=top_k)
    rows: list[dict] = []
    for idx, doc in enumerate(result.get("documents", [[]])[0]):
        metadata = result.get("metadatas", [[]])[0][idx]
        rows.append(
            {
                "id": result.get("ids", [[]])[0][idx],
                "text": doc,
                "distance": result.get("distances", [[]])[0][idx],
                "source": metadata.get("source"),
                "page_start": metadata.get("page_start"),
                "page_end": metadata.get("page_end"),
                "doc_id": metadata.get("doc_id"),
            }
        )
    return rows


if __name__ == "__main__":
    collection_ = build_collection(reset=True)
    print(f"Built collection with {collection_.count()} chunks")
