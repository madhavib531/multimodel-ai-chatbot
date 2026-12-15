import hashlib
import json
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = BASE_DIR / "documents"
VECTOR_STORE_DIR = BASE_DIR / "vector_store"
MANIFEST_FILE = VECTOR_STORE_DIR / "index_manifest.json"
EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_MAX_DISTANCE = float(os.getenv("RAG_MAX_DISTANCE", "0.75"))

_embedding_model = None
_client = None
_collection = None


def _get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        from sentence_transformers import SentenceTransformer

        try:
            _embedding_model = SentenceTransformer(
                EMBEDDING_MODEL_NAME,
                local_files_only=True,
            )
        except Exception:
            _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedding_model


def _get_collection():
    global _client, _collection
    if _collection is None:
        import chromadb

        _client = chromadb.PersistentClient(path=str(VECTOR_STORE_DIR))
        _collection = _client.get_or_create_collection(
            name="customer_support_multilingual",
            metadata={"hnsw:space": "cosine"}
        )
    return _collection


def load_documents():
    """Read non-empty text files from the knowledge-base folder."""
    if not DOCUMENTS_DIR.exists():
        return []

    documents = []
    for file_path in sorted(DOCUMENTS_DIR.glob("*.txt")):
        text = file_path.read_text(encoding="utf-8").strip()
        if text:
            documents.append({
                "filename": file_path.name,
                "text": text
            })
    return documents


def _compute_documents_hash(documents):
    hasher = hashlib.sha256()
    for doc in documents:
        hasher.update(doc["filename"].encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(doc["text"].encode("utf-8"))
        hasher.update(b"\x00")
    return hasher.hexdigest()


def _read_manifest_hash():
    if not MANIFEST_FILE.exists():
        return None
    try:
        data = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
        return data.get("documents_hash")
    except Exception:
        return None


def _write_manifest_hash(doc_hash):
    MANIFEST_FILE.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_FILE.write_text(
        json.dumps({"documents_hash": doc_hash}),
        encoding="utf-8"
    )


def split_into_chunks(text, chunk_size=120, overlap=20):
    """Split text into overlapping word chunks."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0.")

    words = text.split()
    step = chunk_size - overlap
    return [
        " ".join(words[start:start + chunk_size])
        for start in range(0, len(words), step)
        if words[start:start + chunk_size]
    ]


def _delete_stale_chunks(collection, valid_ids):
    if not (hasattr(collection, "get") and hasattr(collection, "delete")):
        return
    existing = collection.get()
    existing_ids = existing.get("ids") or []
    stale_ids = [cid for cid in existing_ids if cid not in valid_ids]
    if stale_ids:
        collection.delete(ids=stale_ids)


def _index_documents(documents, collection):
    ids = []
    texts = []
    metadatas = []

    for document in documents:
        for index, chunk in enumerate(split_into_chunks(document["text"])):
            ids.append(f'{document["filename"]}_{index}')
            texts.append(chunk)
            metadatas.append({
                "source": document["filename"],
                "chunk_index": index,
            })

    _delete_stale_chunks(collection, set(ids))

    if not texts:
        return 0

    embeddings = _get_embedding_model().encode(
        texts,
        normalize_embeddings=True
    ).tolist()
    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )
    _write_manifest_hash(_compute_documents_hash(documents))
    return len(texts)


def index_documents():
    """Index the knowledge-base documents and return the number of chunks."""
    documents = load_documents()
    collection = _get_collection()
    if not documents:
        _delete_stale_chunks(collection, set())
        _write_manifest_hash(_compute_documents_hash([]))
        return 0
    return _index_documents(documents, collection)


def _empty_results():
    return {"documents": [[]], "metadatas": [[]], "distances": [[]]}


def _filter_by_distance(results, max_distance):
    if max_distance is None:
        return results

    docs = (results.get("documents") or [[]])[0]
    metas = (results.get("metadatas") or [[]])[0]
    dists = (results.get("distances") or [[]])[0]

    filtered_docs = []
    filtered_metas = []
    filtered_dists = []

    for idx, doc in enumerate(docs):
        dist = dists[idx] if idx < len(dists) else None
        meta = metas[idx] if idx < len(metas) else {}
        if dist is None or dist <= max_distance:
            filtered_docs.append(doc)
            filtered_metas.append(meta)
            filtered_dists.append(dist)

    return {
        "documents": [filtered_docs],
        "metadatas": [filtered_metas],
        "distances": [filtered_dists],
    }


def retrieve_context(question, top_k=3, max_distance=DEFAULT_MAX_DISTANCE):
    """Retrieve relevant knowledge-base chunks for a question."""
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")
    if max_distance is not None and max_distance < 0:
        raise ValueError("max_distance must be non-negative.")

    documents = load_documents()
    collection = _get_collection()

    if not documents:
        if collection.count() > 0:
            _delete_stale_chunks(collection, set())
            _write_manifest_hash(_compute_documents_hash([]))
        return _empty_results()

    current_hash = _compute_documents_hash(documents)
    count = collection.count()
    manifest_hash = _read_manifest_hash()

    if count == 0 or (manifest_hash is not None and manifest_hash != current_hash):
        if _index_documents(documents, collection) == 0:
            return _empty_results()
        count = collection.count()
    elif manifest_hash is None and count > 0:
        _write_manifest_hash(current_hash)

    query_embedding = _get_embedding_model().encode(
        question,
        normalize_embeddings=True
    ).tolist()
    raw_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, count)
    )
    return _filter_by_distance(raw_results, max_distance)
