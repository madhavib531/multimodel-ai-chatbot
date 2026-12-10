
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

# Project paths
BASE_DIR = Path(__file__).parent
DOCUMENTS_DIR = BASE_DIR / "documents"
VECTOR_STORE_DIR = BASE_DIR / "vector_store"

# Load embedding model
print("Loading embedding model...")
embedding_model = SentenceTransformer(
    "paraphrase-multilingual-MiniLM-L12-v2"
)

# Create ChromaDB persistent client
client = chromadb.PersistentClient(
    path=str(VECTOR_STORE_DIR)
)

# Create or access collection
collection = client.get_or_create_collection(
    name="customer_support_multilingual",
    metadata={"hnsw:space": "cosine"}
)


def load_documents():
    """Read text files from the documents folder."""
    documents = []

    for file_path in DOCUMENTS_DIR.glob("*.txt"):
        text = file_path.read_text(encoding="utf-8")
        documents.append({
            "filename": file_path.name,
            "text": text
        })

    return documents


def split_into_chunks(text, chunk_size=120, overlap=20):
    """Split text into smaller overlapping chunks."""
    words = text.split()
    chunks = []

    for start in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[start:start + chunk_size])

        if chunk:
            chunks.append(chunk)

    return chunks


def index_documents():
    """Convert document chunks into embeddings and store them."""
    documents = load_documents()

    if not documents:
        print("No documents found.")
        return

    ids = []
    texts = []
    metadatas = []

    for document in documents:
        chunks = split_into_chunks(document["text"])

        for index, chunk in enumerate(chunks):
            ids.append(f'{document["filename"]}_{index}')
            texts.append(chunk)
            metadatas.append({
                "source": document["filename"]
            })

    embeddings = embedding_model.encode(
        texts,
        normalize_embeddings=True
    ).tolist()

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print(f"Successfully indexed {len(texts)} chunks.")


def retrieve_context(question, top_k=3):
    """Retrieve relevant document chunks for a question."""
    query_embedding = embedding_model.encode(
        question,
        normalize_embeddings=True
    ).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count())
    )

    return results
