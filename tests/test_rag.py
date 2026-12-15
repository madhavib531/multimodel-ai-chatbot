import rag.rag_pipeline as rag_pipeline


class FakeEmbeddingModel:
    def encode(self, values, normalize_embeddings):
        assert normalize_embeddings is True
        if isinstance(values, str):
            return FakeVectors([1.0, 0.0])
        return FakeVectors([[1.0, 0.0] for _ in values])


class FakeVectors(list):
    def tolist(self):
        return list(self)


class FakeCollection:
    def __init__(self):
        self.documents = []
        self.upserts = 0

    def count(self):
        return len(self.documents)

    def upsert(self, ids, documents, embeddings, metadatas):
        self.documents = documents
        self.upserts += 1

    def query(self, query_embeddings, n_results):
        return {
            "documents": [self.documents[:n_results]],
            "metadatas": [[{"source": "support.txt"}] * n_results],
            "distances": [[0.1] * n_results]
        }


def test_empty_knowledge_base_does_not_initialize_embedding_model(
    tmp_path,
    monkeypatch
):
    collection = FakeCollection()
    monkeypatch.setattr(rag_pipeline, "_collection", collection)
    monkeypatch.setattr(rag_pipeline, "DOCUMENTS_DIR", tmp_path)
    monkeypatch.setattr(
        rag_pipeline,
        "_get_embedding_model",
        lambda: (_ for _ in ()).throw(AssertionError("model should stay unloaded"))
    )

    assert rag_pipeline.retrieve_context("Where is my order?") == {
        "documents": [[]],
        "metadatas": [[]],
        "distances": [[]]
    }


def test_retrieval_indexes_documents_lazily(tmp_path, monkeypatch):
    (tmp_path / "support.txt").write_text(
        "Orders can be tracked from the My Orders page.",
        encoding="utf-8"
    )
    collection = FakeCollection()
    monkeypatch.setattr(rag_pipeline, "_collection", collection)
    monkeypatch.setattr(rag_pipeline, "DOCUMENTS_DIR", tmp_path)
    monkeypatch.setattr(
        rag_pipeline,
        "_get_embedding_model",
        lambda: FakeEmbeddingModel()
    )

    results = rag_pipeline.retrieve_context("How can I track my order?", top_k=2)

    assert results["documents"] == [[
        "Orders can be tracked from the My Orders page."
    ]]
    assert collection.upserts == 1
    assert results["distances"] == [[0.1]]


def test_rejects_invalid_chunk_settings():
    try:
        rag_pipeline.split_into_chunks("some text", chunk_size=2, overlap=2)
    except ValueError as error:
        assert "chunk_size" in str(error)
    else:
        raise AssertionError("Invalid overlap should be rejected.")
