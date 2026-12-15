import pytest

import rag.rag_pipeline as rag_pipeline


class InMemoryCollection:
    """Minimal Chroma-compatible in-memory collection for change-detection tests."""

    def __init__(self):
        self.records = {}

    def count(self):
        return len(self.records)

    def get(self):
        return {"ids": list(self.records.keys())}

    def delete(self, ids):
        for cid in ids:
            self.records.pop(cid, None)

    def upsert(self, ids, documents, embeddings, metadatas):
        for cid, doc, emb, meta in zip(ids, documents, embeddings, metadatas):
            self.records[cid] = {
                "document": doc,
                "embedding": emb,
                "metadata": meta,
            }

    def query(self, query_embeddings, n_results):
        items = list(self.records.values())[:n_results]
        # Give deterministic distances based on simple keyword overlap
        docs = [item["document"] for item in items]
        metas = [item["metadata"] for item in items]
        dists = [0.2 if "refund" in item["document"].lower() else 0.92 for item in items]
        return {
            "documents": [docs],
            "metadatas": [metas],
            "distances": [dists],
        }


class FakeEmbeddingModel:
    def encode(self, values, normalize_embeddings=True):
        if isinstance(values, str):
            return _Vec([1.0, 0.0])
        return _Vec([[1.0, 0.0] for _ in values])


class _Vec(list):
    def tolist(self):
        return list(self)


def test_relevance_threshold_filters_irrelevant_chunks(tmp_path, monkeypatch):
    (tmp_path / "refund.txt").write_text("Refund policy details.", encoding="utf-8")
    (tmp_path / "other.txt").write_text("Unrelated weather note.", encoding="utf-8")

    collection = InMemoryCollection()
    monkeypatch.setattr(rag_pipeline, "_collection", collection)
    monkeypatch.setattr(rag_pipeline, "DOCUMENTS_DIR", tmp_path)
    monkeypatch.setattr(rag_pipeline, "MANIFEST_FILE", tmp_path / "manifest.json")
    monkeypatch.setattr(rag_pipeline, "_get_embedding_model", lambda: FakeEmbeddingModel())

    # Relevant query (refund.txt has distance 0.2 <= 0.75; other.txt has 0.92 > 0.75)
    res = rag_pipeline.retrieve_context("refund", top_k=3, max_distance=0.75)
    assert res["documents"] == [["Refund policy details."]]
    assert res["metadatas"][0][0]["source"] == "refund.txt"
    assert res["distances"] == [[0.2]]

    # Strict threshold filters everything out
    empty_res = rag_pipeline.retrieve_context("refund", top_k=3, max_distance=0.1)
    assert empty_res == {"documents": [[]], "metadatas": [[]], "distances": [[]]}


def test_invalid_max_distance_raises():
    with pytest.raises(ValueError, match="non-negative"):
        rag_pipeline.retrieve_context("hello", max_distance=-0.1)


def test_document_addition_modification_and_deletion_reindexes_safely(tmp_path, monkeypatch):
    doc_a = tmp_path / "policy_a.txt"
    doc_a.write_text("Refund policy version 1.", encoding="utf-8")

    collection = InMemoryCollection()
    monkeypatch.setattr(rag_pipeline, "_collection", collection)
    monkeypatch.setattr(rag_pipeline, "DOCUMENTS_DIR", tmp_path)
    monkeypatch.setattr(rag_pipeline, "MANIFEST_FILE", tmp_path / "manifest.json")
    monkeypatch.setattr(rag_pipeline, "_get_embedding_model", lambda: FakeEmbeddingModel())

    # 1. Initial index
    res1 = rag_pipeline.retrieve_context("refund", max_distance=1.0)
    assert res1["documents"] == [["Refund policy version 1."]]
    assert set(collection.records.keys()) == {"policy_a.txt_0"}

    # 2. Modify document -> auto-reindexes without duplicates
    doc_a.write_text("Refund policy version 2.", encoding="utf-8")
    res2 = rag_pipeline.retrieve_context("refund", max_distance=1.0)
    assert res2["documents"] == [["Refund policy version 2."]]
    assert set(collection.records.keys()) == {"policy_a.txt_0"}

    # 3. Add second document -> both indexed
    doc_b = tmp_path / "shipping.txt"
    doc_b.write_text("Shipping refund info.", encoding="utf-8")
    rag_pipeline.retrieve_context("refund", max_distance=1.0)
    assert set(collection.records.keys()) == {"policy_a.txt_0", "shipping.txt_0"}

    # 4. Delete policy_a.txt -> stale chunk removed
    doc_a.unlink()
    rag_pipeline.retrieve_context("refund", max_distance=1.0)
    assert set(collection.records.keys()) == {"shipping.txt_0"}

    # 5. Delete all documents -> collection cleared, empty result
    doc_b.unlink()
    res_empty = rag_pipeline.retrieve_context("refund", max_distance=1.0)
    assert collection.count() == 0
    assert res_empty == {"documents": [[]], "metadatas": [[]], "distances": [[]]}


def test_sliding_window_history_trimming():
    # Test the exact trimming logic without executing Streamlit's top-level app script
    import ast
    from pathlib import Path

    source = Path("app.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    func_node = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "trim_conversation_history"
    )
    ns = {"MAX_HISTORY_MESSAGES": 12}
    exec(compile(ast.Module(body=[func_node], type_ignores=[]), "app.py", "exec"), ns)
    trim_fn = ns["trim_conversation_history"]

    messages = [
        {"role": "user", "content": f"msg-{i}"}
        if i % 2 == 0
        else {"role": "assistant", "content": f"msg-{i}", "sources": [{"source": "doc.txt"}]}
        for i in range(10)
    ]

    trimmed = trim_fn(messages, max_messages=4)
    assert len(trimmed) == 4
    assert [m["content"] for m in trimmed] == ["msg-6", "msg-7", "msg-8", "msg-9"]
    assert all("sources" not in m for m in trimmed)


def test_app_displays_rag_citations_in_expander(monkeypatch):
    from types import SimpleNamespace
    from streamlit.testing.v1 import AppTest
    import auth_ui
    import chat_history
    import openai

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(
        auth_ui,
        "require_authenticated_user",
        lambda: (object(), {"id": "user-1", "email": "test@example.com"}),
    )
    monkeypatch.setattr(chat_history, "get_conversations", lambda sb, uid: [])
    monkeypatch.setattr(
        chat_history,
        "create_conversation",
        lambda sb, uid, title: {"id": "conv-1", "title": title},
    )
    monkeypatch.setattr(chat_history, "save_message", lambda *args, **kwargs: {"id": "m1"})
    monkeypatch.setattr(
        rag_pipeline,
        "retrieve_context",
        lambda q, **kw: {
            "documents": [["Refund eligibility depends on order status."]],
            "metadatas": [[{"source": "customer_support.txt", "chunk_index": 0}]],
            "distances": [[0.25]],
        },
    )

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs):
            return iter([
                SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content="You can request a refund."))],
                    usage=None,
                )
            ])

    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)

    from pathlib import Path
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=15)
    at.run()
    assert not at.exception

    at.chat_input[0].set_value("What is the refund policy?").run()
    assert not at.exception

    expander_labels = [exp.label for exp in at.expander]
    assert "Sources" in expander_labels
    sources_exp = next(exp for exp in at.expander if exp.label == "Sources")
    rendered_markdown = "\n".join(md.value for md in sources_exp.markdown)
    assert "customer_support.txt" in rendered_markdown
    assert "0.75" in rendered_markdown

