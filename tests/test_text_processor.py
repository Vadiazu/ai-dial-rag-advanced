import os
import tempfile

from task.embeddings.text_processor import TextProcessor, SearchMode


class FakeCursor:
    def __init__(self):
        self.execs = []
        self._rows = []

    def execute(self, sql, params=None):
        self.execs.append((sql, params))

    def fetchall(self):
        return self._rows

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass


class FakeConn:
    def __init__(self):
        self.cursor_obj = FakeCursor()

    def cursor(self, *args, **kwargs):
        return self.cursor_obj

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass


class FakeEmbClient:
    def __init__(self, embeddings_map):
        self.embeddings_map = embeddings_map

    def get_embeddings(self, inputs, dimensions=1536):
        # Return embeddings for each index
        return {i: self.embeddings_map.get(i, [0.0]) for i in range(len(inputs))}


def test_process_text_file_inserts_chunks(monkeypatch, tmp_path):
    # create a temp text file
    file_path = tmp_path / "doc.txt"
    text = "This is a test document to chunk. It should create multiple chunks."
    file_path.write_text(text)

    fake_conn = FakeConn()
    monkeypatch.setattr(TextProcessor, "_get_connection", lambda self: fake_conn)

    # create fake embeddings (one embedding per chunk will be set by index)
    fake_embeddings = {0: [1.0, 2.0, 3.0], 1: [4.0, 5.0, 6.0], 2: [7.0, 8.0, 9.0]}
    emb_client = FakeEmbClient(fake_embeddings)

    processor = TextProcessor(emb_client, db_config={})

    inserted = processor.process_text_file(str(file_path), chunk_size=20, overlap=5, dimensions=3, truncate=True)

    assert inserted > 0
    # verify that the DB execute was called for inserts
    assert any("INSERT INTO vectors" in sql for sql, _ in fake_conn.cursor_obj.execs)


def test_search_returns_texts(monkeypatch):
    fake_conn = FakeConn()
    # Simulate DB returning two rows
    fake_conn.cursor_obj._rows = [{"text": "chunk1", "dist": 0.1}, {"text": "chunk2", "dist": 0.2}]

    monkeypatch.setattr(TextProcessor, "_get_connection", lambda self: fake_conn)

    # embed the request into 3-d vector
    class SimpleEmb:
        def get_embeddings(self, inputs, dimensions=1536):
            return {0: [1.0, 2.0, 3.0]}

    processor = TextProcessor(SimpleEmb(), db_config={})

    results = processor.search("hello", search_mode=SearchMode.EUCLIDIAN_DISTANCE, top_k=2, min_score=0.5, dimensions=3)

    assert results == ["chunk1", "chunk2"]
