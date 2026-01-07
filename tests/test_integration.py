import pytest
import os

from task.embeddings.text_processor import TextProcessor


class FakeEmbClient:
    def get_embeddings(self, inputs, dimensions=1536):
        # return a small fixed vector for each input index
        return {i: [0.1, 0.2, 0.3] for i in range(len(inputs))}


def test_ingest_and_search_integration():
    # Skip if Postgres isn't available on the expected port
    try:
        import psycopg2
        conn = psycopg2.connect(host='localhost', port=5433, database='vectordb', user='postgres', password='postgres', connect_timeout=2)
        conn.close()
    except Exception:
        pytest.skip("Postgres with pgvector not available on localhost:5433")

    file_path = os.path.join(os.path.dirname(__file__), '..', 'task', 'embeddings', 'microwave_manual.txt')
    file_path = os.path.normpath(file_path)

    db_config = {
        'host': 'localhost',
        'port': 5433,
        'database': 'vectordb',
        'user': 'postgres',
        'password': 'postgres'
    }

    emb_client = FakeEmbClient()
    processor = TextProcessor(emb_client, db_config=db_config)

    # Ingest (truncate first)
    inserted = processor.process_text_file(file_path, chunk_size=300, overlap=40, dimensions=3, truncate=True)

    assert inserted > 0

    results = processor.search('How to clean the glass tray', search_mode='cosine', top_k=5, min_score=1.0, dimensions=3)
    # We expect at least an empty list but not an exception
    assert isinstance(results, list)
