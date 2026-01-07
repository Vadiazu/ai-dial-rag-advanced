from enum import StrEnum
import os

import psycopg2
from psycopg2.extras import RealDictCursor

from task.embeddings.embeddings_client import DialEmbeddingsClient
from task.utils.text import chunk_text


class SearchMode(StrEnum):
    EUCLIDIAN_DISTANCE = "euclidean"  # Euclidean distance (<->)
    COSINE_DISTANCE = "cosine"  # Cosine distance (<=>)


class TextProcessor:
    """Processor for text documents that handles chunking, embedding, storing, and retrieval"""

    def __init__(self, embeddings_client: DialEmbeddingsClient, db_config: dict):
        self.embeddings_client = embeddings_client
        self.db_config = db_config

    def _get_connection(self):
        """Get database connection"""
        return psycopg2.connect(
            host=self.db_config['host'],
            port=self.db_config['port'],
            database=self.db_config['database'],
            user=self.db_config['user'],
            password=self.db_config['password']
        )

    def _truncate_table(self):
        """Truncate the `vectors` table."""
        conn = self._get_connection()
        try:
            with conn:
                with conn.cursor() as cur:
                    cur.execute("TRUNCATE TABLE vectors;")
        finally:
            if hasattr(conn, "close"):
                conn.close()

    def _save_chunk(self, cursor, document_name: str, text: str, embedding: list[float]):
        """Save a single text chunk with its embedding into DB.

        Embedding is saved as a string list and casted to `vector` on insert.
        """
        # Use pgvector literal format which expects brackets: [v1,v2,...]
        # Ensure embedding matches DB dimension (pgvector VECTOR(1536)). Pad with zeros if smaller.
        target_dim = 1536
        if len(embedding) < target_dim:
            embedding = embedding + [0.0] * (target_dim - len(embedding))
        elif len(embedding) > target_dim:
            raise ValueError(f"Embedding dimension {len(embedding)} exceeds target {target_dim}")

        emb_str = "[" + ",".join([str(x) for x in embedding]) + "]"
        # store only the base filename (and ensure it fits varchar(64) limit)
        doc_name = os.path.basename(document_name)[:64]
        cursor.execute(
            "INSERT INTO vectors (document_name, text, embedding) VALUES (%s, %s, %s::vector);",
            (doc_name, text, emb_str)
        )

    def process_text_file(self, file_name: str, chunk_size: int = 150, overlap: int = 40, dimensions: int = 1536, truncate: bool = False) -> int:
        """Process document: chunk -> embed -> save.

        Returns the number of chunks inserted.
        """
        if truncate:
            self._truncate_table()

        with open(file_name, "r", encoding="utf-8") as f:
            content = f.read()

        chunks = chunk_text(content, chunk_size, overlap)
        if not chunks:
            return 0

        embeddings = self.embeddings_client.get_embeddings(chunks, dimensions=dimensions)

        conn = self._get_connection()
        inserted = 0
        try:
            with conn:
                with conn.cursor() as cur:
                    for idx, chunk in enumerate(chunks):
                        emb = embeddings.get(idx)
                        if emb is None:
                            raise ValueError(f"Missing embedding for chunk index {idx}")
                        self._save_chunk(cur, file_name, chunk, emb)
                        inserted += 1
        finally:
            # Some test fakes may not implement close(); guard for that
            if hasattr(conn, "close"):
                conn.close()

        return inserted

    def search(self, request: str, search_mode: SearchMode = SearchMode.EUCLIDIAN_DISTANCE, top_k: int = 5, min_score: float = 0.5, dimensions: int = 1536) -> list[str]:
        """Search for relevant chunks given a request.

        Uses pgvector operators: `<->` for Euclidean and `<=>` for Cosine. Lower distance is more similar.
        Returns ordered list of text chunks.
        """
        if not request or request.strip() == "":
            return []

        embeddings = self.embeddings_client.get_embeddings([request], dimensions=dimensions)
        q_emb = embeddings.get(0)
        if q_emb is None:
            return []

        # Pad query embedding to match DB VECTOR(1536) if necessary
        target_dim = 1536
        if len(q_emb) < target_dim:
            q_emb = q_emb + [0.0] * (target_dim - len(q_emb))
        elif len(q_emb) > target_dim:
            raise ValueError(f"Query embedding dimension {len(q_emb)} exceeds target {target_dim}")

        emb_str = "[" + ",".join([str(x) for x in q_emb]) + "]"

        op = "<->" if search_mode == SearchMode.EUCLIDIAN_DISTANCE or (isinstance(search_mode, str) and search_mode == "euclidean") else "<=>"

        sql = f"SELECT text, (embedding {op} %s::vector) AS dist FROM vectors WHERE (embedding {op} %s::vector) < %s ORDER BY dist ASC LIMIT %s;"
        params = (emb_str, emb_str, min_score, top_k)

        conn = self._get_connection()
        try:
            with conn:
                with conn.cursor(cursor_factory=RealDictCursor) as cur:
                    cur.execute(sql, params)
                    rows = cur.fetchall()
        finally:
            if hasattr(conn, "close"):
                conn.close()

        return [row["text"] for row in rows]

