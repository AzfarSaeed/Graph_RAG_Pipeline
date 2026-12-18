import os
import hashlib
import sqlite3

from pathlib import Path

import faiss
import numpy as np

from dotenv import load_dotenv


load_dotenv()


class FAISSVectorStore:

    def __init__(
        self,
        dimension=768,
        embedding_model=None,
        db_path=None,
        index_path=None
    ):

        self.dimension = dimension

        self.embedding_model = embedding_model or os.getenv(
            "EMBEDDING_MODEL",
            "nomic-embed-text"
        )

        self.db_path = Path(
            db_path or os.getenv(
                "DATABASE_PATH",
                "storage/rag.db"
            )
        )

        self.index_path = Path(
            index_path or os.getenv(
                "FAISS_INDEX_PATH",
                "storage/faiss.index"
            )
        )

        self.db_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.index_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.db = sqlite3.connect(
            str(self.db_path),
            timeout=30
        )

        self.db.row_factory = sqlite3.Row

        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.execute("PRAGMA journal_mode = WAL")
        self.db.execute("PRAGMA busy_timeout = 30000")

        self.index = None

        self.create_tables()
        self.rebuild_index()

    # ---------------------------------------
    # DATABASE SCHEMA
    # ---------------------------------------

    def create_tables(self):

        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS documents (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                filename TEXT NOT NULL,

                file_path TEXT NOT NULL,

                file_type TEXT NOT NULL,

                file_hash TEXT NOT NULL UNIQUE,

                embedding_model TEXT NOT NULL,

                embedding_dimension INTEGER NOT NULL,

                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS chunks (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                document_id INTEGER NOT NULL,

                chunk_index INTEGER NOT NULL,

                locator TEXT,

                start_char INTEGER,

                end_char INTEGER,

                content TEXT NOT NULL,

                embedding BLOB NOT NULL,

                embedding_dimension INTEGER NOT NULL,

                FOREIGN KEY(document_id)
                    REFERENCES documents(id)
                    ON DELETE CASCADE,

                UNIQUE(document_id, chunk_index)
            );

            CREATE INDEX IF NOT EXISTS
                idx_chunks_document_id
            ON chunks(document_id);
        """)

        self.db.commit()

    # ---------------------------------------
    # FILE HASHING
    # ---------------------------------------

    @staticmethod
    def calculate_file_hash(file_path):

        sha256 = hashlib.sha256()

        with open(file_path, "rb") as file:

            while True:

                block = file.read(1024 * 1024)

                if not block:
                    break

                sha256.update(block)

        return sha256.hexdigest()

    # ---------------------------------------
    # ADD DOCUMENT AND EMBEDDINGS
    # ---------------------------------------

    def add_document(
        self,
        document,
        chunks,
        vectors,
        *, after_insert=None, expected_hash=None
    ):

        if not chunks:
            raise ValueError(
                "Cannot store a document without chunks."
            )

        vectors = np.asarray(
            vectors,
            dtype=np.float32
        )

        if vectors.shape != (
            len(chunks),
            self.dimension
        ):

            raise ValueError(
                "Embedding matrix dimensions do not "
                "match the number of chunks."
            )

        if not np.isfinite(vectors).all():
            raise ValueError(
                "Embeddings contain invalid values."
            )

        # Normalize before storing.
        vectors = vectors.copy()

        norms = np.linalg.norm(
            vectors,
            axis=1,
            keepdims=True
        )

        if np.any(norms == 0):
            raise ValueError(
                "Zero-length embeddings detected."
            )

        vectors /= norms

        file_hash = self.calculate_file_hash(
            document.file_path
        )

        if expected_hash and file_hash != expected_hash:
            raise ValueError("File changed during ingestion. Retry.")

        existing = self.db.execute(
            """
            SELECT id, embedding_model
            FROM documents
            WHERE file_hash = ?
            """,
            (file_hash,)
        ).fetchone()

        if existing:

            if existing["embedding_model"] != self.embedding_model:
                raise ValueError(
                    "This file already exists with a "
                    "different embedding model. "
                    "Do not mix embedding spaces."
                )

            return {
                "status": "already_exists",
                "document_id": existing["id"],
                "filename": document.filename
            }

        try:

            with self.db:

                cursor = self.db.execute(
                    """
                    INSERT INTO documents (
                        filename,
                        file_path,
                        file_type,
                        file_hash,
                        embedding_model,
                        embedding_dimension
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        document.filename,
                        document.file_path,
                        document.file_type,
                        file_hash,
                        self.embedding_model,
                        self.dimension
                    )
                )

                document_id = cursor.lastrowid

                records = []

                for chunk, vector in zip(
                    chunks,
                    vectors
                ):

                    records.append((
                        document_id,
                        chunk.chunk_index,
                        chunk.locator,
                        chunk.start_char,
                        chunk.end_char,
                        chunk.text,
                        vector.tobytes(),
                        self.dimension
                    ))

                self.db.executemany(
                    """
                    INSERT INTO chunks (
                        document_id,
                        chunk_index,
                        locator,
                        start_char,
                        end_char,
                        content,
                        embedding,
                        embedding_dimension
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    records
                )

                if after_insert is not None:
                    after_insert(document_id)

        except Exception:
            raise

        # Rebuild index after successful database commit.
        self.rebuild_index()

        return {
            "status": "success",
            "document_id": document_id,
            "filename": document.filename,
            "chunks_stored": len(chunks)
        }

    # ---------------------------------------
    # REBUILD FAISS INDEX FROM SQLITE
    # ---------------------------------------

    def rebuild_index(self):

        rows = self.db.execute(
            """
            SELECT
                chunks.id,
                chunks.embedding,
                chunks.embedding_dimension,
                documents.embedding_model
            FROM chunks
            JOIN documents
                ON chunks.document_id = documents.id
            ORDER BY chunks.id
            """
        ).fetchall()

        if not rows:

            self.index = None

            if self.index_path.exists():
                self.index_path.unlink()

            return

        models = {
            row["embedding_model"]
            for row in rows
        }

        if models != {self.embedding_model}:
            raise ValueError(
                "Stored documents use incompatible embedding models."
            )

        vectors = []
        vector_ids = []

        for row in rows:

            if row["embedding_dimension"] != self.dimension:
                raise ValueError(
                    "Stored embedding dimension mismatch."
                )

            vector = np.frombuffer(
                row["embedding"],
                dtype=np.float32
            ).copy()

            if vector.size != self.dimension:
                raise ValueError(
                    "Corrupt embedding detected in SQLite."
                )

            vectors.append(vector)
            vector_ids.append(row["id"])

        matrix = np.vstack(vectors).astype(
            np.float32,
            copy=False
        )

        matrix = np.ascontiguousarray(matrix)

        ids = np.asarray(
            vector_ids,
            dtype=np.int64
        )

        index = faiss.IndexIDMap2(
            faiss.IndexFlatIP(self.dimension)
        )

        index.add_with_ids(
            matrix,
            ids
        )

        self.index = index

        # Write index to a temporary file first.
        temporary_path = Path(
            str(self.index_path) + ".tmp"
        )

        faiss.write_index(
            self.index,
            str(temporary_path)
        )

        # Atomic replacement of the previous index.
        os.replace(
            temporary_path,
            self.index_path
        )

    # ---------------------------------------
    # COSINE SIMILARITY SEARCH
    # ---------------------------------------

    def search(
        self,
        query_vector,
        top_k=5
    ):

        if top_k <= 0:
            raise ValueError(
                "top_k must be positive."
            )

        if self.index is None:
            return []

        query = np.asarray(
            query_vector,
            dtype=np.float32
        )

        if query.shape != (self.dimension,):
            raise ValueError(
                f"Expected query shape ({self.dimension},)."
            )

        if not np.isfinite(query).all():
            raise ValueError(
                "Query vector contains invalid values."
            )

        norm = np.linalg.norm(query)

        if norm == 0:
            raise ValueError(
                "Query vector cannot be zero."
            )

        query = query / norm

        query = np.ascontiguousarray(
            query.reshape(1, -1),
            dtype=np.float32
        )

        k = min(
            top_k,
            self.index.ntotal
        )

        scores, ids = self.index.search(
            query,
            k
        )

        results = []

        for score, chunk_id in zip(
            scores[0],
            ids[0]
        ):

            if chunk_id == -1:
                continue

            row = self.db.execute(
                """
                SELECT
                    chunks.id,
                    chunks.document_id,
                    chunks.chunk_index,
                    chunks.locator,
                    chunks.content,
                    documents.filename,
                    documents.file_type
                FROM chunks
                JOIN documents
                    ON chunks.document_id = documents.id
                WHERE chunks.id = ?
                """,
                (int(chunk_id),)
            ).fetchone()

            if row:

                results.append({

                    "chunk_id": row["id"],

                    "document_id": row["document_id"],

                    "filename": row["filename"],

                    "file_type": row["file_type"],

                    "chunk_index": row["chunk_index"],

                    "locator": row["locator"],

                    "content": row["content"],

                    "score": float(score)

                })

        return results

    # ---------------------------------------
    # LIST DOCUMENTS
    # ---------------------------------------

    def list_documents(self):

        rows = self.db.execute(
            """
            SELECT
                documents.id,
                documents.filename,
                documents.file_type,
                documents.created_at,
                COUNT(chunks.id) AS chunk_count
            FROM documents
            LEFT JOIN chunks
                ON documents.id = chunks.document_id
            GROUP BY documents.id
            ORDER BY documents.id
            """
        ).fetchall()

        return [
            dict(row)
            for row in rows
        ]

    # ---------------------------------------
    # DELETE DOCUMENT
    # ---------------------------------------

    def delete_document(self, document_id):

        with self.db:

            cursor = self.db.execute(
                """
                DELETE FROM documents
                WHERE id = ?
                """,
                (document_id,)
            )

        deleted = cursor.rowcount > 0

        if deleted:
            self.rebuild_index()

        return deleted

    # ---------------------------------------
    # CLOSE DATABASE
    # ---------------------------------------

    def close(self):

        if self.db:
            self.db.close()
            self.db = None
