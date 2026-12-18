import os
import requests
import numpy as np

from typing import List


class OllamaEmbeddingEngine:

    def __init__(
        self,
        model=None,
        base_url=None,
        expected_dimensions=768,
        batch_size=32,
        timeout=180
    ):

        self.model = model or os.getenv(
            "EMBEDDING_MODEL",
            "nomic-embed-text"
        )

        self.base_url = (
            base_url or os.getenv(
                "OLLAMA_BASE_URL",
                "http://localhost:11434"
            )
        ).rstrip("/")

        self.expected_dimensions = expected_dimensions
        self.batch_size = batch_size
        self.timeout = timeout

        if self.batch_size <= 0:
            raise ValueError(
                "Batch size must be positive."
            )

        self.session = requests.Session()

    # ---------------------------------------
    # SEND EMBEDDING REQUEST TO OLLAMA
    # ---------------------------------------

    def _generate_batch(self, texts, prefix):

        prepared_texts = [
            prefix + text for text in texts
        ]

        try:

            response = self.session.post(
                f"{self.base_url}/api/embed",
                json={
                    "model": self.model,
                    "input": prepared_texts
                },
                timeout=self.timeout
            )

            response.raise_for_status()

            data = response.json()

        except requests.RequestException as error:

            raise RuntimeError(
                f"Ollama embedding request failed: {error}"
            ) from error

        embeddings = data.get("embeddings")

        if not isinstance(embeddings, list):
            raise RuntimeError(
                "Ollama response does not contain embeddings."
            )

        if len(embeddings) != len(texts):
            raise RuntimeError(
                "Number of embeddings does not match "
                "number of input texts."
            )

        vectors = np.asarray(
            embeddings,
            dtype=np.float32
        )

        if vectors.ndim != 2:
            raise RuntimeError(
                "Invalid embedding dimensions."
            )

        if vectors.shape[1] != self.expected_dimensions:
            raise RuntimeError(
                f"Expected {self.expected_dimensions} dimensions, "
                f"received {vectors.shape[1]}."
            )

        if not np.isfinite(vectors).all():
            raise RuntimeError(
                "Embedding contains invalid numerical values."
            )

        # Normalize vectors for cosine similarity.
        norms = np.linalg.norm(
            vectors,
            axis=1,
            keepdims=True
        )

        if np.any(norms == 0):
            raise RuntimeError(
                "Embedding contains a zero vector."
            )

        vectors = vectors / norms

        return np.ascontiguousarray(
            vectors,
            dtype=np.float32
        )

    # ---------------------------------------
    # GENERATE DOCUMENT EMBEDDINGS
    # ---------------------------------------

    def embed_documents(
        self,
        texts: List[str]
    ):

        if not texts:
            return np.empty(
                (0, self.expected_dimensions),
                dtype=np.float32
            )

        if any(
            not isinstance(text, str) or not text.strip()
            for text in texts
        ):
            raise ValueError(
                "All document texts must be non-empty strings."
            )

        all_vectors = []

        for start in range(
            0,
            len(texts),
            self.batch_size
        ):

            batch = texts[
                start:start + self.batch_size
            ]

            vectors = self._generate_batch(
                batch,
                prefix="search_document: "
            )

            all_vectors.append(vectors)

        return np.vstack(all_vectors)

    # ---------------------------------------
    # GENERATE USER QUERY EMBEDDING
    # ---------------------------------------

    def embed_query(self, question):

        if not isinstance(question, str) or not question.strip():
            raise ValueError(
                "Query must be a non-empty string."
            )

        vectors = self._generate_batch(
            [question],
            prefix="search_query: "
        )

        return vectors[0]

    # ---------------------------------------
    # CLOSE CONNECTION
    # ---------------------------------------

    def close(self):
        self.session.close()


if __name__ == "__main__":

    engine = OllamaEmbeddingEngine()

    try:

        documents = [
            "Retrieval-Augmented Generation combines "
            "information retrieval with language models.",

            "Embeddings represent text using numerical vectors.",

            "FAISS performs efficient vector similarity searches."
        ]

        print("\nGENERATING DOCUMENT EMBEDDINGS")

        document_vectors = engine.embed_documents(
            documents
        )

        print(
            "Document embedding shape:",
            document_vectors.shape
        )

        print(
            "First document vector:",
            document_vectors[0][:5]
        )

        print("\nGENERATING QUERY EMBEDDING")

        query_vector = engine.embed_query(
            "What is retrieval augmented generation?"
        )

        print(
            "Query embedding shape:",
            query_vector.shape
        )

        print(
            "Query vector:",
            query_vector[:5]
        )

        print("\nNORMALIZATION CHECK")

        print(
            "Document vector norm:",
            np.linalg.norm(document_vectors[0])
        )

        print(
            "Query vector norm:",
            np.linalg.norm(query_vector)
        )

        print("\nEMBEDDING ENGINE WORKING SUCCESSFULLY")

    finally:
        engine.close()
