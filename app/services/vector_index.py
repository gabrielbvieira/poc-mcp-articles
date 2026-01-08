import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
from django.conf import settings
from sentence_transformers import SentenceTransformer

from app.models import Chunk

try:
    import faiss  # type: ignore
except Exception as exc:  # noqa: BLE001
    faiss = None  # type: ignore


@dataclass(frozen=True)
class SearchResult:
    """
    Represents a vector search result referencing a stored Chunk.
    """

    chunk_id: int
    score: float


class VectorIndexManager:
    """
    Builds and queries a FAISS vector index for Chunk embeddings.

    Storage:
        - faiss.index: binary FAISS index file
        - chunk_ids.json: list mapping FAISS row position -> chunk_id
    """

    INDEX_FILE = "faiss.index"
    IDS_FILE = "chunk_ids.json"

    def __init__(
        self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    ) -> None:
        """
        Initialize the vector index manager.

        Args:
            model_name (str): SentenceTransformer model name.
        """
        if faiss is None:
            raise RuntimeError(
                "FAISS is not available. Ensure 'faiss-cpu' is installed and importable."
            )

        self.model_name = model_name
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        """
        Lazy-load SentenceTransformer model.

        Returns:
            SentenceTransformer: Loaded model instance.
        """
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    @staticmethod
    def _index_dir() -> Path:
        """
        Get index directory path.

        Returns:
            Path: Directory where index files are stored.
        """
        return Path(settings.VECTOR_INDEX_DIR)

    def _index_path(self) -> Path:
        """
        Get FAISS index file path.

        Returns:
            Path: Path to faiss.index.
        """
        return self._index_dir() / self.INDEX_FILE

    def _ids_path(self) -> Path:
        """
        Get chunk ids mapping file path.

        Returns:
            Path: Path to chunk_ids.json.
        """
        return self._index_dir() / self.IDS_FILE

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        """
        L2-normalize vectors for cosine similarity using inner product.

        Args:
            vectors (np.ndarray): Shape (n, d).

        Returns:
            np.ndarray: Normalized vectors.
        """
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms

    def build_index(self) -> dict:
        """
        Build FAISS index from all chunks in the database.

        Returns:
            dict: Stats about the built index.
        """
        chunks = list(Chunk.objects.select_related("document").all().order_by("id"))
        if not chunks:
            return {"built": False, "reason": "No chunks found.", "num_chunks": 0}

        texts = [c.text for c in chunks]
        chunk_ids = [c.id for c in chunks]

        embeddings = self.model.encode(
            texts,
            batch_size=64,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=False,
        ).astype("float32")

        embeddings = self._normalize(embeddings)

        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        self._index_dir().mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self._index_path()))

        with open(self._ids_path(), "w", encoding="utf-8") as f:
            json.dump(chunk_ids, f)

        return {
            "built": True,
            "num_chunks": len(chunk_ids),
            "dim": dim,
            "index_path": str(self._index_path()),
            "ids_path": str(self._ids_path()),
        }

    def _load_index_and_ids(self):
        """
        Load FAISS index and chunk id mapping from disk.

        Returns:
            Tuple[index, List[int]]: FAISS index and chunk_ids list.

        Raises:
            FileNotFoundError: If index files do not exist.
        """
        if not self._index_path().exists() or not self._ids_path().exists():
            raise FileNotFoundError("Index not found. Run build_index first.")

        index = faiss.read_index(str(self._index_path()))
        with open(self._ids_path(), "r", encoding="utf-8") as f:
            chunk_ids = json.load(f)

        return index, chunk_ids

    def search(self, query: str, top_k: int = 5) -> List[SearchResult]:
        """
        Search the FAISS index for the most relevant chunks.

        Args:
            query (str): User query text.
            top_k (int): Number of results to return.

        Returns:
            List[SearchResult]: Top-k chunk matches with scores.
        """
        q = (query or "").strip()
        if not q:
            return []

        index, chunk_ids = self._load_index_and_ids()

        q_emb = self.model.encode(
            [q],
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=False,
        ).astype("float32")

        q_emb = self._normalize(q_emb)

        scores, ids = index.search(q_emb, top_k)
        results: List[SearchResult] = []

        for score, idx in zip(scores[0].tolist(), ids[0].tolist()):
            if idx < 0:
                continue
            results.append(
                SearchResult(chunk_id=int(chunk_ids[idx]), score=float(score))
            )

        return results
