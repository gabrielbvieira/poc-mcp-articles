from typing import List


class TextChunker:
    """
    Splits text into overlapping chunks.

    This is a simple character-based chunker to keep the POC lightweight.
    """

    @staticmethod
    def chunk_text(text: str, chunk_size: int = 1200, chunk_overlap: int = 200) -> List[str]:
        """
        Split text into chunks with overlap.

        Args:
            text (str): Input text.
            chunk_size (int): Maximum characters per chunk.
            chunk_overlap (int): Overlap in characters between consecutive chunks.

        Returns:
            List[str]: List of chunks.

        Raises:
            ValueError: If chunk_size is not positive or overlap is invalid.
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap must be >= 0")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be < chunk_size")

        cleaned = (text or "").strip()
        if not cleaned:
            return []

        chunks: List[str] = []
        start = 0
        step = chunk_size - chunk_overlap

        while start < len(cleaned):
            end = min(start + chunk_size, len(cleaned))
            chunk = cleaned[start:end].strip()
            if chunk:
                chunks.append(chunk)
            start += step

        return chunks
