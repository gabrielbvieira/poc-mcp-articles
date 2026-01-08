from django.db import models


class Document(models.Model):
    """
    Stores an uploaded document to be processed and indexed.
    """

    title = models.CharField(max_length=255)
    file = models.FileField(upload_to="documents/")
    content_type = models.CharField(max_length=100, blank=True, default="")
    status = models.CharField(max_length=50, default="uploaded")
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self) -> str:
        return f"{self.id} | {self.title} | {self.status}"

    class Meta:
        db_table = "document"
        ordering = ["-created_at"]


class Chunk(models.Model):
    """
    Stores an extracted chunk of text from a Document for later retrieval/indexing.
    """

    document = models.ForeignKey(
        Document,
        on_delete=models.CASCADE,
        related_name="chunks",
    )
    chunk_index = models.IntegerField()
    page = models.IntegerField(null=True, blank=True)
    text = models.TextField()

    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self) -> str:
        return f"{self.id} | doc={self.document_id} | idx={self.chunk_index} | page={self.page}"

    class Meta:
        db_table = "chunk"
        ordering = ["document_id", "chunk_index"]
        unique_together = ("document", "chunk_index", "page")
