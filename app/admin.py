from django.contrib import admin

from app.models import Document, Chunk


@admin.register(Document)
class DocumentAdmin(admin.ModelAdmin):
    """
    Admin configuration for Document model.
    """

    list_display = (
        "id",
        "title",
        "content_type",
        "status",
        "created_at",
    )
    list_filter = ("status", "content_type")
    search_fields = ("title",)
    ordering = ("-created_at",)


@admin.register(Chunk)
class ChunkAdmin(admin.ModelAdmin):
    """
    Admin configuration for Chunk model.
    """

    list_display = ("id", "document", "chunk_index", "page", "created_at")
    list_filter = ("document",)
    search_fields = ("text", "document__title")
    ordering = ("document_id", "chunk_index")
