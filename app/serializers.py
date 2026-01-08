from rest_framework import serializers
from app.models import Document


class DocumentSerializer(serializers.ModelSerializer):
    """
    Serializes Document instances for API usage.
    """

    class Meta:
        model = Document
        fields = ["id", "title", "file", "content_type", "status", "created_at"]
        read_only_fields = ["id", "content_type", "status", "created_at"]
