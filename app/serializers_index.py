from rest_framework import serializers


class IngestResponseSerializer(serializers.Serializer):
    """
    Serializer for ingest response payload.
    """

    processed_documents = serializers.IntegerField()
    created_chunks = serializers.IntegerField()
    skipped_documents = serializers.IntegerField()
    errors = serializers.ListField(child=serializers.CharField())
