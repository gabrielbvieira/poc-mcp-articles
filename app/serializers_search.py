from rest_framework import serializers


class SearchRequestSerializer(serializers.Serializer):
    """
    Serializer for search request.
    """

    query = serializers.CharField()
    top_k = serializers.IntegerField(
        required=False, default=5, min_value=1, max_value=20
    )


class SearchResultSerializer(serializers.Serializer):
    """
    Serializer for a single search result.
    """

    score = serializers.FloatField()
    chunk_id = serializers.IntegerField()
    document_id = serializers.IntegerField()
    document_title = serializers.CharField()
    page = serializers.IntegerField(allow_null=True)
    chunk_index = serializers.IntegerField()
    text = serializers.CharField()
