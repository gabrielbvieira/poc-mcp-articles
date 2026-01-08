from django.urls import path
from app.views import (
    AskView,
    DocumentUploadView,
    IndexIngestView,
    IndexBuildView,
    SearchView,
)

urlpatterns = [
    path("documents/upload/", DocumentUploadView.as_view(), name="documents-upload"),
    path("index/ingest/", IndexIngestView.as_view(), name="index-ingest"),
    path("index/build/", IndexBuildView.as_view(), name="index-build"),
    path("search/", SearchView.as_view(), name="search"),
    path("ask/", AskView.as_view(), name="ask"),
]
