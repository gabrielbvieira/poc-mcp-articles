from typing import List
from django.core.files.base import ContentFile

from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from rest_framework.parsers import MultiPartParser, FormParser

from app.serializers import DocumentSerializer
from app.serializers_index import IngestResponseSerializer
from app.models import Document, Chunk
from app.serializers_search import (
    SearchRequestSerializer,
    SearchResultSerializer,
)
from app.services.llm_answer_ollama import OllamaAnswerService
from app.services.serializers_ask import AskRequestSerializer, AskResponseSerializer
from app.services.text_extraction import DocumentTextExtractor
from app.services.chunking import TextChunker
from app.services.vector_index import VectorIndexManager


class DocumentUploadView(APIView):
    """
    Upload one or multiple documents to be later processed and indexed.

    Supported inputs:
        - multipart/form-data (file upload: .txt, .pdf, etc.)
        - text/plain (raw text in request body) [handled manually]
    """

    parser_classes = [MultiPartParser, FormParser]

    def post(self, request):
        created = []

        # -------------------------------------------------
        # Case 1: multipart/form-data (files)
        # -------------------------------------------------
        files = request.FILES.getlist("files")
        if files:
            for f in files:
                title = request.data.get("title") or f.name
                doc = Document.objects.create(
                    title=title,
                    file=f,
                    content_type=getattr(f, "content_type", "") or "",
                    status="uploaded",
                )
                created.append(doc)

            serializer = DocumentSerializer(created, many=True)
            return Response(serializer.data, status=status.HTTP_201_CREATED)

        # -------------------------------------------------
        # Case 2: text/plain (raw text) - no parser needed
        # -------------------------------------------------
        content_type = (request.content_type or "").split(";")[0].strip().lower()
        if content_type == "text/plain":
            raw_text = request.body.decode("utf-8", errors="replace").strip()
            if not raw_text:
                return Response(
                    {"detail": "Empty text/plain body."},
                    status=status.HTTP_400_BAD_REQUEST,
                )

            title = request.query_params.get("title", "raw_text.txt")
            content_file = ContentFile(raw_text.encode("utf-8"), name=title)

            doc = Document.objects.create(
                title=title,
                file=content_file,
                content_type="text/plain",
                status="uploaded",
            )
            serializer = DocumentSerializer([doc], many=True)
            return Response(serializer.data, status=status.HTTP_201_CREATED)

        # -------------------------------------------------
        # Unsupported
        # -------------------------------------------------
        return Response(
            {
                "detail": "Unsupported request format. Use multipart with 'files' or text/plain."
            },
            status=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
        )


class IndexIngestView(APIView):
    """
    Ingest uploaded documents: extract text and create chunks.
    """

    def post(self, request):
        """
        Process documents with status='uploaded'.

        Query params:
            - limit (int, optional): limit how many documents to process.

        Returns:
            JSON with counts and any errors.
        """
        limit_raw = request.query_params.get("limit")
        limit = int(limit_raw) if limit_raw else None

        qs = Document.objects.filter(status="uploaded").order_by("created_at")
        if limit is not None:
            qs = qs[:limit]

        processed_documents = 0
        created_chunks = 0
        skipped_documents = 0
        errors: List[str] = []

        for doc in qs:
            try:
                # Clear previous chunks for idempotency if re-processing
                Chunk.objects.filter(document=doc).delete()

                extracted_pages = DocumentTextExtractor.extract(doc)

                doc_chunk_index = 0
                for page_item in extracted_pages:
                    page_text = (page_item.text or "").strip()
                    if not page_text:
                        continue

                    chunks = TextChunker.chunk_text(
                        page_text, chunk_size=1200, chunk_overlap=200
                    )
                    for c in chunks:
                        Chunk.objects.create(
                            document=doc,
                            chunk_index=doc_chunk_index,
                            page=page_item.page,
                            text=c,
                        )
                        doc_chunk_index += 1
                        created_chunks += 1

                doc.status = "processed"
                doc.save(update_fields=["status"])
                processed_documents += 1

            except Exception as exc:  # noqa: BLE001
                skipped_documents += 1
                errors.append(
                    f"doc_id={doc.id} title={doc.title} error={type(exc).__name__}: {exc}"
                )

        payload = {
            "processed_documents": processed_documents,
            "created_chunks": created_chunks,
            "skipped_documents": skipped_documents,
            "errors": errors,
        }

        serializer = IngestResponseSerializer(data=payload)
        serializer.is_valid(raise_exception=True)
        return Response(serializer.validated_data, status=status.HTTP_200_OK)


class IndexBuildView(APIView):
    """
    Build FAISS index from stored chunks.
    """

    def post(self, request):
        manager = VectorIndexManager()
        stats = manager.build_index()
        return Response(stats, status=status.HTTP_200_OK)


class SearchView(APIView):
    """
    Search chunks using FAISS vector similarity.
    """

    def post(self, request):
        req = SearchRequestSerializer(data=request.data)
        req.is_valid(raise_exception=True)

        query = req.validated_data["query"]
        top_k = req.validated_data["top_k"]

        manager = VectorIndexManager()
        results = manager.search(query=query, top_k=top_k)

        # Fetch chunk data preserving the FAISS order
        chunk_map = {
            c.id: c
            for c in Chunk.objects.select_related("document").filter(
                id__in=[r.chunk_id for r in results]
            )
        }

        payload = []
        for r in results:
            c = chunk_map.get(r.chunk_id)
            if not c:
                continue

            payload.append(
                {
                    "score": r.score,
                    "chunk_id": c.id,
                    "document_id": c.document_id,
                    "document_title": c.document.title,
                    "page": c.page,
                    "chunk_index": c.chunk_index,
                    "text": c.text,
                }
            )

        out = SearchResultSerializer(payload, many=True)
        return Response(out.data, status=status.HTTP_200_OK)


class AskView(APIView):
    """
    Minimal grounded QA: search -> Ollama answer.
    """

    def post(self, request):
        req = AskRequestSerializer(data=request.data)
        req.is_valid(raise_exception=True)

        query = req.validated_data["query"]
        top_k = req.validated_data["top_k"]

        manager = VectorIndexManager()
        results = manager.search(query=query, top_k=top_k)

        chunk_ids = [r.chunk_id for r in results]
        chunks = list(Chunk.objects.select_related("document").filter(id__in=chunk_ids))
        chunk_map = {c.id: c for c in chunks}

        contexts = []
        for r in results:
            c = chunk_map.get(r.chunk_id)
            if not c:
                continue
            contexts.append(
                {
                    "score": r.score,
                    "chunk_id": c.id,
                    "document_id": c.document_id,
                    "document_title": c.document.title,
                    "page": c.page,
                    "chunk_index": c.chunk_index,
                    "text": c.text,
                }
            )

        llm = OllamaAnswerService()
        answer = llm.answer_from_context(query=query, contexts=contexts)

        payload = {"answer": answer, "sources": contexts}
        out = AskResponseSerializer(data=payload)
        out.is_valid(raise_exception=True)
        return Response(out.validated_data, status=status.HTTP_200_OK)
