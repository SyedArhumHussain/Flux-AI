from voice_rag.rag.ingestion import ingest_documents
from voice_rag.rag.pipeline import RagPipeline


def test_ingest_documents_creates_default_pipeline(sample_doc_paths):
    report = ingest_documents(sample_doc_paths)
    assert report.documents_ingested == 4
    assert report.chunks_created > 0


def test_ingest_documents_uses_provided_pipeline_for_later_retrieval(sample_doc_paths):
    pipeline = RagPipeline()
    report = ingest_documents(sample_doc_paths, pipeline=pipeline)
    assert report.chunks_created == len(pipeline)

    results = pipeline.retrieve("latency budget", top_k=3)
    assert len(results) == 3
