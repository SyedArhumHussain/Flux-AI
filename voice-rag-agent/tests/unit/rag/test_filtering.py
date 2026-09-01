from voice_rag.rag.filtering import matches_filter
from voice_rag.rag.types import Chunk


def _chunk(**overrides) -> Chunk:
    defaults = dict(
        id="c1",
        document_id="d1",
        source="doc.md",
        text="hello world",
        chunk_index=0,
        token_count=2,
        char_start=0,
        char_end=11,
        heading_path=["Intro", "Details"],
        metadata={"format": "md"},
    )
    defaults.update(overrides)
    return Chunk(**defaults)


def test_no_filter_always_matches():
    assert matches_filter(_chunk(), None) is True


def test_dict_filter_matches_top_level_source():
    chunk = _chunk(source="a.md")
    assert matches_filter(chunk, {"source": "a.md"}) is True
    assert matches_filter(chunk, {"source": "b.md"}) is False


def test_dict_filter_matches_metadata_key():
    chunk = _chunk(metadata={"format": "pdf"})
    assert matches_filter(chunk, {"format": "pdf"}) is True
    assert matches_filter(chunk, {"format": "md"}) is False


def test_dict_filter_list_field_matches_via_membership():
    chunk = _chunk(heading_path=["Intro", "Details"])
    assert matches_filter(chunk, {"heading_path": "Details"}) is True
    assert matches_filter(chunk, {"heading_path": "Nope"}) is False


def test_dict_filter_missing_key_never_matches():
    chunk = _chunk(metadata={})
    assert matches_filter(chunk, {"nonexistent_key": "x"}) is False


def test_dict_filter_multiple_keys_are_and_ed():
    chunk = _chunk(source="a.md", metadata={"format": "md"})
    assert matches_filter(chunk, {"source": "a.md", "format": "md"}) is True
    assert matches_filter(chunk, {"source": "a.md", "format": "pdf"}) is False


def test_callable_filter():
    chunk = _chunk(source="a.md")
    assert matches_filter(chunk, lambda c: c.source.endswith(".md")) is True
    assert matches_filter(chunk, lambda c: c.source.endswith(".pdf")) is False
