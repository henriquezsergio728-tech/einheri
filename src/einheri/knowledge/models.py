from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

SearchMode = Literal["lexical", "vector", "hybrid"]


@dataclass(frozen=True)
class LoadedDocument:
    path: Path
    relative_path: str
    text: str
    media_type: str
    language: str | None
    content_hash: str
    size_bytes: int


@dataclass(frozen=True)
class TextChunk:
    ordinal: int
    text: str
    text_hash: str
    start_line: int | None
    end_line: int | None
    char_count: int


@dataclass(frozen=True)
class Collection:
    collection_id: str
    name: str
    description: str | None
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class SearchResult:
    chunk_id: str
    collection_id: str
    source_id: str
    document_id: str
    path: str
    display_name: str
    start_line: int | None
    end_line: int | None
    text: str
    score: float
    method: str
