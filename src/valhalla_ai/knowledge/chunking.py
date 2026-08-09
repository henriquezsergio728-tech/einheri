from __future__ import annotations

import hashlib

from valhalla_ai.knowledge.models import TextChunk


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def chunk_text(text: str, *, target_chars: int, overlap_chars: int) -> list[TextChunk]:
    clean = text.replace("\r\n", "\n").replace("\r", "\n")
    if not clean.strip():
        return []
    line_starts = _line_starts(clean)
    chunks: list[TextChunk] = []
    start = 0
    ordinal = 0
    length = len(clean)
    while start < length:
        end = min(length, start + target_chars)
        if end < length:
            paragraph_break = clean.rfind("\n\n", start + max(1, target_chars // 2), end)
            line_break = clean.rfind("\n", start + max(1, target_chars // 2), end)
            space_break = clean.rfind(" ", start + max(1, target_chars // 2), end)
            split_at = max(paragraph_break, line_break, space_break)
            if split_at > start:
                end = split_at + (2 if split_at == paragraph_break else 1)
        chunk = clean[start:end].strip()
        if chunk:
            start_line = _line_for_offset(line_starts, start)
            end_line = _line_for_offset(line_starts, max(start, end - 1))
            chunks.append(
                TextChunk(
                    ordinal=ordinal,
                    text=chunk,
                    text_hash=sha256_text(chunk),
                    start_line=start_line,
                    end_line=end_line,
                    char_count=len(chunk),
                )
            )
            ordinal += 1
        if end >= length:
            break
        next_start = max(0, end - overlap_chars)
        if next_start <= start:
            next_start = end
        start = next_start
    return chunks


def _line_starts(text: str) -> list[int]:
    starts = [0]
    for index, char in enumerate(text):
        if char == "\n" and index + 1 < len(text):
            starts.append(index + 1)
    return starts


def _line_for_offset(starts: list[int], offset: int) -> int:
    line = 1
    for index, start in enumerate(starts, start=1):
        if start > offset:
            break
        line = index
    return line
