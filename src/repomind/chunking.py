"""Text chunking with overlap and line-aware locators."""

from __future__ import annotations

from .models import Chunk, Section


def chunk_section(
    section: Section,
    *,
    source_id: str,
    source_name: str,
    path: str,
    chunk_chars: int = 1200,
    overlap: int = 200,
    line_numbers: bool = False,
) -> list[Chunk]:
    """Split one section into overlapping chunks.

    Splits on line boundaries where possible so code chunks stay readable.
    When ``line_numbers`` is set (source files), each chunk's locator records
    its line range, e.g. ``lines 41-78`` — that is what citations show.
    """
    text = section.text.strip("\n")
    if not text.strip():
        return []
    lines = text.split("\n")
    # (start_line_index, joined_text) windows
    windows: list[tuple[int, int, str]] = []
    start = 0
    while start < len(lines):
        size = 0
        end = start
        while end < len(lines) and (size + len(lines[end]) + 1 <= chunk_chars or end == start):
            size += len(lines[end]) + 1
            end += 1
            # A single very long line: hard-split it.
            if end == start + 1 and len(lines[start]) > chunk_chars * 2:
                break
        joined = "\n".join(lines[start:end])
        if len(joined) > chunk_chars * 2:  # one huge line / minified blob
            step = max(1, chunk_chars - overlap)
            for i in range(0, len(joined), step):
                windows.append((start, end, joined[i : i + chunk_chars]))
        else:
            windows.append((start, end, joined))
        if end >= len(lines):
            break
        # Step back so the next window overlaps by ~``overlap`` chars.
        back, acc = end, 0
        while back > start + 1 and acc < overlap:
            back -= 1
            acc += len(lines[back]) + 1
        start = max(back, start + 1)

    chunks: list[Chunk] = []
    for s, e, body in windows:
        if not body.strip():
            continue
        if line_numbers:
            locator = f"lines {s + 1}-{e}"
        else:
            locator = section.locator
        chunks.append(
            Chunk(
                text=body.strip(),
                source_id=source_id,
                source_name=source_name,
                path=path,
                locator=locator,
            )
        )
    return chunks


def chunk_sections(
    sections: list[Section],
    *,
    source_id: str,
    source_name: str,
    path: str,
    chunk_chars: int = 1200,
    overlap: int = 200,
    line_numbers: bool = False,
) -> list[Chunk]:
    out: list[Chunk] = []
    for section in sections:
        out.extend(
            chunk_section(
                section,
                source_id=source_id,
                source_name=source_name,
                path=path,
                chunk_chars=chunk_chars,
                overlap=overlap,
                line_numbers=line_numbers,
            )
        )
    return out
