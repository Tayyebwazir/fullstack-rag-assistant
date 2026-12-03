import re

_SEPARATORS = (
    re.compile(r"(?:\r?\n){2,}"),
    re.compile(r"\r?\n"),
    re.compile(r"(?<=[.!?])\s+"),
    re.compile(r"\s+"),
)


def _split_text_recursive(text: str, chunk_size: int) -> list[str]:
    """Splits text recursively along paragraph, newline, sentence, and word boundaries."""
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    # Try separators from coarsest to finest: paragraph -> newline -> sentence -> space
    for separator in _SEPARATORS:
        # Keep each separator with the text that follows it.
        boundaries = [0, *(match.start() for match in separator.finditer(text) if match.start()), len(text)]
        if len(boundaries) == 2:
            continue
        merged: list[str] = []
        current = ""

        for start, end in zip(boundaries, boundaries[1:]):
            part = text[start:end]
            if len(part) > chunk_size:
                if current:
                    merged.append(current)
                    current = ""
                merged.extend(_split_text_recursive(part, chunk_size))
                continue

            if len(current) + len(part) <= chunk_size:
                current += part
            else:
                if current:
                    merged.append(current)
                current = part

        if current:
            merged.append(current)
        if merged:
            compacted = [merged[0]]
            for segment in merged[1:]:
                if len(compacted[-1]) + len(segment) <= chunk_size:
                    compacted[-1] += segment
                else:
                    compacted.append(segment)
            return compacted

    # Hard fallback when there is no usable separator.
    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


def _apply_overlap(segments: list[str], chunk_size: int, overlap: int) -> list[str]:
    """Reuse exactly `overlap` characters and budget the rest for new text."""
    if overlap <= 0 or len(segments) <= 1:
        return segments

    text = "".join(segments)
    # A short first paragraph may need more text before it can supply a full overlap.
    first_end = max(len(segments[0]), overlap + 1)
    result = [text[:first_end]]
    for fresh in _split_text_recursive(text[first_end:], chunk_size - overlap):
        result.append(result[-1][-overlap:] + fresh)
    return result


def chunk_pages(
    pages: list[dict],
    chunk_size: int = 500,
    overlap: int = 100,
    strategy: str = "fixed",
) -> list[dict]:
    """Splits page dicts into chunks using either 'fixed' (baseline) or 'recursive' sentence-aware splitting."""
    if chunk_size <= 0:
        raise ValueError("Chunk size must be postive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be >= 0 and < chunk_size")

    mode = (strategy or "fixed").strip().lower()
    if mode not in ("fixed", "recursive"):
        raise ValueError(f"Unsupported chunking strategy '{strategy}'. Expected 'fixed' or 'recursive'.")

    chunks = []
    if mode == "fixed":
        step = chunk_size - overlap
        for page_data in pages:
            text = page_data["text"]
            page_number = page_data["page"]

            for start in range(0, len(text), step):
                content = text[start : start + chunk_size].strip()
                if content:
                    chunks.append({
                        "content": content,
                        "page": page_number,
                    })
                    if start + chunk_size >= len(text):
                        break
        return chunks

    for page_data in pages:
        text = page_data["text"]
        page_number = page_data["page"]
        segments = _split_text_recursive(text.strip(), chunk_size=chunk_size)
        overlapped = _apply_overlap(segments, chunk_size=chunk_size, overlap=overlap)
        for content in overlapped:
            if content:
                chunks.append({
                    "content": content,
                    "page": page_number,
                })
    return chunks
