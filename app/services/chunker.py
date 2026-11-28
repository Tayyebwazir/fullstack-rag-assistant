import re

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _split_text_recursive(text: str, chunk_size: int) -> list[str]:
    """Splits text recursively along paragraph, newline, sentence, and word boundaries."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    # Try separators from coarsest to finest: paragraph -> newline -> sentence -> space
    separators: list[str | re.Pattern[str]] = ["\n\n", "\n", _SENTENCE_SPLIT_RE, " "]
    for sep in separators:
        parts = sep.split(text) if isinstance(sep, re.Pattern) else text.split(sep)
        parts = [p.strip() for p in parts if p and p.strip()]
        if len(parts) <= 1:
            continue

        joiner = " " if isinstance(sep, re.Pattern) or sep == " " else sep
        merged: list[str] = []
        current = ""

        for part in parts:
            if len(part) > chunk_size:
                if current:
                    merged.append(current)
                    current = ""
                merged.extend(_split_text_recursive(part, chunk_size))
                continue

            candidate = f"{current}{joiner}{part}" if current else part
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    merged.append(current)
                current = part

        if current:
            merged.append(current)
        if merged:
            return merged

    # Hard fallback if a single unbroken token exceeds chunk_size
    return [text[i : i + chunk_size].strip() for i in range(0, len(text), chunk_size) if text[i : i + chunk_size].strip()]


def _apply_overlap(segments: list[str], chunk_size: int, overlap: int) -> list[str]:
    """Prepends up to `overlap` trailing characters (snapped to word boundary) from the previous segment."""
    if overlap <= 0 or len(segments) <= 1:
        return segments

    result = [segments[0]]
    for seg in segments[1:]:
        prev = result[-1]
        tail = prev[-overlap:]
        # Snap to word boundary if possible so we don't start mid-word
        space_idx = tail.find(" ")
        if 0 < space_idx < len(tail) - 1:
            tail = tail[space_idx + 1 :].strip()
        else:
            tail = tail.strip()

        if tail and len(tail) + 1 + len(seg) <= chunk_size:
            result.append(f"{tail} {seg}")
        else:
            result.append(seg)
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
        segments = _split_text_recursive(text, chunk_size=chunk_size)
        overlapped = _apply_overlap(segments, chunk_size=chunk_size, overlap=overlap)
        for content in overlapped:
            if content:
                chunks.append({
                    "content": content,
                    "page": page_number,
                })
    return chunks
