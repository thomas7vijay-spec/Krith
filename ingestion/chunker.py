
def chunk_documents(
    documents: list[dict],
    chunk_size: int = 500,
    overlap: int = 100,
) -> list[dict]:
    """
    Split extracted documents into overlapping chunks.

    Prefers natural text boundaries while preserving source metadata
    and accurate character offsets into the original text.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be non-negative and smaller than chunk_size."
        )

    chunks = []

    for document in documents:
        text = document["text"]
        start = 0

        while start < len(text):
            end = min(start + chunk_size, len(text))

            # Prefer natural boundaries when the chunk is not at EOF.
            if end < len(text):
                search_start = start + chunk_size // 2
                window = text[search_start:end]

                boundary = window.rfind("\n\n")

                if boundary == -1:
                    boundary = max(
                        window.rfind(". "),
                        window.rfind("? "),
                        window.rfind("! "),
                    )

                if boundary == -1:
                    boundary = window.rfind("\n")

                if boundary != -1:
                    end = search_start + boundary + 1

            # Calculate exact offsets after removing surrounding whitespace.
            raw_chunk = text[start:end]

            leading_whitespace = (
                len(raw_chunk) - len(raw_chunk.lstrip())
            )
            trailing_whitespace = (
                len(raw_chunk) - len(raw_chunk.rstrip())
            )

            actual_start = start + leading_whitespace
            actual_end = end - trailing_whitespace

            chunk_text = text[actual_start:actual_end]

            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "metadata": {
                        **document["metadata"],
                        "chunk_start": actual_start,
                        "chunk_end": actual_end,
                    },
                })

            if end >= len(text):
                break

            # Calculate the next overlapping chunk position.
            next_start = max(start + 1, end - overlap)

            # Avoid starting inside a word.
            while (
                next_start < end
                and next_start > 0
                and text[next_start - 1].isalnum()
                and text[next_start].isalnum()
            ):
                next_start += 1

            start = next_start

    return chunks
