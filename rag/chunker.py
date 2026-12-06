
def create_chunks(pages, chunk_size=900, overlap=150):
    """
    Split page text into overlapping character chunks.
    Preserve source document and page number.
    """
    if overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size.")

    chunks = []

    for page_data in pages:
        text = page_data["text"]
        start = 0

        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "source": page_data["source"],
                    "page": page_data["page"]
                })

            if end == len(text):
                break

            start = end - overlap

    return chunks
