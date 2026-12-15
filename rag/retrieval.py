import faiss

from rag.embeddings import embed_texts


def retrieve_chunks(question, chunks, api_key, top_k=5):
    if not chunks:
        raise ValueError("هیچ متنی برای بازیابی وجود ندارد.")

    document_vectors = embed_texts(
        [chunk["text"] for chunk in chunks],
        api_key,
        "RETRIEVAL_DOCUMENT"
    )

    index = faiss.IndexFlatIP(
        document_vectors.shape[1]
    )

    index.add(document_vectors)

    query_vector = embed_texts(
        [question],
        api_key,
        "RETRIEVAL_QUERY"
    )

    scores, indices = index.search(
        query_vector,
        min(top_k, len(chunks))
    )

    results = []

    for rank, (score, chunk_index) in enumerate(
        zip(scores[0], indices[0]),
        start=1
    ):
        if chunk_index < 0:
            continue

        chunk = chunks[int(chunk_index)]

        results.append({
            "text": chunk["text"],
            "file_name": chunk["file_name"],
            "page": chunk["page"],
            "similarity": round(float(score) * 100, 1),
            "rank": rank
        })

    return results