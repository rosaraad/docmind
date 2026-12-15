import faiss
import numpy as np

from google import genai
from google.genai import types

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSION = 768


def embed_texts(texts, api_key, task_type):
    if not texts:
        return np.empty(
            (0, EMBEDDING_DIMENSION),
            dtype="float32"
        )

    client = genai.Client(api_key=api_key)

    vectors = []

    for start in range(0, len(texts), 16):
        batch = texts[start:start + 16]

        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=EMBEDDING_DIMENSION
            )
        )

        vectors.extend(
            item.values
            for item in response.embeddings
        )

    matrix = np.asarray(vectors, dtype="float32")

    faiss.normalize_L2(matrix)

    return matrix