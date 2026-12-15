
import re

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150

SENTENCE_PATTERN = re.compile(r'(?<=[.!؟؛!])\s+')

def split_sentences(text):
    sentences = SENTENCE_PATTERN.split(text.strip())
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def chunk_pages(pages):
    chunks = []

    for page in pages:
        sentences = split_sentences(page["text"])

        current_sentences = []
        current_length = 0

        for sentence in sentences:
            sentence_length = len(sentence)

            if current_sentences and current_length + sentence_length + 1 > CHUNK_SIZE:
                chunk_text = " ".join(current_sentences)

                chunks.append({
                    "text": chunk_text,
                    "file_name": page["file_name"],
                    "page": page["page"]
                })

                overlap_sentences = []
                overlap_length = 0

                for previous_sentence in reversed(current_sentences):
                    if overlap_length + len(previous_sentence) + 1 > CHUNK_OVERLAP:
                        break

                    overlap_sentences.insert(0, previous_sentence)
                    overlap_length += len(previous_sentence) + 1

                current_sentences = overlap_sentences
                current_length = overlap_length

            current_sentences.append(sentence)
            current_length += sentence_length + 1

        if current_sentences:
            chunks.append({
                "text": " ".join(current_sentences),
                "file_name": page["file_name"],
                "page": page["page"]
            })

    return chunks
