
from rag_pipeline import create_chunks

sample_paragraphs = [
    "RAG stands for Retrieval-Augmented Generation. "
    "It retrieves relevant information before generating an answer.",

    "Embeddings are numerical representations of text. "
    "They convert text into vectors.",

    "A vector database stores embeddings and helps retrieve "
    "semantically similar information."
]

chunks = create_chunks(
    sample_paragraphs,
    chunk_size=200,
    overlap=30
)

print("\n========== CHUNKING TEST ==========\n")

for index, chunk in enumerate(chunks):
    print(f"\nChunk {index + 1}")
    print("Characters:", len(chunk))
    print("Content:", chunk)
    print("----------------------------------")

assert all(len(chunk) <= 200 for chunk in chunks)

print("\nSUCCESS: All chunks are within the size limit!")
