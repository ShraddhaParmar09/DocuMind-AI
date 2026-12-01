"""MANUAL DATABASE-WRITING UTILITY: upserts into ./chroma_db/document_chunks."""

import chromadb
from chromadb.utils.embedding_functions import (
    SentenceTransformerEmbeddingFunction
)


# 1. Read the document
with open("data/sample_notes.txt", "r", encoding="utf-8") as file:
    content = file.read()

# 2. Create chunks
sentences = [s.strip() for s in content.split("\n") if s.strip()]

def create_chunks(sentences):
    chunks = []

    for i in range(0, len(sentences), 2):
        chunk = " ".join(sentences[i:i + 2])
        chunks.append(chunk)

    return chunks

chunks = create_chunks(sentences)

# 3. Create a persistent ChromaDB database
client = chromadb.PersistentClient(path="./chroma_db")

# 4. Configure the embedding model
embedding_function = SentenceTransformerEmbeddingFunction(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 5. Create or reuse a collection
collection = client.get_or_create_collection(
    name="document_chunks",
    embedding_function=embedding_function,
    metadata={"hnsw:space": "cosine"}
)

# 6. Store the chunks
collection.upsert(
    ids=[f"chunk_{i}" for i in range(len(chunks))],
    documents=chunks
)

print(f"Stored {len(chunks)} chunks.")

# 7. Search the database
query = input("\nAsk a question: ")

results = collection.query(
    query_texts=[query],
    n_results=min(3, len(chunks))
)


found_results = False

for document, distance in zip(
    results["documents"][0],
    results["distances"][0]
):
    similarity = 1 - distance

    if similarity >= 0.30:
        found_results = True
        print(f"\nSimilarity: {similarity:.4f}")
        print(document)

if not found_results:
    print("No relevant results found.")


