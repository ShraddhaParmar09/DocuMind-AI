"""DESTRUCTIVE LEGACY UTILITY: deletes and recreates ./chroma_db/document_chunks."""

import chromadb
import ollama
from chromadb.utils.embedding_functions import (
    SentenceTransformerEmbeddingFunction
)


file_path = input("Enter document path (for example, data/python_notes.txt): ").strip()

try: 
    with open(file_path, "r", encoding="utf-8") as file:
        content = file.read()
except FileNotFoundError:
    print(f"File not found: {file_path}")
    raise SystemExit

if content.strip() == "":
    print(f"The file {file_path} is empty.")
    raise SystemExit



# 2. Create chunks
sentences = [s.strip() for s in content.split("\n") if s.strip()]

def create_chunks(sentences, chunk_size=3, overlap=1):
    chunks = []
    step = chunk_size - overlap

    for i in range(0, len(sentences), step):
        chunk = " ".join(sentences[i:i + chunk_size])
        chunks.append(chunk)

    return chunks

chunks = create_chunks(sentences)
print("\nCreated chunks:")
for i, chunk in enumerate(chunks, start=1):
    print(f"Chunk {i}: {chunk}")

# 3. Connect to ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

embedding_function = SentenceTransformerEmbeddingFunction(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Remove the previous collection if it exists
try:
    client.delete_collection(name="document_chunks")
except Exception:
    pass

# Create a fresh collection
collection = client.create_collection(
    name="document_chunks",
    embedding_function=embedding_function,
    metadata={"hnsw:space": "cosine"}
)


# 4. Store document chunks
collection.upsert(
    ids=[f"chunk_{i}" for i in range(len(chunks))],
    documents=chunks
)

# 5. Ask a question
query = input("\nAsk a question: ").strip()

if not query:
    print("Please enter a question.")
    raise SystemExit


# 6. Retrieve relevant chunks
results = collection.query(
    query_texts=[query],
    n_results=min(2, len(chunks))
)

context_parts = []

for text, distance in zip(
    results["documents"][0],
    results["distances"][0]
):
    # Convert cosine distance to similarity
    similarity = 1 - distance

    # Keep only relevant chunks
    if similarity >= 0.30:
        context_parts.append({
            "text": text,
            "similarity": similarity
        })

# Display retrieved chunks and their scores
print("\nRetrieved Chunks and Similarities:")
print("-----------------------------------")
print(f"Query: {query}")

for part in context_parts:
    print(f"\nSimilarity: {part['similarity']:.4f}")
    print(f"Retrieved chunk: {part['text']}")

print("\nNumber of retrieved chunks:", len(context_parts))



# 7. Generate an answer only if relevant context exists

if not context_parts:
    print("\nNo relevant information found in your documents.")

else:
    # Combine retrieved chunks into one context
    context = "\n\n".join(
        part["text"] for part in context_parts
    )

    # Create the answer prompt
    prompt = f"""
You are a document question-answering assistant.

Rules:
1. Use only statements explicitly written in the context.
2. Do not use your general knowledge to fill in missing information.
3. Do not infer a connection between two concepts unless
   the context explicitly states that connection.
4. For comparison questions, identify both items being
   compared in the context. If one is missing, explain
   that the comparison cannot be determined.
5. If the context does not explicitly answer the question,
   respond:
   "The provided documents do not contain enough information
   to answer this question."
6. Keep the answer short and direct.

Context:
{context}

Question:
{query}

Answer:
"""

    # Generate the answer
    response = ollama.chat(
        model="qwen2.5:3b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    print("\nAnswer:")
    print(response["message"]["content"])

    # Display the retrieved sources
    print("\nSources used:")

    for index, part in enumerate(context_parts, start=1):
        print(f"{index}. {part['text']}")
        print(f"   Similarity: {part['similarity']:.4f}")
