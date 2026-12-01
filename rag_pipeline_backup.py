
"""LEGACY DATABASE-WRITING UTILITY: answer_question deletes/recreates document_chunks."""

import chromadb
import ollama
from chromadb.utils.embedding_functions import (
    SentenceTransformerEmbeddingFunction
)


def answer_question(query, file_path):
    # We will move your existing RAG code into this function.
    
    # 1. Read the document
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            content = file.read()
    except FileNotFoundError:
        print(f"File not found: {file_path}")
        return None

    if content.strip() == "":
        print(f"The file {file_path} is empty.")
        return None

    # 2. Split the document into sentences/lines
    sentences = [
        s.strip()
        for s in content.split("\n")
        if s.strip()
    ]

    # 3. Create overlapping chunks
    def create_chunks(sentences, chunk_size=3, overlap=1):
        chunks = []
        step = chunk_size - overlap

        for i in range(0, len(sentences), step):
            chunk = " ".join(sentences[i:i + chunk_size])
            chunks.append(chunk)

        return chunks

    chunks = create_chunks(sentences)


    # 4. Connect to ChromaDB
    client = chromadb.PersistentClient(path="./chroma_db")
    try:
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

        # 5. Store document chunks
        collection.upsert(
            ids=[f"chunk_{i}" for i in range(len(chunks))],
            documents=chunks
        )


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

        # Return if no relevant information was found
        if not context_parts:
            return (
                "The provided documents do not contain enough "
                "information to answer this question."
            )


        # 7. Combine retrieved chunks into context
        context = "\n\n".join(
            part["text"] for part in context_parts
        )

        # 8. Create the answer prompt
        prompt = f"""
You are a document question-answering assistant.

Rules:
1. Use only statements explicitly written in the context.
2. Do not use general knowledge to fill in missing information.
3. Do not infer connections that are not stated in the context.
4. If the context does not explicitly answer the question,
   respond exactly:
   "The provided documents do not contain enough information
   to answer this question."
5. Keep the answer short and direct.

Context:
{context}

Question:
{query}

Answer:
"""

        # 9. Generate the answer using Ollama
        response = ollama.chat(
            model="qwen2.5:3b",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        # 10. Return the generated answer
        answer = response["message"]["content"]
        return answer.strip()
    finally:
        client.close()
