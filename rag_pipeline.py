
import hashlib
import os
import re
import chromadb
import ollama
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction


# --------------------------------------------------
# 1. ChromaDB setup
# --------------------------------------------------

client = chromadb.PersistentClient(path="./chroma_db")

embedding_function = SentenceTransformerEmbeddingFunction(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

collection = client.get_or_create_collection(
    name="document_chunks_multi",
    embedding_function=embedding_function,
    metadata={"hnsw:space": "cosine"}
)


# --------------------------------------------------
# 2. Document chunking
# --------------------------------------------------


def create_chunks(text_blocks, chunk_size=1000, overlap=150):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between 0 and chunk_size.")

    chunks = []
    current_chunk = ""

    for block in text_blocks:
        block = block.strip()

        if not block:
            continue

        # Split oversized paragraphs into smaller pieces.
        if len(block) > chunk_size:
            if current_chunk:
                chunks.append(current_chunk.strip())
                current_chunk = ""

            start = 0

            while start < len(block):
                end = min(start + chunk_size, len(block))

                if end < len(block):
                    # Prefer ending at a word boundary.
                    space_position = block.rfind(" ", start, end)

                    if space_position > start:
                        end = space_position

                piece = block[start:end].strip()

                if piece:
                    chunks.append(piece)

                if end >= len(block):
                    break

                # Start the next piece with word-aware overlap.
                next_start = max(0, end - overlap)

                while next_start < end and block[next_start] != " ":
                    next_start += 1

                start = next_start + 1

            continue

        separator = "\n\n" if current_chunk else ""
        candidate = current_chunk + separator + block

        if len(candidate) <= chunk_size:
            current_chunk = candidate
        else:
            chunks.append(current_chunk.strip())

            # Keep overlap from the previous chunk.
            overlap_text = current_chunk[-overlap:] if overlap else ""

            # Move overlap start to a word boundary.
            if overlap_text and len(current_chunk) > overlap:
                first_space = overlap_text.find(" ")
                if first_space != -1:
                    overlap_text = overlap_text[first_space + 1:]

            separator = "\n\n" if overlap_text else ""
            current_chunk = overlap_text + separator + block

            # If overlap makes the chunk too large, use the paragraph alone.
            if len(current_chunk) > chunk_size:
                current_chunk = block

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks


# --------------------------------------------------
# 3. Document indexing
# --------------------------------------------------


def index_document(content, source_name, source_id):
    """
    Split a document into paragraph-aware chunks and store them
    in ChromaDB while preserving PDF page numbers.
    """

    lines = content.splitlines()

    page_sections = []
    current_page = None
    current_lines = []

    # STEP 1: Separate document content by PDF page.
    for line in lines:

        page_match = re.match(
            r"\[PAGE_NUMBER:\s*(\d+)\]",
            line.strip()
        )

        if page_match:

            if current_lines:
                page_sections.append(
                    (current_page, current_lines)
                )

            current_page = int(page_match.group(1))
            current_lines = []

        else:
            current_lines.append(line)

    if current_lines:
        page_sections.append(
            (current_page, current_lines)
        )

    # STEP 2: Handle documents without PDF page markers.
    if not page_sections:

        plain_lines = [
            line for line in lines
            if line.strip()
        ]

        if plain_lines:
            page_sections.append((None, plain_lines))

    chunks = []
    chunk_pages = []

    # STEP 3: Create chunks separately for each page.
    for page_number, page_lines in page_sections:

        page_text = "\n".join(page_lines)

        paragraphs = [
            paragraph.strip()
            for paragraph in re.split(r"\n\s*\n", page_text)
            if paragraph.strip()
        ]

        # Fallback when PDF extraction provides no blank lines.
        if not paragraphs:
            paragraphs = [
                line.strip()
                for line in page_lines
                if line.strip()
            ]

        page_chunks = create_chunks(
            paragraphs,
            chunk_size=1000,
            overlap=150
        )

        if source_name == "sample_notes.txt":
            print("\n========== CHUNK CHECK ==========")

            for i, chunk in enumerate(page_chunks):
                print(f"Chunk {i}:")
                print(repr(chunk[:250]))

        for chunk in page_chunks:
            chunks.append(chunk)
            chunk_pages.append(page_number)

    # STEP 4: Check whether readable content exists.
    if not chunks:
        print(f"No readable content found in {source_name}.")
        return

    ids = []
    metadatas = []

    # STEP 5: Prepare IDs and metadata.
    for index, chunk in enumerate(chunks):

        chunk_hash = hashlib.sha256(
            f"{source_id}_{index}".encode("utf-8")
        ).hexdigest()

        ids.append(chunk_hash)

        metadata = {
            "source": source_name,
            "source_path": source_id,
            "chunk_index": index
        }

        if chunk_pages[index] is not None:
            metadata["page_number"] = chunk_pages[index]

        metadatas.append(metadata)

    # STEP 6: Insert or update chunks.
    collection.upsert(
        ids=ids,
        documents=chunks,
        metadatas=metadatas
    )

    # DEBUG: Verify the exact text stored in ChromaDB.
    stored = collection.get(
        where={"source_path": source_id},
        include=["documents", "metadatas"]
    )

    print("\n========== CHROMADB STORAGE CHECK ==========")

    for document, metadata in zip(
        stored["documents"],
        stored["metadatas"]
    ):
        if metadata["source"] == "sample_notes.txt":
            print("Stored text:", repr(document[:250]))
            print("Source path:", metadata["source_path"])

    # STEP 7: Remove outdated chunks belonging to this document.
    existing = collection.get(
        where={"source_path": source_id},
        include=["metadatas"]
    )

    current_ids = set(ids)

    stale_ids = [
        existing_id
        for existing_id in existing["ids"]
        if existing_id not in current_ids
    ]

    if stale_ids:
        collection.delete(ids=stale_ids)

    print(
        f"Indexed {len(chunks)} chunks from {source_name}."
    )


def prepare_document(file_path):
    """
    Read and index one local text document.
    """

    with open(file_path, "r", encoding="utf-8-sig") as file:
        content = file.read()

    print("\n========== ORIGINAL FILE CHECK ==========")
    print("File:", file_path)
    print("First line:", repr(content.splitlines()[0]))
    print("Contains correct spacing:", "RAG stands for" in content)
    print("Contains missing spacing:", "RAG standsfor" in content)

    source_name = os.path.basename(file_path)
    source_id = os.path.normcase(os.path.abspath(file_path))

    index_document(
        content=content,
        source_name=source_name,
        source_id=source_id
    )


def prepare_documents(file_paths):
    """
    Index multiple local text documents
    and return the ChromaDB collection.
    """

    for file_path in file_paths:
        prepare_document(file_path)  # Correct function

    print("\nDocument indexing completed.")
    print("Total chunks in collection:", collection.count())

    return collection



# --------------------------------------------------
# 4. Retrieve ranked chunks for evaluation
# --------------------------------------------------




def retrieve_chunks(query, collection, k=5, similarity_threshold=0.30):
    """
    Retrieve relevant chunks using similarity filtering
    before applying source diversity.
    """

    total_chunks = collection.count()

    if total_chunks == 0:
        return []

    # Retrieve more candidates than we ultimately need.
    candidate_k = min(max(k * 3, 15), total_chunks)

    results = collection.query(
        query_texts=[query],
        n_results=candidate_k,
        include=["documents", "metadatas", "distances"]
    )

    candidates = []

    # STEP 1: Build candidates and filter by similarity.
    for chunk_id, document, metadata, distance in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        similarity = 1 - distance

        if similarity < similarity_threshold:
            continue

        candidates.append({
            "id": chunk_id,
            "source": metadata.get("source", "Unknown"),
            "source_path": metadata.get("source_path", ""),
            "chunk_index": metadata.get("chunk_index", -1),
            "page_number": metadata.get("page_number"),
            "text": document,
            "similarity": similarity
        })

    # STEP 2: Group candidates by source.
    source_groups = {}

    for item in candidates:
        source = item["source_path"] or item["source"]
        source_groups.setdefault(source, []).append(item)

    # STEP 3: Select chunks with source diversity.
    retrieved = []

    while len(retrieved) < k:
        added_in_round = False

        for group in source_groups.values():
            if group:
                retrieved.append(group.pop(0))
                added_in_round = True

                if len(retrieved) >= k:
                    break

        if not added_in_round:
            break

    # STEP 4: Restore similarity ranking.
    retrieved.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    return retrieved





# --------------------------------------------------
# 5. Answer questions using RAG
# --------------------------------------------------

def answer_question(query, collection, k=5, similarity_threshold=0.30):

    refusal = (
        "The provided documents do not contain enough "
        "information to answer this question."
    )

    # STEP 1: Check collection
    total_chunks = collection.count()

    if total_chunks == 0:
        return {
            "answer": refusal,
            "sources": []
        }

    # STEP 2: Retrieve relevant chunks
    retrieved = retrieve_chunks(
        query,
        collection,
        k=k,
        similarity_threshold=similarity_threshold
    )

    print("\nRetrieved chunks:")

    for item in retrieved:
        print(
            f"Source: {item['source']} | "
            f"Chunk: {item['chunk_index']} | "
            f"Similarity: {item['similarity']:.4f}"
        )

    # STEP 3: Filter chunks using similarity threshold
    relevant_chunks = retrieved

    if not relevant_chunks:
        return {
            "answer": refusal,
            "sources": []
        }

    context = "\n\n".join(
        item["text"]
        for item in relevant_chunks
    )

    # Prepare source information for the application.

    sources = [
        {
            "source": item["source"],
            "chunk_index": item["chunk_index"],
            "page_number": item.get("page_number"),
            "similarity": item["similarity"],
            "text": item["text"]
        }
        for item in relevant_chunks
    ]


    # STEP 4: Generate an answer using Ollama
    generation_prompt = f"""
You are DocuMind AI, a document-based question-answering assistant.

Answer the user's question using ONLY the information
provided in the document context.

Rules:
1. Answer the user's question directly.
2. Use ONLY information from the provided document context.
3. Do not use outside knowledge or invent facts.
4. Give a concise answer in simple language.
5. Include only information necessary to answer the question.
6. Do not introduce related topics unless the question asks about them.
7. Do not explain vector databases, machine learning, or other related
   concepts unless they are directly needed to answer the question.
8. If multiple chunks contain relevant information, combine them carefully.
9. If only part of a question can be answered, answer that part and
   clearly explain what information is missing.
10. If the context does not contain enough information, respond exactly with:
11. Never infer, guess, or invent an explanation for missing information.
12. If the requested fact is not explicitly supported by the context,
    respond exactly with the specified refusal message.
13. Do not make claims about who or what caused something unless
    the context explicitly identifies the cause.

{refusal}

Document context:
{context}

User question:
{query}

Answer:
"""

    try:
        response = ollama.chat(
            model="qwen2.5:3b",
            messages=[
                {
                    "role": "user",
                    "content": generation_prompt
                }
            ]
        )

        answer = response["message"]["content"].strip()

    except Exception as error:
        print("Generation error:", error)

        return {
            "answer": refusal,
            "sources": []
        }

    # If the model itself refuses, do not validate it as an answer.
    if refusal.lower() in answer.lower():
        return {
            "answer": refusal,
            "sources": []
        }

    # STEP 5: Validate the generated answer

    validation_prompt = f"""
    You are a strict factual validation system for a document-based
    question-answering application.

    Your task is to determine whether the generated answer is
    factually appropriate and supported by the document context.

    Follow these rules carefully:

    1. Check whether the answer addresses the user's question.

    2. Check whether every factual claim in the answer is supported
    by the provided document context.

    3. Paraphrasing is allowed. The answer does not need to use
    the exact wording from the documents.

    4. Do not reject an answer merely because it omits related
    information that is not necessary to answer the question.

    5. Do not reject an answer for including additional relevant
    information if that information is supported by the context.

    6. An answer that correctly states that information is missing
    or not mentioned in the provided context is SUPPORTED when
    the context genuinely does not contain the requested information.

    7. For example, if the user asks "Who created Python?" and
    the context describes Python but does not identify its creator,
    the answer "The creator of Python is not mentioned in the
    provided context." MUST be marked supported: true.

    8. However, if the context actually contains the requested
    information and the answer incorrectly claims that it is
    missing, mark it unsupported.

    9. Reject answers containing important unsupported or incorrect
    factual claims.

    10. Do not use outside knowledge to validate an answer.
        Use only the provided document context.

    Return only valid JSON in this format:

    {{
        "supported": true,
        "reason": "Brief explanation"
    }}

    or:

    {{
        "supported": false,
        "reason": "Brief explanation"
    }}

    Document context:
    {context}

    User question:
    {query}

    Generated answer:
    {answer}

    Your validation:
    """


    try:
        import json

        validation_response = ollama.chat(
            model="qwen2.5:3b",
            messages=[
                {
                    "role": "user",
                    "content": validation_prompt
                }
            ]
        )

        validation = validation_response["message"]["content"].strip()

        # Handle JSON enclosed in Markdown code fences.
        if validation.startswith("```"):
            validation = validation.replace("```json", "")
            validation = validation.replace("```", "")
            validation = validation.strip()

        validation_result = json.loads(validation)

        is_supported = (
            isinstance(validation_result, dict)
            and validation_result.get("supported") is True
        )

        print("\nGenerated answer:")
        print(answer)

        print("\nValidator decision:")
        print("Supported:", is_supported)

        print("\nValidator reason:")
        print(validation_result.get("reason", "No reason provided"))

        print("\nValidation result:")
        print(validation_result)

    except Exception as error:
        print("Validation error:", error)

        is_supported = False

    # STEP 6: Return only validated answers and citations
    if not is_supported:
        return {
            "answer": refusal,
            "sources": []
        }

    return {
        "answer": answer,
        "sources": sources
    }


# --------------------------------------------------
# 6. DEBUG: Inspect duplicate chunks in ChromaDB
# --------------------------------------------------

def inspect_duplicate_chunks():

    data = collection.get(
        include=["documents", "metadatas"]
    )

    seen = {}
    duplicates = []

    for chunk_id, document, metadata in zip(
        data["ids"],
        data["documents"],
        data["metadatas"]
    ):

        key = (
            metadata.get("source_path"),
            metadata.get("chunk_index")
        )

        if key in seen:
            duplicates.append({
                "duplicate_id": chunk_id,
                "original_id": seen[key],
                "source": metadata.get("source"),
                "chunk_index": metadata.get("chunk_index"),
                "text": document
            })
        else:
            seen[key] = chunk_id

    print("\nDuplicate chunk inspection")
    print("--------------------------")
    print("Total stored chunks:", len(data["ids"]))
    print("Duplicate chunks:", len(duplicates))

    for duplicate in duplicates:
        print(duplicate)

    return duplicates


# --------------------------------------------------
# 7. DEBUG: Clean duplicate chunks
# --------------------------------------------------

def cleanup_duplicate_chunks():

    duplicates = inspect_duplicate_chunks()

    if not duplicates:
        print("No duplicate chunks found.")
        return

    duplicate_ids = [
        item["duplicate_id"]
        for item in duplicates
    ]

    collection.delete(ids=duplicate_ids)

    print("\nDuplicate cleanup completed.")
    print("Removed duplicate records:", len(duplicate_ids))
    print("Remaining stored chunks:", collection.count())



# --------------------------------------------------
# 8. DOCUMENT MANAGEMENT
# --------------------------------------------------

def get_indexed_documents():
    """
    Return all indexed documents stored in ChromaDB.
    """

    data = collection.get(
        include=["metadatas"]
    )

    documents = {}

    for metadata in data["metadatas"]:

        source_path = metadata.get("source_path")
        source_name = metadata.get("source", "Unknown")

        if not source_path:
            continue

        if source_path not in documents:
            documents[source_path] = {
                "name": source_name,
                "source_path": source_path,
                "chunk_count": 0
            }

        documents[source_path]["chunk_count"] += 1

    return list(documents.values())


def get_document_count(source_path):
    """
    Return the number of chunks belonging to one document.
    """

    result = collection.get(
        where={"source_path": source_path},
        include=["metadatas"]
    )

    return len(result["ids"])


def delete_document(source_path):
    """
    Delete all chunks belonging to one document.
    """

    result = collection.get(
        where={"source_path": source_path},
        include=["metadatas"]
    )

    document_ids = result["ids"]

    if not document_ids:
        return 0

    collection.delete(ids=document_ids)

    print(
        f"Deleted {len(document_ids)} chunks "
        f"from {source_path}"
    )

    return len(document_ids)
