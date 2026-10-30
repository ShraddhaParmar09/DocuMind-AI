from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

with open("data/sample_notes.txt", "r", encoding="utf-8") as file: 

    content = file.read()

print(content)

sentences = content.split("\n")

sp = [s for s in sentences if s.strip()]


chunks = []


def create_chunks(sentences):
    chunks = []

    for i in range(0, len(sentences), 2):
        chunk = " ".join(sentences[i:i+2])
        chunks.append(chunk)

    return chunks

print("\n")
chunks = create_chunks(sp)

def retrieve_chunks(query, chunks, chunk_embeddings):
    query_embedding = model.encode([query])

    similarities = cos_sim(query_embedding, chunk_embeddings)

    best_index = similarities.argmax().item()

    best_chunk = chunks[best_index]
    best_score = similarities[0][best_index].item()

    if best_score >= 0.30:
        return best_chunk, best_score
    else:
        return None, best_score
    

query = user_input = input("Enter a keyword to search for: ")

chunk_embeddings = model.encode(chunks)

similarity_1 = cos_sim(chunk_embeddings[0], chunk_embeddings[1])
similarity_2 = cos_sim(chunk_embeddings[0], chunk_embeddings[2])


best_chunk, best_score = retrieve_chunks(
    query, chunks, chunk_embeddings
)

if best_chunk is not None:
    print("\nBest matching chunk:")
    print(best_chunk)
else:
    print("\nNo relevant chunk found.")

print("Similarity score:", best_score)