from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

sentences = [
    "Embeddings represent text as numerical vectors.",
    "Text can be converted into numbers.",
    "The weather is sunny today."
]

embeddings = model.encode(sentences)

similarity_1 = cos_sim(embeddings[0], embeddings[1])
similarity_2 = cos_sim(embeddings[0], embeddings[2])

print("Embedding vs similar meaning:", similarity_1.item())
print("Embedding vs unrelated meaning:", similarity_2.item())