from sentence_transformers import SentenceTransformer

# Load a small, pretrained embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

sentences = [
    "Embeddings represent text as numerical vectors.",
    "A car is a vehicle.",
    "The weather is sunny today."
]

embeddings = model.encode(sentences)

print("Number of sentences:", len(sentences))
print("Embedding shape:", embeddings.shape)
print("First embedding:")
print(embeddings[0])