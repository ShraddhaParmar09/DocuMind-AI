import chromadb

client = chromadb.Client()

collection = client.create_collection(name="rag_test")

collection.add(
    ids=["1", "2", "3"],
    documents=[
        "Embeddings represent text as numerical vectors.",
        "A car is a vehicle.",
        "The weather is sunny today."
    ]
)

results = collection.query(
    query_texts=["How is text represented numerically?"],
    n_results=2
)

print(results["documents"])
print(results["distances"])
