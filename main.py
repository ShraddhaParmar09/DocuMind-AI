"""Early-stage learning script: keyword-based chunking and retrieval.

This script was written before the embedding-based RAG pipeline was
implemented. It is kept for reference only.

Run directly:  python main.py
"""

if __name__ == "__main__":
    with open("data/sample_notes.txt", "r", encoding="utf-8") as file:

        content = file.read()

    print(content)

    sentences = content.split("\n")

    print("\n")
    print(len(sentences))
    print(sentences)
    #print(len(content.split("\n")))
    #print(len(content.split(" ")))

    sp = [s for s in sentences if s.strip()]

    print("\n")
    print(len(sp))
    print(sp)

    #print(len(content.split("\n")))
    #print(len(content.split(" ")))

    chunks = []

    '''
    for i in range(0, len(sp), 2):
        chunk = " ".join(sp[i:i+2])
        chunks.append(chunk)
    print("\n")
    print(len(chunks))
    print(chunks)
    '''

    def create_chunks(sentences):
        chunks = []

        for i in range(0, len(sentences), 2):
            chunk = " ".join(sentences[i:i+2])
            chunks.append(chunk)

        return chunks

    print("\n")
    chunks = create_chunks(sp)
    print(len(chunks))
    print(chunks)

    def calculate_score(query_words, chunk_lower):
        score = 0

        for word in query_words:
            if word in chunk_lower:
                score += 1

        return score


    def retrieve_chunks(query, chunks, score_threshold=0):
        results = []

        stop_words = ["what", "are", "is", "the", "a", "an", "and", "of"]

        query_words = [
            word.strip("?,!.")
            for word in query.lower().split()
        ]
        query_words = [word for word in query_words if word and word not in stop_words]

        for chunk in chunks:
            chunk_lower = chunk.lower()
            score = calculate_score(query_words, chunk_lower)

            if score > score_threshold:
                results.append((chunk, score))

        sorted_results = sorted(results, key=lambda x: x[1], reverse=True)
        return sorted_results


    query = user_input = input("Enter a keyword to search for: ")
    results = retrieve_chunks(query, chunks)
    print(len(results))
    print(results)

