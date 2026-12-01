"""In-memory Chroma test double used by the safe unittest suite."""


class InMemoryCollection:
    def __init__(self, scores=None):
        self.records = {}
        self.scores = scores or {}

    def count(self):
        return len(self.records)

    def upsert(self, ids, documents, metadatas):
        for record_id, document, metadata in zip(ids, documents, metadatas):
            self.records[record_id] = {
                "document": document,
                "metadata": dict(metadata),
            }

    def get(self, where=None, include=None):
        selected = [
            (record_id, record)
            for record_id, record in self.records.items()
            if all(record["metadata"].get(key) == value for key, value in (where or {}).items())
        ]
        result = {"ids": [record_id for record_id, _ in selected]}
        if include is None or "documents" in include:
            result["documents"] = [record["document"] for _, record in selected]
        if include is None or "metadatas" in include:
            result["metadatas"] = [record["metadata"] for _, record in selected]
        return result

    def delete(self, ids):
        for record_id in ids:
            self.records.pop(record_id, None)

    def query(self, query_texts, n_results, include=None):
        query = query_texts[0]
        ranked = []
        for record_id, record in self.records.items():
            similarity = self.scores.get((query, record_id))
            if similarity is None:
                words = set(query.casefold().split())
                text_words = set(record["document"].casefold().split())
                similarity = len(words & text_words) / max(1, len(words))
            ranked.append((similarity, record_id, record))
        ranked.sort(key=lambda item: item[0], reverse=True)
        ranked = ranked[:n_results]
        return {
            "ids": [[record_id for _, record_id, _ in ranked]],
            "documents": [[record["document"] for _, _, record in ranked]],
            "metadatas": [[record["metadata"] for _, _, record in ranked]],
            "distances": [[1 - similarity for similarity, _, _ in ranked]],
        }
