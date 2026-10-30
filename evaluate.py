
from rag_pipeline import prepare_documents, answer_question


DOCUMENT_PATHS = [
    "data/sample_notes.txt",
    "data/python_notes.txt"
]

test_cases = [
    {
        "question": "What does RAG stand for?",
        "expected_answer": "Retrieval-Augmented Generation",
        "answerable": True
    },
    {
        "question": "What does a vector database help retrieve?",
        "expected_answer": "semantically similar information",
        "answerable": True
    },
    {
        "question": "What are embeddings?",
        "expected_keywords": [ "numerical representations","vectors"],
        "answerable": True
    },
    {
        "question": "Which programming language supports lists, dictionaries, tuples, and sets?",
        "expected_answer": "Python",
        "answerable": True
    },
    {
        "question": "What do functions help organize?",
        "expected_answer": "reusable code",
        "answerable": True
    },
    {
        "question": "What is machine learning?",
        "expected_answer": "subfield of artificial intelligence",
        "answerable": True
    },
    {
        "question": "Who created Python?",
        "expected_answer": "not_answerable",
        "answerable": False
    },
    {
        "question": "What is the capital of Japan?",
        "expected_answer": "not_answerable",
        "answerable": False
    },
    {
        "question": "What is the population of India?",
        "expected_answer": "not_answerable",
        "answerable": False
    }
]


def evaluate():
    indexed_collection = prepare_documents(DOCUMENT_PATHS)

    passed = 0
    total = len(test_cases)

    for index, test in enumerate(test_cases, start=1):
        question = test["question"]

        print("\n" + "=" * 50)
        print(f"Test {index}: {question}")

        # Get the RAG result
        result = answer_question(
            question,
            indexed_collection
        )

        # Extract answer and sources from the dictionary
        answer = result["answer"]
        sources = result["sources"]

        expected = test.get(
            "expected_keywords",
            [test.get("expected_answer", "not_answerable")]
        )

        print("\nExpected:", expected)
        print("Actual:", answer)
        print("Retrieved sources:", len(sources))

        answer_lower = answer.lower()

        if test["answerable"]:
            expected_keywords = test.get(
                "expected_keywords",
                [test.get("expected_answer", "")]
            )

            correct = all(
                keyword.lower() in answer_lower
                for keyword in expected_keywords
            )

        else:
            correct = (
                "do not contain enough information"
                in answer_lower
            )

        if correct:
            print("Result: PASS")
            passed += 1
        else:
            print("Result: FAIL")

    accuracy = (passed / total) * 100

    print("\n" + "=" * 50)
    print(f"Final Score: {passed}/{total}")
    print(f"Accuracy: {accuracy:.1f}%")
    print("=" * 50)


if __name__ == "__main__":
    evaluate()
