
import time

from rag_pipeline import collection, answer_question


# --------------------------------------------------
# 1. Evaluation test cases
# --------------------------------------------------

REFUSAL = (
    "The provided documents do not contain enough "
    "information to answer this question."
)

TEST_CASES = [
    {
        "question": "What does RAG stand for?",
        "expected_keywords": ["retrieval", "augmented", "generation"],
        "answerable": True
    },
    {
        "question": "What are embeddings?",
        "expected_keywords": ["numerical", "representations", "vectors"],
        "answerable": True
    },
    {
        "question": "What does machine learning mean?",
        "expected_keywords": ["subfield", "artificial intelligence"],
        "answerable": True
    },
    {
        "question": "Who created Python?",
        "expected_keywords": [],
        "answerable": False
    },
    {
        "question": "What is the population of India?",
        "expected_keywords": [],
        "answerable": False
    }
]


# --------------------------------------------------
# 2. Configurations to compare
# --------------------------------------------------

CONFIGURATIONS = [
    {"name": "A", "k": 3, "threshold": 0.30},
    {"name": "B", "k": 5, "threshold": 0.30}
]


# --------------------------------------------------
# 3. Evaluation
# --------------------------------------------------

def evaluate():

    results = []

    print("\n======================================")
    print("       DOCUMIND AI ANSWER EVALUATION")
    print("======================================")

    print("Total questions:", len(TEST_CASES))
    print("Configurations:", len(CONFIGURATIONS))
    print("Total evaluation runs:",
          len(TEST_CASES) * len(CONFIGURATIONS))

    for config in CONFIGURATIONS:

        print("\n--------------------------------------")
        print(
            f"Configuration {config['name']} | "
            f"K={config['k']} | "
            f"Threshold={config['threshold']}"
        )
        print("--------------------------------------")

        for index, test in enumerate(TEST_CASES, start=1):

            print(f"\nQuestion {index}: {test['question']}")

            start_time = time.time()

            result = answer_question(
                query=test["question"],
                collection=collection,
                k=config["k"],
                similarity_threshold=config["threshold"]
            )

            response_time = time.time() - start_time

            answer = result["answer"]
            sources = result["sources"]

            refused = REFUSAL.lower() in answer.lower()

            if test["answerable"]:

                correct = (
                    not refused
                    and all(
                        keyword.lower() in answer.lower()
                        for keyword in test["expected_keywords"]
                    )
                )

            else:

                correct = refused

            status = "PASS" if correct else "FAIL"

            results.append({
                "configuration": config["name"],
                "question": test["question"],
                "correct": correct,
                "refused": refused,
                "source_count": len(sources),
                "response_time": response_time
            })

            print("Answer:", answer)
            print("Sources used:", len(sources))
            print(f"Response time: {response_time:.2f} seconds")
            print("Result:", status)

    # --------------------------------------------------
    # 4. Configuration summary
    # --------------------------------------------------

    print("\n\n======================================")
    print("          FINAL COMPARISON")
    print("======================================")

    for config in CONFIGURATIONS:

        config_results = [
            result for result in results
            if result["configuration"] == config["name"]
        ]

        passed = sum(
            result["correct"] for result in config_results
        )

        total = len(config_results)

        accuracy = (passed / total) * 100

        average_time = sum(
            result["response_time"] for result in config_results
        ) / total

        average_sources = sum(
            result["source_count"] for result in config_results
        ) / total

        print(
            f"\nConfig {config['name']} | "
            f"K={config['k']} | "
            f"Threshold={config['threshold']}"
        )

        print(f"Correct: {passed}/{total}")
        print(f"Accuracy: {accuracy:.2f}%")
        print(f"Average response time: {average_time:.2f}s")
        print(f"Average sources: {average_sources:.2f}")


if __name__ == "__main__":

    if collection.count() == 0:
        print("No documents found. Please index documents first.")

    else:
        evaluate()
