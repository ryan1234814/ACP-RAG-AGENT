import sys
import os

# Ensure package import works from project root
ROOT = os.path.dirname(__file__)
sys.path.insert(0, ROOT)

from rag_age.rag_agent import ResearchAgent

from rag_age.vector_store import get_vector_store
def main():
    question = "what was THE Influence  COVID-19 ON STUDENT LIFE?:"
    agent = ResearchAgent()
    print("ResearchAgent initialized. Running query...\n")
    answer = agent.query(question)
    print("Question:", question)
    print("\nAnswer:\n", answer)
    db = get_vector_store()
    results = db.similarity_search(question, k=5)
    for i, doc in enumerate(results, 1):
        print(f"\nRetrieved {i}:")
        print("Source:", doc.metadata.get("source"))
        print("Page:", doc.metadata.get("page"))


if __name__ == "__main__":
    main()
