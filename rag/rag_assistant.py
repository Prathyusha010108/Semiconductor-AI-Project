from pathlib import Path
from collections import Counter
import re
import math

KNOWLEDGE_DIR = Path(__file__).parent / "knowledge_docs"

documents = []

for file in KNOWLEDGE_DIR.glob("*.txt"):
    documents.append({
        "filename": file.name,
        "content": file.read_text(encoding="utf-8")
    })

def tokenize(text):
    return re.findall(r"\b[a-zA-Z]+\b", text.lower())

def ask_question(question):
    query_words = tokenize(question)

    if not query_words:
        return "Please enter a valid question."

    best_score = 0
    best_document = None

    for doc in documents:
        words = tokenize(doc["content"])
        counts = Counter(words)

        score = sum(counts[word] for word in query_words if word not in {"what", "is", "the", "a", "an", "of", "in", "and"})

        if score > best_score:
            best_score = score
            best_document = doc

    if best_document is None or best_score == 0:
        return "No relevant information found."

    return {
    "source": best_document["filename"],
    "answer": best_document["content"]
}

if __name__ == "__main__":
    question = input("Ask a semiconductor question: ")
    print(ask_question(question))