import os
import re

KNOWLEDGE_FOLDER = "knowledge"


def load_knowledge():
    documents = []

    if not os.path.exists(KNOWLEDGE_FOLDER):
        return documents

    for filename in os.listdir(KNOWLEDGE_FOLDER):
        if filename.endswith(".txt"):
            filepath = os.path.join(KNOWLEDGE_FOLDER, filename)

            with open(filepath, "r", encoding="utf-8") as file:
                content = file.read()

            documents.append({
                "filename": filename,
                "content": content
            })

    return documents


def tokenize(text):
    return set(
        re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())
    )


def retrieve_context(query, top_k=2):
    documents = load_knowledge()

    if not documents:
        return ""

    query_words = tokenize(query)

    scored_documents = []

    for document in documents:
        document_words = tokenize(document["content"])

        score = len(query_words.intersection(document_words))

        scored_documents.append(
            (score, document["filename"], document["content"])
        )

    scored_documents.sort(
        key=lambda x: x[0],
        reverse=True
    )

    selected_documents = scored_documents[:top_k]

    context = ""

    for score, filename, content in selected_documents:
        if score > 0:
            context += f"\n--- {filename} ---\n"
            context += content
            context += "\n"

    return context.strip()


if __name__ == "__main__":

    query = input("Enter your interview topic: ")

    context = retrieve_context(query)

    print("\nRetrieved Knowledge:")
    print("--------------------")

    if context:
        print(context)
    else:
        print("No relevant knowledge found.")